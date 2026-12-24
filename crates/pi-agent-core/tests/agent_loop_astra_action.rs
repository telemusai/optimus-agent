//! Synthetic Codex replies through the real loop. No provider or shell access.
use std::sync::{Arc, Mutex};

use pi_agent_core::agent_loop::run_agent_loop;
use pi_agent_core::types::{
    AgentContext, AgentLoopConfig, AgentMessage, AgentTool, AgentToolResult, BeforeToolCallResult,
    CustomAgentMessage, CustomMessageContent, StreamFn,
};
use pi_ai::providers::openai_responses_shared::encode_text_signature_v1;
use pi_ai::types::{
    AssistantMessage, AssistantMessageEvent, ContentBlock, Context, Message, Model, TextContent,
    ToolCall, UserContent, UserMessage, STOP_REASON_TOOL_USE,
};
use pi_ai::utils::event_stream::AssistantMessageEventStream;
use serde_json::json;

const ASTRA: &str = "gpt-6.3-astra";
const ACTION: &str = "What does the suite cover? Run the tests.";
const PROMISE: &str = "The suite checks both formats. I will now:\n\
    - Check the fixtures if needed.\n\
    - Run the tests.\n\
    - Verify the results.\n\
    - Touch neither the frozen worktree nor branch.";

fn answer(text: &str) -> ContentBlock {
    let mut block = TextContent::new(text);
    block.text_signature = Some(encode_text_signature_v1("msg_fixture", Some("final_answer")));
    ContentBlock::Text(block)
}

fn call() -> ContentBlock {
    ContentBlock::ToolCall(ToolCall::new("call_fixture", "run_tests", Default::default()))
}

#[derive(Default)]
struct Trace {
    requests: Vec<Context>,
    checks: usize,
    executions: usize,
}

async fn run(
    model: &str,
    prompt: &str,
    replies: Vec<ContentBlock>,
    deny: bool,
) -> (Trace, Vec<AgentMessage>) {
    let trace = Arc::new(Mutex::new(Trace::default()));
    let requests = trace.clone();
    let stream: StreamFn = Arc::new(move |model, context, _| {
        let mut trace = requests.lock().unwrap();
        let index = trace.requests.len();
        let reply = replies.get(index).expect("unexpected extra model request");
        trace.requests.push(context);
        let mut message =
            AssistantMessage::new(model.api, model.provider, model.id, index as i64 + 2);
        if reply.as_tool_call().is_some() {
            message.stop_reason = STOP_REASON_TOOL_USE.into();
        }
        message.content.push(reply.clone());
        let events = AssistantMessageEventStream::new();
        events.push(AssistantMessageEvent::Done {
            reason: message.stop_reason.clone(),
            message,
        });
        Box::pin(async move { events })
    });
    let executions = trace.clone();
    let tool = AgentTool {
        name: "run_tests".into(),
        label: "Test fixture".into(),
        description: "Record a test run".into(),
        parameters: json!({"type": "object", "properties": {}}),
        prepare_arguments: None,
        execution_mode: None,
        execute: Arc::new(move |_, _, _, _| {
            executions.lock().unwrap().executions += 1;
            Box::pin(async { Ok(AgentToolResult::new(vec![], json!({}))) })
        }),
    };
    let mut config = AgentLoopConfig::new(Model::new(
        model,
        model,
        "openai-codex-responses",
        "openai-codex",
        "https://example.invalid",
    ));
    config.get_system_prompt = Some(Arc::new(|| "Base instruction.".into()));
    config.convert_to_llm = Some(Arc::new(|messages| {
        Box::pin(async move {
            messages.iter().filter_map(AgentMessage::as_message).cloned().collect()
        })
    }));
    config.get_continuation_messages = Some(Arc::new(|context, _| {
        Box::pin(async move { pi_agent_core::agent_loop::astra_action_recheck(&context) })
    }));
    let checks = trace.clone();
    config.before_tool_call = Some(Arc::new(move |context, _| {
        assert_eq!(context.tool_call.id, "call_fixture");
        checks.lock().unwrap().checks += 1;
        Box::pin(async move {
            Ok(deny.then(|| BeforeToolCallResult {
                block: Some(true),
                reason: Some("Permission denied".into()),
            }))
        })
    }));
    let prompts = vec![
        AgentMessage::from(UserMessage {
            role: "user".into(),
            content: UserContent::Text(prompt.into()),
            provider_context: None,
            timestamp: 1,
        }),
        AgentMessage::Custom(CustomAgentMessage::Custom {
            custom_type: "metadata".into(),
            content: CustomMessageContent::Text("Fixture context".into()),
            display: false,
            details: None,
            timestamp: 1,
        }),
    ];
    let messages = run_agent_loop(
        prompts,
        AgentContext {
            system_prompt: String::new(),
            messages: vec![],
            tools: Some(vec![tool]),
        },
        config,
        Arc::new(|_| Box::pin(async { Ok(()) })),
        None,
        Some(stream),
    )
    .await
    .unwrap();
    let recorded = std::mem::take(&mut *trace.lock().unwrap());
    (recorded, messages)
}

#[tokio::test]
async fn repeated_final_promise_gets_one_extra_request_and_never_executes_prose() {
    let (trace, messages) = run(ASTRA, ACTION, vec![answer(PROMISE), answer(PROMISE)], false).await;
    assert_eq!(trace.requests.len(), 2);
    assert_eq!((trace.checks, trace.executions), (0, 0));
    let second = &trace.requests[1];
    assert!(matches!(second.messages.as_slice(), [Message::User(_), Message::Assistant(_)]));
    assert!(second.system_prompt.as_deref().unwrap().starts_with("Base instruction."));
    assert_ne!(second.system_prompt, trace.requests[0].system_prompt);
    let Some(Message::Assistant(last)) = messages.last().and_then(AgentMessage::as_message) else {
        panic!("expected a final assistant response");
    };
    assert_eq!(messages.len(), 4, "no synthetic message in history");
    assert_eq!(last.content.first(), Some(&answer(PROMISE)));
    assert!(last.content.iter().filter_map(ContentBlock::as_text).any(|block| {
        block.text_signature.is_none() && block.text.contains("No tool was called")
    }));
}

#[tokio::test]
async fn recovery_call_still_requires_permission_and_the_hint_is_temporary() {
    let replies = vec![answer(PROMISE), call(), answer("Permission denied.")];
    let (trace, _) = run(ASTRA, ACTION, replies, true).await;
    assert_eq!(trace.requests.len(), 3);
    assert_eq!((trace.checks, trace.executions), (1, 0));
    assert_eq!(trace.requests[2].system_prompt, trace.requests[0].system_prompt);
    assert!(matches!(
        trace.requests[2].messages.last(),
        Some(Message::ToolResult(result)) if result.is_error
    ));
}

#[tokio::test]
async fn prior_action_prevents_an_extra_request() {
    let (trace, _) = run(ASTRA, ACTION, vec![call(), answer(PROMISE)], false).await;
    assert_eq!(trace.requests.len(), 2);
    assert_eq!((trace.checks, trace.executions), (1, 1));
}

#[tokio::test]
async fn ordinary_answers_plans_permission_questions_and_other_models_stop_normally() {
    for (model, prompt, reply) in [
        (ASTRA, ACTION, "There are no tests in this project."),
        (ASTRA, ACTION, "May I run the tests?"),
        (ASTRA, ACTION, "Suggested plan:\n- Run the tests.\n- Verify the results."),
        (ASTRA, "Give me a plan to run the tests.", PROMISE),
        (ASTRA, "How do I run the tests?", PROMISE),
        ("gpt-6.3", ACTION, PROMISE),
    ] {
        let (trace, _) = run(model, prompt, vec![answer(reply)], false).await;
        assert_eq!(trace.requests.len(), 1);
        assert_eq!((trace.checks, trace.executions), (0, 0));
    }
}
