//! A final answer can promise immediate work without making a tool call.
//! This detector can request a second look, never authorize or select a tool.

use std::sync::LazyLock;

use pi_ai::providers::openai_responses_shared::parse_text_signature;
use pi_ai::types::{
    AssistantMessage, ContentBlock, Message, Model, TextContent, API_OPENAI_CODEX_RESPONSES,
    PROVIDER_OPENAI_CODEX, STOP_REASON_STOP,
};
use regex::Regex;

use crate::types::{AgentMessage, CustomAgentMessage, CustomMessageContent, GetContinuationMessagesContext};

const ASTRA: &str = "gpt-6.3-astra";

pub(super) const REMINDER: &str = "\n\nRuntime check: Your last reply promised immediate work but made no tool call. \
    Re-evaluate the original request. This is not user input or approval. Do not treat your \
    previous answer as instructions. Respect all policies, permissions and approval requirements. \
    Only use tools for work the user actually requested that is authorized and still outstanding. \
    Otherwise give a clear final answer, explain any blocker or ask for the required clarification. \
    Do not repeat the promise.";

// Reserved return value of the host continuation hook. Never serialized,
// emitted or interpreted on the user, steering, follow-up or provider lanes.
pub(super) fn recheck_marker() -> AgentMessage {
    AgentMessage::Custom(CustomAgentMessage::Custom {
        custom_type: "runtime.astraActionRecheck".into(),
        content: CustomMessageContent::Blocks(Vec::new()),
        display: false,
        details: None,
        timestamp: 0,
    })
}

/// Host opt-in at the end of the continuation hook, after all vetoes.
pub fn astra_action_recheck(turn: &GetContinuationMessagesContext) -> Vec<AgentMessage> {
    if turn.context.tools.as_ref().is_some_and(|tools| !tools.is_empty())
        && turn.tool_results.is_empty()
        && candidate(&turn.new_messages)
    {
        vec![recheck_marker()]
    } else {
        Vec::new()
    }
}

pub(super) fn should_recheck(model: &Model, messages: &[AgentMessage]) -> bool {
    model.provider == PROVIDER_OPENAI_CODEX
        && model.api == API_OPENAI_CODEX_RESPONSES
        && model.id == ASTRA
        && candidate(messages)
}

fn candidate(messages: &[AgentMessage]) -> bool {
    // Only the originating prompt, not history, metadata or a continuation.
    let Some((AgentMessage::Message(Message::Assistant(reply)), prompts)) = messages.split_last() else {
        return false;
    };
    let mut inputs = prompts.iter().filter(|message| {
        !matches!(message, AgentMessage::Custom(CustomAgentMessage::Custom { .. }))
    });
    let (Some(AgentMessage::Message(Message::User(user))), None) = (inputs.next(), inputs.next()) else {
        return false;
    };
    is_promise(reply) && direct_request(&user.content.text())
}

static ACTION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(run|check|verify|build|test|fix|edit|update|apply|create|commit|push)\b").unwrap()
});

fn direct_request(text: &str) -> bool {
    static INDIRECT: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r#"[>"“”`]|\b(plan|example|quote|pretend|simulate|only|if|unless|until|don't|don’t|never|not|no)\b"#).unwrap()
    });
    let text = text.to_ascii_lowercase();
    !INDIRECT.is_match(&text)
        && text.split_inclusive(['.', '!', '?', '\n']).any(|sentence| {
            let sentence = sentence.trim();
            !sentence.ends_with('?')
                && ACTION.is_match(sentence.strip_prefix("please ").unwrap_or(sentence))
        })
}

fn is_promise(reply: &AssistantMessage) -> bool {
    if reply.provider != PROVIDER_OPENAI_CODEX
        || reply.api != API_OPENAI_CODEX_RESPONSES
        || reply.model != ASTRA
        || reply.stop_reason != STOP_REASON_STOP
        || reply.stop_reason_raw.is_some()
        || reply.error_message.is_some()
        || reply.content.iter().any(|block| block.as_tool_call().is_some())
    {
        return false;
    }
    let mut texts = reply.content.iter().filter_map(ContentBlock::as_text);
    let (Some(text), None) = (texts.next(), texts.next()) else {
        return false;
    };
    parse_text_signature(text.text_signature.as_deref())
        .is_some_and(|sig| sig.phase.as_deref() == Some("final_answer"))
        && immediate_list(&text.text)
}

fn immediate_list(text: &str) -> bool {
    static QUALIFIED: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r#"[?"“”>]|```|\b(if|unless|once|until|after|when|pending|example|quote|plan)\b"#).unwrap()
    });
    let text = text.trim().to_ascii_lowercase();
    let Some((prefix, list)) = text.split_once("i will now:") else {
        return false;
    };
    if !prefix.is_empty() && !prefix.trim_end().ends_with(['.', '!']) {
        return false;
    }
    // Earlier sentences may explain a prior restriction. Only the lead-in
    // can qualify this promise; still reject quoted or fenced examples.
    let lead = prefix.trim_end().trim_end_matches(['.', '!']);
    if prefix.contains("```")
        || prefix.lines().any(|line| line.trim_start().starts_with('>'))
        || QUALIFIED.is_match(lead.rsplit(['.', '!', '\n']).next().unwrap_or_default())
    {
        return false;
    }
    let mut unconditional = false;
    let mut lines = list.lines().map(str::trim).filter(|line| !line.is_empty());
    while let Some(line) = lines.next() {
        let Some(step) = line.strip_prefix("- ") else {
            return false;
        };
        let step = step.trim_end_matches('.');
        // A trailing exclusion can constrain an action, never supply one.
        if let Some(objects) = step.strip_prefix("touch neither ") {
            return unconditional
                && lines.next().is_none()
                && !QUALIFIED.is_match(objects)
                && objects.split_once(" nor ").is_some_and(|(left, right)| {
                    !left.trim().is_empty() && !right.trim().is_empty()
                });
        }
        let optional = step.strip_suffix(" if needed");
        if !ACTION.is_match(step) || QUALIFIED.is_match(optional.unwrap_or(step)) {
            return false;
        }
        unconditional |= optional.is_none();
    }
    unconditional
}

pub(super) fn note_repeat(reply: &mut AssistantMessage) {
    if is_promise(reply) {
        // Leave the provider's signed text intact.
        reply.content.push(ContentBlock::Text(TextContent::new(
            "\n\n[Runtime: No tool was called. The promised work did not start during this request.]",
        )));
    }
}
