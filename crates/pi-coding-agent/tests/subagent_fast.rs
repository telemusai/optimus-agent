//! Exercise both spawn entry points without making provider requests.
use pi_agent_core::types::ThinkingLevel;
use pi_ai::{
    models::get_model,
    providers::faux::{faux_assistant_message, FauxAssistantContent},
    utils::event_stream::create_assistant_message_event_stream,
};
use pi_coding_agent::core::{
    agent_session::AgentSession,
    agent_session_services::AgentSessionCreationOptions,
    auth_storage::AuthStorage,
    model_registry::ModelRegistry,
    resource_loader::{DefaultResourceLoader, DefaultResourceLoaderOptions},
    sdk::{create_agent_session, CreateAgentSessionOptions},
    session_manager::SessionManager,
    settings_manager::SettingsManager,
};
use serde_json::json;
use std::sync::{Arc, Mutex};

const CODEX: &str = "openai-codex/gpt-6.3-astra";

async fn parent(dir: &tempfile::TempDir, fast: bool) -> Arc<AgentSession> {
    let cwd = dir.path().to_string_lossy().into_owned();
    let mut auth = AuthStorage::in_memory(Default::default(), None);
    for provider in ["google", "openai-codex"] {
        auth.set_runtime_api_key(provider, "synthetic-test-key");
    }
    let settings = Arc::new(Mutex::new(SettingsManager::in_memory(json!({
        "autoRefine":{"enabled":false}, "retry":{"enabled":false}, "compaction":{"enabled":false},
        "telemetryEnabled":false, "agentTracesEnabled":false
    }).as_object().unwrap().clone())));
    let loader = Arc::new(DefaultResourceLoader::new(DefaultResourceLoaderOptions {
        cwd: cwd.clone(),
        agent_dir: cwd.clone(),
        settings_manager: Some(settings.clone()),
        no_extensions: true,
        no_skills: true,
        no_prompt_templates: true,
        no_themes: true,
        no_context_files: true,
        bundled_skills_dir: Some(None),
        ..Default::default()
    }));
    loader.reload().await;
    let (model, tier) = if fast {
        (get_model("openai-codex", "gpt-6.3-astra"), "priority")
    } else {
        (get_model("google", "gemini-2.5-pro"), "default")
    };
    let session = create_agent_session(CreateAgentSessionOptions {
        cwd: Some(cwd.clone()),
        agent_dir: Some(cwd.clone()),
        model: Some(model.unwrap().clone()),
        service_tier: Some(Some(Some(tier.into()))),
        auth_storage: Some(Arc::new(tokio::sync::Mutex::new(AuthStorage::in_memory(
            Default::default(),
            None,
        )))),
        model_registry: Some(Arc::new(Mutex::new(ModelRegistry::in_memory(auth)))),
        settings_manager: Some(settings),
        resource_loader: Some(loader),
        session_manager: Some(Arc::new(Mutex::new(
            SessionManager::in_memory(Some(&cwd), Some(&cwd)).unwrap(),
        ))),
        tools: Some(vec!["subagent".into()]),
        creation: AgentSessionCreationOptions {
            prewarm_ipython_kernel: Some(false),
            telemetry_disabled: Some(true),
            rlm_session_dir: Some(cwd),
            rlm_max_depth: Some(2),
            ..Default::default()
        },
        ..Default::default()
    })
    .await
    .unwrap()
    .session;
    session.agent.set_stream_fn(Arc::new(|model, _, options| {
        Box::pin(async move {
            let stream = create_assistant_message_event_stream();
            let tier = options.stream.service_tier.flatten().unwrap_or_default();
            let mut reply = faux_assistant_message(
                FauxAssistantContent::Text(format!("{tier}\nRLM_CHILD_STATUS: complete")),
                None,
            );
            reply.model = model.id;
            reply.provider = model.provider;
            reply.api = model.api;
            stream.end(Some(reply));
            stream
        })
    }));
    session
}

async fn child(parent: &Arc<AgentSession>, id: String) -> Arc<AgentSession> {
    let result = parent
        .collect_rlm_children(&[id.clone()], 10000)
        .await
        .unwrap();
    parent
        .get_rlm_child_session(&id)
        .unwrap_or_else(|| panic!("{result:?}"))
}

#[tokio::test]
async fn gemini_can_spawn_fast_codex_without_affecting_parent() {
    let dir = tempfile::tempdir().unwrap();
    let parent = parent(&dir, false).await;
    let args = json!({"model": CODEX, "thinking":"high", "serviceTier":"priority"});
    let handle = parent
        .run_rlm_child("review", args.as_object().unwrap())
        .await
        .unwrap();
    assert_eq!(handle.model, CODEX);
    let reviewer = child(&parent, handle.rlm_child_id).await;
    assert_eq!(reviewer.thinking_level(), ThinkingLevel::High);
    assert_eq!(
        reviewer.service_tier().flatten().as_deref(),
        Some("priority")
    );
    reviewer.prompt_and_wait("follow-up", None).await.unwrap();
    assert_eq!(
        reviewer
            .messages()
            .iter()
            .filter(
                |m| pi_coding_agent::core::side_question::read_assistant_text(m)
                    == "priority\nRLM_CHILD_STATUS: complete"
            )
            .count(),
        2
    );
    assert_eq!(parent.service_tier().flatten().as_deref(), Some("default"));
    assert_eq!(parent.model().unwrap().provider, "google");
    parent.dispose_async(Some(false)).await;
}

#[tokio::test]
async fn bad_tiers_and_unsupported_priority_fail_before_admission() {
    let dir = tempfile::tempdir().unwrap();
    let parent = parent(&dir, false).await;
    for tier in [
        json!(null),
        json!(true),
        json!("ultrafast"),
        json!("priority"),
    ] {
        let args = json!({"serviceTier":tier});
        let error = parent
            .run_rlm_child("review", args.as_object().unwrap())
            .await
            .unwrap_err();
        assert!(
            error.contains(if tier == "priority" {
                "Fast is not supported"
            } else {
                "serviceTier"
            }),
            "{error}"
        );
    }
    assert!(parent.get_rlm_child_snapshots().is_empty());
    parent.dispose_async(Some(false)).await;
}

#[tokio::test]
async fn native_fast_is_spawn_only_and_false_overrides_inheritance() {
    let dir = tempfile::tempdir().unwrap();
    let parent = parent(&dir, true).await;
    let tool = parent
        .agent
        .state()
        .tools
        .unwrap()
        .into_iter()
        .find(|t| t.name == "subagent")
        .unwrap();
    assert_eq!(tool.parameters["properties"]["fast"]["type"], "boolean");
    for args in [
        json!({"action":"list","fast":true}),
        json!({"action":"collect","fast":false}),
        json!({"action":"spawn","prompt":"review","fast":"false"}),
    ] {
        assert!((tool.execute)("test".into(), args, None, None)
            .await
            .unwrap_err()
            .to_string()
            .contains("fast"));
    }
    for (flag, expected) in [
        (Some(false), "default"),
        (None, "priority"),
        (Some(true), "priority"),
    ] {
        let mut args = json!({"action":"spawn","prompt":"review"});
        if let Some(flag) = flag {
            args["fast"] = json!(flag);
        }
        let result = (tool.execute)("test".into(), args, None, None)
            .await
            .unwrap();
        let reviewer = child(
            &parent,
            result.details["rlm_child_id"].as_str().unwrap().into(),
        )
        .await;
        assert_eq!(reviewer.service_tier().flatten().as_deref(), Some(expected));
        assert_eq!(parent.service_tier().flatten().as_deref(), Some("priority"));
    }
    parent.dispose_async(Some(false)).await;
}
