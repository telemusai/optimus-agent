use super::*;
use pi_ai::copilot_context::{parse_copilot_context_tiers, CopilotContextTiers};

fn fixture(long: bool) -> CopilotContextTiers {
    let mut entry = serde_json::json!({
        "id": "fixture",
        "capabilities": {"limits": {
            "max_prompt_tokens": 200000, "max_context_window_tokens": 265536, "max_output_tokens": 65536
        }}
    });
    if long {
        entry["capabilities"]["limits"]["max_context_window_tokens"] = Value::from(1048576);
        entry["billing"] = serde_json::json!({"token_prices": {
            "default": {"max_prompt_tokens": 200000}, "long_context": {"max_prompt_tokens": 983040}
        }});
    }
    parse_copilot_context_tiers(&serde_json::json!({"data": [entry]}), "fixture").unwrap()
}

fn copilot_session() -> Arc<AgentSession> {
    let agent = ScriptedAgent::new(vec![]);
    agent.state.lock().unwrap().model = Model {
        provider: "github-copilot".into(),
        id: "fixture".into(),
        context_window: 128000.0,
        max_tokens: 8192.0,
        ..Default::default()
    };
    test_session(agent)
}

#[tokio::test]
async fn copilot_context_reversible_compaction_and_accounting() {
    let session = copilot_session();
    let other = copilot_session();
    let epoch = session.session_input_pump_epoch.load(Ordering::SeqCst);
    let mut settings = session.compaction_settings();
    settings.enabled = true;
    settings.reserve_tokens = 16384.0;
    settings.trigger_threshold = None;
    for (tier, long, budget, boundary) in [
        ("default", false, 200000.0, 183616.0),
        ("long_context", true, 983040.0, 250000.0),
        ("default", true, 200000.0, 183616.0),
    ] {
        let current = session.agent.model();
        session
            .apply_copilot_context(current, Some(tier), epoch, fixture(long))
            .unwrap();
        let model = session.agent.state().model;
        assert_eq!(get_model_input_limit(&model), budget);
        assert_eq!(model.max_tokens, 65536.0);
        assert_eq!(session.get_context_usage().unwrap().context_window, budget);
        assert!(!should_compact_for_model(boundary - 1.0, &model, &settings));
        assert!(should_compact_for_model(boundary, &model, &settings));
        assert_eq!(other.agent.model().context_window, 128000.0);
    }
}

#[tokio::test]
async fn copilot_context_refusals_preserve_selection() {
    let session = copilot_session();
    let model = session.agent.model();
    let epoch = session.session_input_pump_epoch.load(Ordering::SeqCst);
    let status = session
        .apply_copilot_context(model.clone(), None, epoch, fixture(false))
        .unwrap();
    assert!(status.contains("long_context unavailable"));
    assert!(session
        .apply_copilot_context(model.clone(), Some("long_context"), epoch, fixture(false))
        .is_err());
    assert!(session
        .apply_copilot_context(
            model.clone(),
            Some("long_context"),
            epoch + 1,
            fixture(true)
        )
        .is_err());
    assert!(session
        .copilot_context_command("unknown", epoch)
        .await
        .unwrap_err()
        .contains("Usage"));
    assert!(session
        .copilot_context_command("status", epoch)
        .await
        .unwrap_err()
        .contains("login"));
    assert_eq!(session.agent.model(), model);
    assert!(session.copilot_context_tier.lock().unwrap().is_none());
    let other = test_session(ScriptedAgent::new(vec![]));
    assert!(other
        .copilot_context_command("default", 0)
        .await
        .unwrap_err()
        .contains("Select"));
}

#[tokio::test]
async fn copilot_context_preserves_user_caps() {
    let session = copilot_session();
    let epoch = session.session_input_pump_epoch.load(Ordering::SeqCst);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("models.json");
    let config = serde_json::json!({"providers": {"github-copilot": {"models": [{
        "id": "fixture", "name": "Fixture", "api": "openai-responses",
        "contextWindow": 138192, "maxInputTokens": 140000, "maxTokens": 8192
    }]}}});
    std::fs::write(&path, config.to_string()).unwrap();
    *session.model_registry.lock().unwrap() = crate::core::model_registry::ModelRegistry::create(
        crate::core::auth_storage::AuthStorage::in_memory(Default::default(), None),
        Some(path.to_string_lossy().into_owned()),
    );
    session.refresh_current_model_from_registry("github-copilot");
    let model = session.agent.model();
    assert!(model.max_tokens_explicit);
    assert!(session
        .apply_copilot_context(model.clone(), Some("long_context"), epoch, fixture(true))
        .is_err());
    assert_eq!(session.agent.model(), model);
    session
        .apply_copilot_context(model, Some("default"), epoch, fixture(true))
        .unwrap();
    assert_eq!(get_model_input_limit(&session.agent.model()), 130000.0);
    assert_eq!(session.agent.model().max_tokens, 8192.0);
    session.refresh_current_model_from_registry("other-provider");
    assert_eq!(
        *session.copilot_context_tier.lock().unwrap(),
        Some("default")
    );
    assert_eq!(get_model_input_limit(&session.agent.model()), 130000.0);
    session.refresh_current_model_from_registry("github-copilot");
    assert!(session.copilot_context_tier.lock().unwrap().is_none());
}
