use super::*;
use pi_ai::copilot_context::{parse_copilot_context_tiers, CopilotContextTiers};

#[test]
fn copilot_context_accepts_only_public_github_logins() {
    use super::super::copilot_context::public_github;

    assert!(public_github(None));
    assert!(public_github(Some(&Value::from("github.com"))));
    for marker in [
        Value::from("enterprise.example"),
        Value::from("github.com.example"),
        Value::from("github.com@evil.example"),
        Value::from("https://github.com"),
        Value::from("GitHub.com"),
        Value::from("github.com "),
        Value::from(""),
        Value::Null,
        Value::Bool(false),
        Value::from(1),
    ] {
        assert!(!public_github(Some(&marker)), "{marker}");
    }
}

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
async fn copilot_context_queue_reports_each_rejection_once() {
    for (provider, text, expected) in [
        ("ollama-cloud", "/copilot-context status", "/model"),
        ("ollama-cloud", "/copilot-context", "/model"),
        ("ollama-cloud", "/copilot-context long_context", "/model"),
        ("github-copilot", "/copilot-context unknown", "Usage:"),
        ("github-copilot", "/copilot-context default", "/login"),
        ("github-copilot", "/copilot-context status", "/login"),
        ("github-copilot", "/copilot-context", "/login"),
    ] {
        let session = copilot_session();
        if provider == "ollama-cloud" {
            session.agent.update_state(Box::new(|state| {
                state.model.provider = "ollama-cloud".into();
                state.model.id = "glm-5.4".into();
            }));
        }
        if text == "/copilot-context" && provider == "github-copilot" {
            let epoch = session.session_input_pump_epoch.load(Ordering::SeqCst);
            session
                .apply_copilot_context(session.agent.model(), Some("default"), epoch, fixture(true))
                .unwrap();
        }
        let before = session.agent.model();
        let tier = session.copilot_context_tier.lock().unwrap().clone();
        let results = Arc::new(Mutex::new(Vec::new()));
        let seen = results.clone();
        session.subscribe(Arc::new(move |event| {
            if let AgentSessionEvent::MessageEnd {
                message:
                    AgentMessage::Custom(CustomAgentMessage::Custom {
                        custom_type,
                        display,
                        details,
                        ..
                    }),
            } = event
            {
                if custom_type == "session_slash_command_result" {
                    seen.lock().unwrap().push((display, details));
                }
            }
        }));
        session.prompt_until_accepted(text, None).await.unwrap();
        session.wait_for_session_input_idle().await.unwrap();

        let entries = session.session_manager.lock().unwrap().get_entries();
        let rows: Vec<_> = entries
            .iter()
            .filter(|row| row.get("type").and_then(Value::as_str) == Some("custom_message"))
            .collect();
        assert_eq!(rows.len(), 2, "{text}: expected command and result");
        assert_eq!(rows[0]["customType"], "session_slash_command");
        assert_eq!(rows[0]["content"], text);
        let result = rows[1];
        assert_eq!(result["customType"], "session_slash_command_result");
        assert_eq!(result["display"], true);
        let details = &result["details"];
        assert_eq!(details["command"], rows[0]["details"]["command"]);
        assert_eq!(details["command"]["text"], text);
        assert_eq!(details["success"], false);
        assert_eq!(details["severity"], "error");
        let error = details["error"].as_str().unwrap();
        assert!(error.contains(expected), "{text}: {error}");
        assert_eq!(result["content"], format!("Command failed: {error}"));
        assert_eq!(*results.lock().unwrap(), [(true, Some(details.clone()))]);
        assert_eq!(session.agent.model(), before);
        assert_eq!(*session.copilot_context_tier.lock().unwrap(), tier);
        if provider == "github-copilot"
            && matches!(text, "/copilot-context" | "/copilot-context status")
        {
            assert!(error.contains("Live Copilot lookup failed"));
            assert!(error.contains("Tiers unknown"));
            assert!(!error.contains("unavailable"));
            assert!(error.contains("Local model: fixture"));
            assert!(error.contains(&format!(
                "Active: {}",
                tier.as_ref().map_or("configured", |s| s.tier)
            )));
            assert!(error.contains(&format!(
                "Effective prompt limit: {} tokens",
                get_model_input_limit(&before)
            )));
        }
        session.dispose_async(Some(false)).await;
    }
}

fn fixture_login(session: &AgentSession, access: &str) {
    use crate::core::auth_storage::{AuthCredential, AuthStorage};
    use pi_ai::utils::oauth::types::OAuthCredentials;
    let login = AuthCredential::OAuth {
        credentials: OAuthCredentials {
            access: access.into(),
            refresh: "fixture-refresh".into(),
            expires: now_ms() + 3600000.0,
            extra: [("enterpriseUrl".into(), Value::from("github.com"))]
                .into_iter()
                .collect(),
        },
    };
    let auth = AuthStorage::in_memory(
        [("github-copilot".into(), login)].into_iter().collect(),
        None,
    );
    *session.model_registry.lock().unwrap() =
        crate::core::model_registry::ModelRegistry::in_memory(auth);
}

async fn queued(session: &Arc<AgentSession>, args: &str, success: bool, expected: &str) {
    let command = format!("/copilot-context {args}");
    let count = session.session_manager.lock().unwrap().get_entries().len();
    session.prompt_until_accepted(&command, None).await.unwrap();
    session.wait_for_session_input_idle().await.unwrap();
    let entries = session.session_manager.lock().unwrap().get_entries();
    let rows: Vec<_> = entries[count..]
        .iter()
        .filter(|r| r["type"] == "custom_message")
        .collect();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["content"], command);
    let result = rows[1];
    assert_eq!(result["customType"], "session_slash_command_result");
    assert_eq!(result["display"], true);
    assert_eq!(result["details"]["command"], rows[0]["details"]["command"]);
    let text = result["content"].as_str().unwrap();
    assert!(text.contains(expected), "{command}: {text}");
    assert_eq!(result["details"]["success"], success);
    assert_eq!(
        result["details"]["severity"],
        if success { "info" } else { "error" }
    );
    assert!(!text.contains("fixture-refresh"));
}

#[tokio::test]
async fn copilot_context_queue_switches_and_restores_only_the_same_model() {
    let agent = ScriptedAgent::new(vec![]);
    let configured = Model {
        provider: "github-copilot".into(),
        id: "fixture".into(),
        base_url: "https://api.individual.githubcopilot.com".into(),
        context_window: 128000.0,
        max_tokens: 8192.0,
        max_tokens_explicit: true,
        ..Default::default()
    };
    agent.state.lock().unwrap().model = configured.clone();
    let session = AgentSession::with_copilot_catalog(
        test_session_config(agent, None, false),
        |access, id| {
            Box::pin(async move {
                assert_eq!(id, "fixture");
                match access.as_str() {
                    "both" => Ok(fixture(true)),
                    "single" => Ok(fixture(false)),
                    "rejected" => Err("Catalog request rejected (HTTP 400).".into()),
                    _ => panic!("unexpected catalog request"),
                }
            })
        },
    )
    .unwrap();
    fixture_login(&session, "both");
    queued(&session, "status", true, "Active: configured").await;
    assert_eq!(session.agent.model(), configured);
    queued(&session, "default", true, "Active: default").await;
    assert_eq!(get_model_input_limit(&session.agent.model()), 200000.0);
    queued(&session, "long_context", true, "Active: long_context").await;
    let selected = session.agent.model();
    assert_eq!(get_model_input_limit(&selected), 983040.0);
    assert_eq!(selected.max_tokens, 8192.0);
    let active = session.copilot_context_tier.lock().unwrap().clone();
    for (access, expected) in [
        ("single", "does not advertise"),
        ("rejected", "HTTP 400"),
        ("bad;proxy-ep=proxy.business.githubcopilot.com;", "endpoint"),
    ] {
        fixture_login(&session, access);
        queued(&session, "long_context", false, expected).await;
        assert_eq!(session.agent.model(), selected);
        assert_eq!(*session.copilot_context_tier.lock().unwrap(), active);
    }
    fixture_login(&session, "rejected");
    queued(&session, "status", false, "Active: long_context").await;
    queued(&session, "default", true, "Restored configured limits").await;
    assert_eq!(session.agent.model(), configured);
    assert!(session.copilot_context_tier.lock().unwrap().is_none());
    fixture_login(&session, "both");
    queued(&session, "long_context", true, "Active: long_context").await;
    session
        .agent
        .update_state(Box::new(|s| s.model.id = "changed".into()));
    let changed = session.agent.model();
    fixture_login(&session, "bad;proxy-ep=proxy.business.githubcopilot.com;");
    queued(&session, "default", false, "endpoint").await;
    assert_eq!(session.agent.model(), changed);
    session.dispose_async(Some(false)).await;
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
        session
            .copilot_context_tier
            .lock()
            .unwrap()
            .as_ref()
            .map(|s| s.tier),
        Some("default")
    );
    assert_eq!(get_model_input_limit(&session.agent.model()), 130000.0);
    session.refresh_current_model_from_registry("github-copilot");
    assert!(session.copilot_context_tier.lock().unwrap().is_none());
}
