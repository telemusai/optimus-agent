//! Offline metadata/serialization tests. No provider calls or real credentials.
use pi_ai::models::{get_model, get_supported_thinking_levels, supports_fast_mode};
use pi_ai::providers::openai_codex_responses::{
    build_request_body, build_sse_headers, OpenAICodexResponsesOptions,
};
use pi_ai::types::{Context, InputModality, StreamOptions};
use serde_json::json;

#[test]
fn codex_sol_luna_catalog_preserves_reviewed_metadata() {
    for (id, context_window, input_cost, output_cost) in [
        ("gpt-6.2-sol", 500_000.0, 2.0, 10.0),
        ("gpt-6.1-sol", 272_000.0, 2.0, 10.0),
        ("gpt-6-sol", 272_000.0, 2.0, 10.0),
        ("gpt-6-luna", 272_000.0, 0.1, 0.5),
    ] {
        let model = get_model("openai-codex", id).expect("reviewed subscription model");
        assert_eq!(model.id, id);
        assert_eq!(model.provider, "openai-codex");
        assert_eq!(model.api, "openai-codex-responses");
        assert_eq!(model.base_url, "https://chatgpt.com/backend-api");
        assert_eq!(model.context_window, context_window);
        assert_eq!(model.max_tokens, 128_000.0);
        assert_eq!(model.input, vec![InputModality::Text, InputModality::Image]);
        assert_eq!(model.cost.input, input_cost);
        assert_eq!(model.cost.output, output_cost);
        assert_eq!(get_supported_thinking_levels(model), vec!["low", "medium", "high", "xhigh", "max"]);
        // Fast-mode eligibility does not change the reviewed catalog prices.
        if id == "gpt-6-luna" {
            assert!(!supports_fast_mode(model));
        } else {
            assert!(supports_fast_mode(model));
        }
    }
}

#[test]
fn codex_subscription_requests_keep_ids_reasoning_and_existing_auth_shape() {
    for id in ["gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-sol", "gpt-6-sol", "gpt-6-luna"] {
        let model = get_model("openai-codex", id).unwrap();
        let efforts = ["low", "medium", "high", "xhigh", "max"];
        assert_eq!(get_supported_thinking_levels(model), efforts);
        for effort in efforts {
            let options = OpenAICodexResponsesOptions {
                reasoning_effort: Some(effort.to_string()),
                ..Default::default()
            };
            let body = build_request_body(model, &Context::default(), Some(&options)).unwrap();
            assert_eq!(body["model"], json!(id));
            assert_eq!(body["reasoning"]["effort"], json!(effort));
            assert_eq!(body["store"], json!(false));
            assert_eq!(body["stream"], json!(true));
            assert_eq!(body["tool_choice"], json!("auto"));
            assert!(!body.contains_key("authorization"));
            assert!(!body.contains_key("chatgpt-account-id"));
        }
        let headers = build_sse_headers(None, None, "fixture-account", "synthetic-token", None);
        assert_eq!(headers["Authorization"], "Bearer synthetic-token");
        assert_eq!(headers["chatgpt-account-id"], "fixture-account");
    }
}

#[test]
fn codex_astra_63_persistent_is_opt_in_and_turn_scoped() {
    use pi_ai::types::{Message, UserContent, UserMessage};
    let model = get_model("openai-codex", "gpt-6.3-astra").unwrap();
    assert_eq!(model.context_window, 272_000.0);
    assert_eq!(model.max_tokens, 128_000.0);
    assert_eq!(model.input, vec![InputModality::Text, InputModality::Image]);
    assert!(supports_fast_mode(model));
    assert!(!pi_ai::models::supports_ultrafast_mode(model));
    let levels = ["low", "medium", "high", "xhigh", "persistent", "max"];
    assert_eq!(get_supported_thinking_levels(model), levels);
    let context = Context::new(Some("Keep this prompt".into()), vec![
        Message::User(UserMessage::new(UserContent::Text("first".into()), 0)),
        Message::User(UserMessage::new(UserContent::Text("second".into()), 86_400_000)),
    ], None);
    for level in levels {
        let options = OpenAICodexResponsesOptions {
            reasoning_effort: Some(level.into()),
            ..Default::default()
        };
        let body = build_request_body(model, &context, Some(&options)).unwrap();
        assert_eq!(body["model"], "gpt-6.3-astra");
        assert_eq!(body["instructions"], "Keep this prompt");
        assert_eq!(body["store"], false);
        assert_eq!(body["stream"], true);
        let input = body["input"].as_array().unwrap();
        if level == "persistent" {
            assert_eq!(body["reasoning"]["effort"], "disabled");
            assert_eq!(input.len(), 3);
            assert_eq!(input[0]["role"], "developer");
            let instructions = input[0]["content"][0]["text"].as_str().unwrap();
            assert!(instructions.starts_with("<persistent_mode>"));
            assert!(instructions.contains("1970-01-03T00:00:00Z"));
            let previous = get_model("openai-codex", "gpt-6.2-astra").unwrap();
            assert!(build_request_body(previous, &context, Some(&options)).is_err());
        } else {
            assert_eq!(body["reasoning"]["effort"], level);
            assert_eq!(input.len(), 2);
        }
    }
}

#[test]
fn codex_gpt6_fast_requests_preserve_nullable_service_tier() {
    for id in ["gpt-6-astra", "gpt-6-sol", "gpt-6.1-sol", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra"] {
        let model = get_model("openai-codex", id).expect("requested Codex model");
        assert!(supports_fast_mode(model), "openai-codex/{id}");
        let mut tiers = vec![
            None,
            Some(Some("priority".to_string())),
            Some(Some("default".to_string())),
            Some(None),
        ];
        if pi_ai::models::supports_ultrafast_mode(model) {
            tiers.push(Some(Some("ultrafast".to_string())));
        }
        for service_tier in tiers {
            let base = StreamOptions {
                service_tier: service_tier.clone(),
                api_key: Some("synthetic-token".to_string()),
                session_id: Some("fixture-fast-session".to_string()),
                ..Default::default()
            };
            let mut options = OpenAICodexResponsesOptions::from_base(&base);
            options.reasoning_effort = Some("high".to_string());
            assert_eq!(options.service_tier, service_tier);
            let body = build_request_body(model, &Context::default(), Some(&options)).unwrap();
            let expected = service_tier.map(|tier| tier.map(serde_json::Value::String)
                .unwrap_or(serde_json::Value::Null));
            assert_eq!(body.get("service_tier"), expected.as_ref(), "{id}");
            let serialized = serde_json::to_string(&body).unwrap();
            let wire: serde_json::Value = serde_json::from_str(&serialized).unwrap();
            assert_eq!(wire.get("service_tier"), expected.as_ref(), "{id}");
            assert_eq!(wire["model"], id);
            assert_eq!(wire["reasoning"]["effort"], "high");
            assert_eq!(wire["store"], false);
            assert_eq!(wire["stream"], true);
            assert_eq!(wire["prompt_cache_key"], "fixture-fast-session");
            assert!(!body.contains_key("authorization"));
            assert!(!body.contains_key("chatgpt-account-id"));
            assert!(!serialized.contains("synthetic-token"));
        }
        assert!(!build_request_body(model, &Context::default(), None).unwrap()
            .contains_key("service_tier"));
    }
}

#[test]
fn copilot_sol_luna_metadata_matches_sanitized_provider_catalog() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "fixtures/copilot-sol-luna-catalog.json")).unwrap();
    let rows = fixture["models"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    for row in rows {
        let id = row["id"].as_str().unwrap();
        let model = get_model("github-copilot", id).unwrap();
        assert_eq!(model.id, id);
        assert_eq!(model.api, "openai-responses");
        assert_eq!(model.context_window, row["limits"]["max_context_window_tokens"].as_f64().unwrap());
        assert_eq!(model.max_input_tokens, row["limits"]["max_prompt_tokens"].as_f64());
        assert_eq!(pi_ai::models::get_model_input_limit(model), 272_000.0);
        assert_eq!(model.max_tokens, row["limits"]["max_output_tokens"].as_f64().unwrap());
        assert_eq!(model.input, vec![InputModality::Text, InputModality::Image]);
        assert_eq!(row["supports"]["vision"], true);
        assert_eq!(row["supports"]["tool_calls"], true);
        assert_eq!(row["supports"]["parallel_tool_calls"], true);
        assert_eq!(row["supported_endpoints"], json!(["/responses"]));
        assert_eq!(get_supported_thinking_levels(model), vec!["off", "low", "medium", "high", "xhigh", "max"]);
        let wire_levels: Vec<String> = get_supported_thinking_levels(model).into_iter()
            .map(|level| model.thinking_level_map_get(&level).flatten().unwrap_or(level)).collect();
        assert_eq!(json!(wire_levels), row["supports"]["reasoning_effort"]);
        assert!(!supports_fast_mode(model));
    }
}

#[test]
fn copilot_sol_luna_requests_keep_subscription_auth_routing_and_exact_ids() {
    use pi_ai::copilot_client_version::COPILOT_CLIENT_HEADERS;
    use pi_ai::providers::openai_responses::{build_params, create_client, OpenAIResponsesOptions};
    use pi_ai::types::{StreamOptions, Tool};
    use pi_ai::utils::oauth::github_copilot::github_copilot_oauth_provider;
    use pi_ai::utils::oauth::types::OAuthCredentials;
    let provider = github_copilot_oauth_provider();
    let credentials = OAuthCredentials {
        access: "synthetic;proxy-ep=proxy.business.githubcopilot.com;".to_string(),
        ..Default::default()
    };
    let token = (provider.get_api_key)(&credentials);
    for id in ["gpt-6-sol", "gpt-6-luna"] {
        let built_in = get_model("github-copilot", id).unwrap().clone();
        let routed = provider.modify_models.as_ref().unwrap()(vec![built_in], &credentials);
        let model = &routed[0];
        assert_eq!(model.id, id);
        let context = Context::new(None, Vec::new(), Some(vec![Tool {
            name: "fixture_tool".to_string(), description: "Offline fixture".to_string(),
            parameters: json!({"type": "object", "properties": {}}),
        }]));
        let client = create_client(model, &context, Some(&token), None, None, None).unwrap();
        assert_eq!(client.api_key, token);
        assert_eq!(client.base_url, "https://api.business.githubcopilot.com");
        for (name, value) in COPILOT_CLIENT_HEADERS {
            assert_eq!(client.default_headers.get(name), Some(&Some(value.to_string())));
        }
        for level in ["off", "low", "medium", "high", "xhigh", "max"] {
            let options = OpenAIResponsesOptions {
                reasoning_effort: Some(level.to_string()),
                service_tier: Some(Some("priority".to_string())),
                stream: StreamOptions { max_tokens: Some(128_000.0), ..Default::default() },
                ..Default::default()
            };
            let body = build_params(model, &context, Some(&options)).unwrap();
            assert_eq!(body["model"], id);
            assert_eq!(body["reasoning"]["effort"], if level == "off" { "none" } else { level });
            assert_eq!(body["max_output_tokens"].as_u64(), Some(128_000));
            assert_eq!(body["store"], false);
            assert_eq!(body["stream"], true);
            assert_eq!(body["tools"][0]["name"], "fixture_tool");
            assert!(!body.contains_key("service_tier"));
            assert!(!body.contains_key("authorization"));
            assert!(!serde_json::to_string(&body).unwrap().contains("synthetic"));
        }
    }
}

#[test]
fn gpt_61_api_limits_are_separate_from_codex_subscription_limits() {
    let api = get_model("openai", "gpt-6.1-sol").unwrap();
    let codex = get_model("openai-codex", "gpt-6.1-sol").unwrap();
    assert_eq!(api.api, "openai-responses");
    assert_eq!(api.base_url, "https://api.openai.com/v1");
    assert_eq!(api.context_window, 1_050_000.0);
    assert_eq!(api.max_input_tokens, Some(922_000.0));
    assert_eq!(api.max_tokens, 128_000.0);
    assert_eq!(codex.context_window, 272_000.0);
    let options = pi_ai::providers::openai_responses::OpenAIResponsesOptions {
        reasoning_effort: Some("max".into()),
        stream: pi_ai::types::StreamOptions { max_tokens: Some(128_000.0), ..Default::default() },
        ..Default::default()
    };
    let body = pi_ai::providers::openai_responses::build_params(api, &Context::default(), Some(&options)).unwrap();
    assert_eq!(body["model"], "gpt-6.1-sol");
    assert_eq!(body["max_output_tokens"].as_u64(), Some(128_000));
    assert_eq!(body["reasoning"]["effort"], "max");
    assert_eq!(api.cost.cache_read, 0.1);
    assert_eq!(codex.cost.cache_read, 0.1);
    assert_eq!(get_supported_thinking_levels(api), vec!["low", "medium", "high", "xhigh", "max"]);
}
