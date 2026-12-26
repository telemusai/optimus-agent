//! Account-scoped GitHub Copilot prompt limits, separate from inference options.

use std::time::Duration;

use serde_json::Value;

use crate::utils::oauth::get_github_copilot_base_url;

/// Effective prompt limits with room for the shared maximum output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopilotContextTiers {
    pub default: u32,
    pub long_context: Option<u32>,
    pub max_output_tokens: u32,
}

const MAX_CATALOG_BYTES: usize = 2_000_000;
const REQUEST_FAILED: &str = "Could not read the GitHub Copilot model catalog";

fn catalog_url(access_token: &str) -> Result<String, String> {
    if access_token.trim().is_empty() {
        return Err("Missing GitHub Copilot access token".into());
    }
    let base = get_github_copilot_base_url(Some(access_token), None);
    match base.as_str() {
        "https://api.githubcopilot.com"
        | "https://api.individual.githubcopilot.com"
        | "https://api.business.githubcopilot.com"
        | "https://api.enterprise.githubcopilot.com" => Ok(format!("{base}/models")),
        _ => Err("Unsupported GitHub Copilot catalog endpoint".into()),
    }
}

fn catalog_request(access_token: &str) -> Result<reqwest::RequestBuilder, String> {
    let url = catalog_url(access_token)?;
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(5))
        .build()
        .map_err(|_| REQUEST_FAILED)?;
    Ok(client
        .get(url)
        .bearer_auth(access_token)
        .header(reqwest::header::ACCEPT, "application/json")
        .header(
            reqwest::header::USER_AGENT,
            concat!("optimus-agent/", env!("CARGO_PKG_VERSION")),
        )
        .header(
            "Editor-Version",
            concat!("optimus/", env!("CARGO_PKG_VERSION")),
        )
        .header("OpenAI-Intent", "model-access")
        .header("X-GitHub-Api-Version", "2025-05-01"))
}

fn catalog_error(status: reqwest::StatusCode) -> String {
    match status {
        reqwest::StatusCode::BAD_REQUEST => {
            "GitHub Copilot rejected the Optimus catalog request (HTTP 400).".into()
        }
        _ => format!("{REQUEST_FAILED} (HTTP {})", status.as_u16()),
    }
}

/// Use the short-lived Copilot access token, never the GitHub refresh token.
pub async fn fetch_copilot_context_tiers(
    access_token: &str,
    model_id: &str,
) -> Result<CopilotContextTiers, String> {
    let mut response = catalog_request(access_token)?
        .send()
        .await
        .map_err(|_| REQUEST_FAILED)?;
    if !response.status().is_success() {
        return Err(catalog_error(response.status()));
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|_| REQUEST_FAILED)? {
        if chunk.len() > MAX_CATALOG_BYTES - bytes.len() {
            return Err("GitHub Copilot model catalog is too large".into());
        }
        bytes.extend_from_slice(&chunk);
    }
    let catalog = serde_json::from_slice(&bytes).map_err(|_| REQUEST_FAILED)?;
    parse_copilot_context_tiers(&catalog, model_id)
}

fn tokens(value: &Value) -> Option<u32> {
    u32::try_from(value.as_u64()?).ok().filter(|n| *n > 0)
}

fn tier_prompt(tier: &Value) -> Option<&Value> {
    tier.get("max_prompt_tokens")
        .or_else(|| tier.get("context_max"))
}

fn context_tiers(model: &Value) -> Option<CopilotContextTiers> {
    let limits = &model["capabilities"]["limits"];
    let prices = &model["billing"]["token_prices"];
    let max_output_tokens = tokens(&limits["max_output_tokens"])?;
    let ceiling = match limits.get("max_context_window_tokens") {
        Some(value) => tokens(value)?.checked_sub(max_output_tokens)?,
        None => u32::MAX,
    };

    // The capability prompt is the fallback for catalogs without tier limits.
    // Only an explicit, larger prompt allowance can enable long_context.
    let capability = limits.get("max_prompt_tokens");
    let baseline = tokens(tier_prompt(&prices["default"]).or(capability)?)?;
    let default = match capability {
        Some(value) => baseline.min(tokens(value)?),
        None => baseline,
    }
    .min(ceiling);
    if default == 0 || default.checked_add(max_output_tokens).is_none() {
        return None;
    }
    let long_context = tier_prompt(&prices["long_context"])
        .and_then(tokens)
        .filter(|n| *n > baseline)
        .map(|n| n.min(ceiling))
        .filter(|n| *n > default && n.checked_add(max_output_tokens).is_some());
    Some(CopilotContextTiers {
        default,
        long_context,
        max_output_tokens,
    })
}

/// Match a single available model in the provider's `/models` response.
pub fn parse_copilot_context_tiers(
    catalog: &Value,
    model_id: &str,
) -> Result<CopilotContextTiers, String> {
    let models = catalog["data"].as_array().ok_or(REQUEST_FAILED)?;
    let mut matches = models
        .iter()
        .filter(|model| model["id"].as_str() == Some(model_id));
    let model = matches
        .next()
        .ok_or("Model not found in GitHub Copilot catalog")?;
    if model_id.trim().is_empty()
        || matches.next().is_some()
        || model["policy"]
            .get("state")
            .is_some_and(|state| state != "enabled")
    {
        return Err("Ambiguous or unavailable GitHub Copilot model".into());
    }
    context_tiers(model).ok_or_else(|| "Missing or invalid GitHub Copilot context limits".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn catalog() -> Value {
        json!({"data": [{
            "id": "test-model",
            "capabilities": {"limits": {
                "max_prompt_tokens": 200_000,
                "max_context_window_tokens": 265_536,
                "max_output_tokens": 65_536
            }}
        }]})
    }

    fn parse(body: &Value) -> Result<CopilotContextTiers, String> {
        parse_copilot_context_tiers(body, "test-model")
    }

    #[test]
    fn catalog_uses_optimus_identity_and_model_access_metadata() {
        let request = catalog_request("fixture").unwrap().build().unwrap();
        assert_eq!(request.method(), reqwest::Method::GET);
        assert_eq!(
            request.url().as_str(),
            "https://api.individual.githubcopilot.com/models"
        );
        let headers = request.headers();
        assert_eq!(headers["accept"], "application/json");
        assert_eq!(headers["authorization"], "Bearer fixture");
        assert_eq!(
            headers["user-agent"],
            concat!("optimus-agent/", env!("CARGO_PKG_VERSION"))
        );
        assert_eq!(
            headers["editor-version"],
            concat!("optimus/", env!("CARGO_PKG_VERSION"))
        );
        assert_eq!(headers["openai-intent"], "model-access");
        assert_eq!(headers["x-github-api-version"], "2025-05-01");
        assert!(!headers.contains_key("editor-plugin-version"));
        assert!(!headers.contains_key("copilot-integration-id"));
        assert!(catalog_error(reqwest::StatusCode::BAD_REQUEST)
            .contains("Optimus catalog request (HTTP 400)"));
    }

    #[test]
    fn only_trusted_copilot_api_origins() {
        assert_eq!(
            catalog_url("test;proxy-ep=proxy.business.githubcopilot.com;").unwrap(),
            "https://api.business.githubcopilot.com/models"
        );
        assert!(catalog_url(" ").is_err());
        for suffix in [".invalid", "@example.org", "/path", ":444", "?query"] {
            let token = format!("private;proxy-ep=proxy.individual.githubcopilot.com{suffix};");
            assert!(!catalog_url(&token).unwrap_err().contains("private"));
        }
    }

    #[test]
    fn single_tier_and_price_only_metadata_do_not_offer_more_tokens() {
        let mut body = catalog();
        let expected = CopilotContextTiers {
            default: 200_000,
            long_context: None,
            max_output_tokens: 65_536,
        };
        assert_eq!(parse(&body).unwrap(), expected);
        body["data"][0]["capabilities"]["limits"]["max_context_window_tokens"] = json!(1_048_576);
        body["data"][0]["billing"]["token_prices"] = json!({
            "default": {"input": 0.5}, "long_context": {"input": 3}
        });
        assert_eq!(parse(&body).unwrap(), expected);
    }

    #[test]
    fn tier_prompts_respect_total_less_shared_output() {
        let mut body = catalog();
        body["data"][0]["billing"]["token_prices"] = json!({
            "default": {"max_prompt_tokens": 200_000},
            "long_context": {"max_prompt_tokens": 983_040}
        });
        assert_eq!(parse(&body).unwrap().long_context, None);
        body["data"][0]["capabilities"]["limits"]["max_context_window_tokens"] = json!(1_048_576);
        assert_eq!(
            parse(&body).unwrap(),
            CopilotContextTiers {
                default: 200_000,
                long_context: Some(983_040),
                max_output_tokens: 65_536,
            }
        );
        body["data"][0]["capabilities"]["limits"]["max_context_window_tokens"] = json!(240_000);
        let limited = parse(&body).unwrap();
        assert_eq!(limited.default, 174_464);
        assert_eq!(limited.long_context, None);
    }

    #[test]
    fn legacy_context_max_only_when_canonical_key_absent() {
        let mut body = catalog();
        body["data"][0]["capabilities"]["limits"] = json!({"max_output_tokens": 8192});
        body["data"][0]["billing"]["token_prices"] = json!({
            "default": {"context_max": 50_000}, "long_context": {"context_max": 100_000}
        });
        assert_eq!(parse(&body).unwrap().default, 50_000);
        assert_eq!(parse(&body).unwrap().long_context, Some(100_000));
        for bad in [
            json!(0),
            json!(-1),
            json!(1.5),
            json!(null),
            json!("75000"),
            json!(true),
            json!(50_000),
            json!(49_999),
            json!(u32::MAX),
            json!(u64::MAX),
        ] {
            body["data"][0]["billing"]["token_prices"]["long_context"]["max_prompt_tokens"] = bad;
            assert_eq!(parse(&body).unwrap().long_context, None);
        }
    }

    #[test]
    fn malformed_or_missing_limits_are_not_guessed() {
        for bad in [
            json!({}),
            json!({"max_prompt_tokens": 2}),
            json!({"max_output_tokens": 1}),
            json!({"max_output_tokens": 0, "max_prompt_tokens": 2}),
            json!({"max_output_tokens": 1, "max_prompt_tokens": 2, "max_context_window_tokens": 1}),
            json!({"max_output_tokens": 1, "max_prompt_tokens": "2"}),
        ] {
            let mut body = catalog();
            body["data"][0]["capabilities"]["limits"] = bad;
            assert!(parse(&body).is_err());
        }
        let mut body = catalog();
        body["data"][0]["billing"]["token_prices"]["default"] = json!({"max_prompt_tokens": -1});
        assert!(parse(&body).is_err());
    }

    #[test]
    fn model_must_be_unique_exact_and_available() {
        let mut body = catalog();
        assert!(parse_copilot_context_tiers(&body, "TEST-MODEL").is_err());
        let duplicate = body["data"][0].clone();
        body["data"][0]["policy"] = json!({"state": "disabled"});
        assert!(parse(&body).is_err());
        body["data"].as_array_mut().unwrap().push(duplicate);
        assert!(parse(&body).is_err());
    }
}
