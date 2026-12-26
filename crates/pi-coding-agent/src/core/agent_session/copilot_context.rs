//! Explicit, session-only prompt budgets. No model registry or inference wire override.
use super::*;
use crate::core::auth_storage::AuthCredential;
use pi_ai::copilot_context::{fetch_copilot_context_tiers, CopilotContextTiers};
use pi_ai::utils::oauth::get_github_copilot_base_url;

const PROVIDER: &str = "github-copilot";
const LOGIN: &str = "Use /login for GitHub Copilot with its direct API endpoint first.";

pub(super) type CatalogFetch = fn(String, String) -> BoxFuture<Result<CopilotContextTiers, String>>;

pub(super) fn fetch_catalog(
    token: String,
    id: String,
) -> BoxFuture<Result<CopilotContextTiers, String>> {
    Box::pin(async move { fetch_copilot_context_tiers(&token, &id).await })
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Selection {
    pub(super) tier: &'static str,
    configured: Model,
    applied: Model,
}

// Public GitHub logins can store the default domain explicitly.
pub(super) fn public_github(marker: Option<&Value>) -> bool {
    marker.is_none_or(|domain| domain.as_str() == Some("github.com"))
}

fn effective_model(
    model: &Model,
    prompt: u32,
    output: u32,
    (context_cap, input_cap): (Option<f64>, Option<f64>),
) -> Result<Model, String> {
    let mut next = model.clone();
    let mut max_output = f64::from(output);
    if model.max_tokens_explicit {
        max_output = max_output.min(model.max_tokens);
    }
    let mut input = f64::from(prompt);
    if let Some(cap) = input_cap {
        input = input.min(cap.floor());
    }
    if let Some(cap) = context_cap {
        input = input.min((cap - max_output).floor());
    }
    if input < 1.0 || max_output < 1.0 {
        return Err("Configured context cannot fit the Copilot output allowance.".into());
    }
    next.max_input_tokens = Some(input);
    next.context_window = input + max_output;
    next.max_tokens = max_output;
    next.default_max_tokens = model.default_max_tokens.map(|n| n.min(max_output));
    Ok(next)
}

impl AgentSession {
    pub(super) async fn copilot_context_command(
        &self,
        args: &str,
        epoch: u64,
    ) -> Result<String, String> {
        let selection = match args.trim() {
            "" | "status" => None,
            "default" => Some("default"),
            "long_context" => Some("long_context"),
            _ => return Err("Usage: /copilot-context [status|default|long_context]".into()),
        };
        let model = self.agent.model();
        if model.provider != PROVIDER {
            return Err("Select a GitHub Copilot model with /model first.".into());
        }
        match self.discover_copilot_context(&model).await {
            Ok(tiers) => self.apply_copilot_context(model, selection, epoch, tiers),
            Err(error) => {
                let mut active = self.copilot_context_tier.lock().unwrap();
                if self.session_input_pump_epoch.load(Ordering::SeqCst) != epoch
                    || self.agent.model() != model
                {
                    return Err(
                        "Model or session changed during Copilot discovery. Retry the command."
                            .into(),
                    );
                }
                let current = active.as_ref().filter(|s| s.applied == model);
                if selection == Some("default") {
                    if let Some(saved) = current {
                        let configured = saved.configured.clone();
                        let input = get_model_input_limit(&configured);
                        self.replace_context_model(model, configured, epoch)?;
                        *active = None;
                        return Ok(format!("{error} Live tiers unknown. Restored configured limits in this chat ({input} input), not a verified Copilot default."));
                    }
                    return Err(error);
                }
                if selection.is_some() {
                    return Err(format!("Cannot verify long_context. No change. {error}"));
                }
                let tier = current.map_or("configured", |s| s.tier);
                Err(format!(
                    "Live Copilot lookup failed. Tiers unknown. Local model: {}. Active: {tier}. Effective prompt limit: {} tokens. {error}",
                    model.id, get_model_input_limit(&model)
                ))
            }
        }
    }

    fn replace_context_model(&self, model: Model, next: Model, epoch: u64) -> Result<(), String> {
        let applied = Arc::new(AtomicBool::new(false));
        let success = applied.clone();
        if self.session_input_pump_epoch.load(Ordering::SeqCst) == epoch {
            self.agent.update_state(Box::new(move |state| {
                if state.model == model {
                    state.model = next;
                    success.store(true, Ordering::SeqCst);
                }
            }));
        }
        if !applied.load(Ordering::SeqCst) {
            return Err(
                "Model or session changed during Copilot discovery. Retry the command.".into(),
            );
        }
        Ok(())
    }

    async fn discover_copilot_context(&self, model: &Model) -> Result<CopilotContextTiers, String> {
        let endpoint = model.base_url.clone();
        let token =
            crate::core::sdk::with_model_registry(self.model_registry.clone(), move |registry| {
                Box::pin(async move {
                    let Some(AuthCredential::OAuth { credentials }) = registry.auth_storage().get(PROVIDER) else {
                        return Err(LOGIN);
                    };
                    // Check before key resolution: expired credentials can trigger a refresh.
                    if !public_github(credentials.extra.get("enterpriseUrl")) {
                        return Err("Copilot context discovery does not support enterprise URLs.");
                    }
                    let key = registry.get_api_key_for_provider(PROVIDER).await
                        .ok_or("Could not obtain a current Copilot token. Retry or use /login.")?;
                    let AuthCredential::OAuth { credentials } =
                        registry.auth_storage().get(PROVIDER).ok_or(LOGIN)?
                    else {
                        return Err(LOGIN);
                    };
                    if !credentials.expires.is_finite() || credentials.expires <= now_ms() {
                        return Err("Copilot login expired. Retry or use /login.");
                    }
                    if key != credentials.access {
                        return Err("The active key does not match the Copilot login. Check key overrides.");
                    }
                    if !public_github(credentials.extra.get("enterpriseUrl")) {
                        return Err("Copilot context discovery does not support enterprise URLs.");
                    }
                    if endpoint.trim_end_matches('/') != get_github_copilot_base_url(Some(&key), None) {
                        return Err("The model endpoint does not match the Copilot login. Reselect the model with /model.");
                    }
                    Ok(key)
                })
            })
            .await
            .map_err(|_| "Could not access the Copilot model registry.")??;
        (self.copilot_catalog)(token, model.id.clone()).await
    }

    pub(super) fn apply_copilot_context(
        &self,
        model: Model,
        selection: Option<&'static str>,
        epoch: u64,
        tiers: CopilotContextTiers,
    ) -> Result<String, String> {
        let changed = "Model or session changed during Copilot discovery. Retry the command.";
        if self.session_input_pump_epoch.load(Ordering::SeqCst) != epoch
            || self.agent.model() != model
        {
            return Err(changed.into());
        }
        let available = format!(
            "Copilot prompt limits: default {}, long_context {}. Output {}.",
            tiers.default,
            tiers
                .long_context
                .map(|n| n.to_string())
                .unwrap_or_else(|| "unavailable".into()),
            tiers.max_output_tokens
        );
        let Some(tier) = selection else {
            let active = self
                .copilot_context_tier
                .lock()
                .unwrap()
                .as_ref()
                .filter(|s| s.applied == model)
                .map_or("configured", |s| s.tier);
            return Ok(format!(
                "{available} Active: {active} ({} input, {} output).",
                get_model_input_limit(&model),
                model.max_tokens
            ));
        };
        let prompt = match tier {
            "default" => tiers.default,
            "long_context" => tiers
                .long_context
                .ok_or("Copilot does not advertise a usable long_context tier for this model.")?,
            _ => return Err("Invalid Copilot context tier.".into()),
        };
        let caps = self
            .model_registry
            .lock()
            .unwrap()
            .copilot_context_caps
            .get(&model.id)
            .copied()
            .unwrap_or_default();
        let next = effective_model(&model, prompt, tiers.max_output_tokens, caps)?;
        let input = get_model_input_limit(&next);
        if tier == "long_context" && input <= f64::from(tiers.default) {
            return Err("Configured limits prevent any gain from long_context.".into());
        }
        let output = next.max_tokens;
        let mut active = self.copilot_context_tier.lock().unwrap();
        let configured = active
            .as_ref()
            .filter(|s| s.applied == model)
            .map_or_else(|| model.clone(), |s| s.configured.clone());
        self.replace_context_model(model, next.clone(), epoch)?;
        *active = Some(Selection {
            tier,
            configured,
            applied: next,
        });
        Ok(format!("{available} Active: {tier} ({input} input, {output} output) in this chat. Long prompts may cost more."))
    }
}
