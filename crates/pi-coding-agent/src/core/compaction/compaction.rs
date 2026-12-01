//! Port of packages/coding-agent/src/core/compaction/compaction.ts
//!
//! Context compaction for long sessions.
//!
//! Pure functions for compaction logic. The session manager handles I/O,
//! and after compaction the session is reloaded.
//!
//! Type mapping notes:
//! - `Model<Api>` -> `pi_ai::types::Model`.
//! - `AbortSignal` -> `tokio_util::sync::CancellationToken`.
//! - `SummaryCallRunner` is a generic higher-order function in TypeScript; Rust
//!   keeps the same shape with a `&dyn Fn` wrapper that receives a per-call header
//!   map and returns a boxed future.
//! - `SessionEntry` lives in `core/session-manager.ts` (another slice), so the
//!   entry shapes this module reads are declared here as `CompactionSessionEntry`
//!   and recorded in blocked_on.

use std::collections::BTreeSet;
use std::sync::Arc;

use pi_agent_core::types::{AgentMessage, CustomAgentMessage, CustomMessageContent, ThinkingLevel};
use pi_agent_core::performance_metrics::{PerformanceMetricOperation, PerformanceMetricOutcome, PerformanceMetricMeasurement};
use pi_ai::compaction::{
    compaction_matches_model, is_compaction_checkpoint, CompactionOptions,
    ProviderCompactionCheckpoint,
};
use pi_ai::models::get_model_input_limit;
use pi_ai::stream::{complete_simple, supports_compaction, try_compact_simple};
use pi_ai::types::{
    Api, AssistantMessage, Context, Message, Model, StopReason, Usage,
    STOP_REASON_ABORTED, STOP_REASON_ERROR,
};
use pi_ai::utils::event_stream::AssistantMessageEventStream;
use serde_json::Value;

use crate::core::compaction::charcount::{count_chars, count_json_chars, last_chars, scan_chars_forward};
use crate::core::compaction::parallel::{
    approx_agent_message_bytes, approx_agent_messages_bytes, try_parallel_map,
    EXTRACT_BYTES_THRESHOLD, EXTRACT_MESSAGES_THRESHOLD, TOKEN_ESTIMATE_BYTES_THRESHOLD,
    TOKEN_ESTIMATE_MESSAGES_THRESHOLD,
};
use crate::core::compaction::checkpoint::has_provider_checkpoint;
use crate::core::compaction::metrics::CompactionMetrics;
use crate::core::compaction::request_tokens::IMAGE_BLOCK_CHARS;
use crate::core::compaction::task_state::{
    build_ledger, render_ledger, TaskStateLedger, LEDGER_INSTRUCTION,
};
use crate::core::compaction::typed_state::{
    allocate, annotate_unbacked_verified_claims, build_typed_state, merge, parse_typed_state,
    render_allocation, verify, TypedInformationKind, TypedStateLedger, TypedStateRecord,
    TypedStateSalvage, TypedStateVerification, UnsafeCompaction, VerificationFinding,
};
use crate::core::compaction::utils::{
    compute_file_lists, create_file_ops, extract_file_ops_from_message, format_file_operations,
    serialize_conversation, strip_file_operations, FileOperations, SUMMARIZATION_SYSTEM_PROMPT,
};
use crate::core::messages::{
    branch_summary_to_agent_message, compaction_summary_to_agent_message, convert_to_llm,
    create_branch_summary_message, create_compaction_summary_message, create_custom_message,
    custom_message_to_agent_message, HARNESS_DIGEST_CUSTOM_TYPE,
};
use crate::core::usage::{add_assistant_usage, empty_usage};

/// Details stored in CompactionEntry.details for file tracking
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompactionDetails {
    pub read_files: Vec<String>,
    pub modified_files: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider_checkpoint: Option<ProviderCompactionCheckpoint>,
    /// A7: set when the episode deadline forced the keep-recent-tail truncation
    /// fallback instead of a model-generated summary. Absent on every
    /// pre-A7 entry, so deserialization stays compatible.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deadline_fallback: Option<bool>,
    /// Protected task-state ledger carried by this compaction. Absent when the
    /// feature is off or the window held nothing the rules recognise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_state: Option<TaskStateLedger>,
    /// W15: typed (v2) protected-state ledger carried by this compaction.
    /// Absent when the mode is `off`/`prompt` or the window held nothing the
    /// classifier recognises. A distinct field, never overloading the v1
    /// `taskState` payload, so entries written by either mode stay readable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub typed_state: Option<TypedStateLedger>,
    /// W15: verifier outcome of the typed ledger against the accepted
    /// summary. Absent when the mode is `off`/`prompt` or no model summary
    /// was produced (deadline fallback).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub typed_verification: Option<TypedVerificationRecord>,
}

/// W15: persisted outcome of `typed_state::verify` for one compaction
/// episode. The counts are the finding totals of the final verification
/// run, i.e. after the deterministic repair when one ran.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct TypedVerificationRecord {
    pub passed: bool,
    /// True when a deterministic repair amended the summary: the
    /// missing-item append, or the D34 downgrade of an unbacked "verified"
    /// claim to an explicit unverified annotation.
    pub repaired: bool,
    pub missing: usize,
    pub mis_superseded: usize,
    pub unresolved_refs: usize,
    pub fabricated: usize,
    /// D26: present when the previous cycle's `details.typedState` failed
    /// strict deserialization and was salvaged (dropped record slots and
    /// repaired fields recorded). Absent on pre-D26 entries and clean
    /// parses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub malformed_prior_ledger: Option<TypedStateSalvage>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SummarySlice {
    pub summary: String,
    pub usage: Option<Usage>,
}

/// Entry shapes read by this module.
///
/// blocked_on: needs core::session_manager::{SessionEntry, CompactionEntry,
/// BranchSummaryEntry, CustomMessageEntry}.
#[derive(Debug, Clone, PartialEq)]
pub enum CompactionSessionEntry {
    Message {
        id: String,
        parent_id: Option<String>,
        message: AgentMessage,
    },
    CustomMessage {
        id: String,
        parent_id: Option<String>,
        custom_type: String,
        content: CustomMessageContent,
        details: Option<Value>,
        display: bool,
        timestamp: String,
    },
    BranchSummary {
        id: String,
        parent_id: Option<String>,
        from_id: String,
        summary: String,
        details: Option<Value>,
        from_hook: Option<bool>,
        timestamp: String,
    },
    Compaction {
        id: String,
        parent_id: Option<String>,
        summary: String,
        first_kept_entry_id: String,
        tokens_before: f64,
        details: Option<Value>,
        from_hook: Option<bool>,
        custom_instructions: Option<String>,
        harness_digest: Option<String>,
        timestamp: String,
    },
    Other {
        id: String,
        parent_id: Option<String>,
        entry_type: String,
    },
}

impl CompactionSessionEntry {
    pub fn id(&self) -> &str {
        match self {
            CompactionSessionEntry::Message { id, .. }
            | CompactionSessionEntry::CustomMessage { id, .. }
            | CompactionSessionEntry::BranchSummary { id, .. }
            | CompactionSessionEntry::Compaction { id, .. }
            | CompactionSessionEntry::Other { id, .. } => id,
        }
    }

    pub fn parent_id(&self) -> Option<&str> {
        match self {
            CompactionSessionEntry::Message { parent_id, .. }
            | CompactionSessionEntry::CustomMessage { parent_id, .. }
            | CompactionSessionEntry::BranchSummary { parent_id, .. }
            | CompactionSessionEntry::Compaction { parent_id, .. }
            | CompactionSessionEntry::Other { parent_id, .. } => parent_id.as_deref(),
        }
    }

    pub fn entry_type(&self) -> &str {
        match self {
            CompactionSessionEntry::Message { .. } => "message",
            CompactionSessionEntry::CustomMessage { .. } => "custom_message",
            CompactionSessionEntry::BranchSummary { .. } => "branch_summary",
            CompactionSessionEntry::Compaction { .. } => "compaction",
            CompactionSessionEntry::Other { entry_type, .. } => entry_type,
        }
    }
}

/// `buildSessionContext(entries).messages`, reduced to the token estimate the
/// preparation needs. Returning the estimate lets callers that already hold
/// the active context measure it without cloning the message list.
pub type SessionContextBuilder<'a> = &'a dyn Fn(&[CompactionSessionEntry]) -> f64;

// ---------------------------------------------------------------------------
// Retry policy surface used by the summary call sites
// ---------------------------------------------------------------------------

/// Mirrors `ProviderRetryPolicy` from core/provider-retry.ts.
///
/// blocked_on: needs core::provider_retry::{ProviderRetryPolicy,
/// complete_with_provider_retry, request_with_provider_retry}.
#[derive(Debug, Clone, PartialEq)]
pub struct ProviderRetryPolicy {
    pub enabled: bool,
    pub max_retries: u32,
    pub base_delay_ms: f64,
    /// Max server-requested retry delay before giving up; 0 disables the cap.
    pub max_retry_delay_ms: f64,
}

pub const DEFAULT_PROVIDER_RETRY_POLICY: ProviderRetryPolicy = ProviderRetryPolicy {
    enabled: true,
    max_retries: 3,
    base_delay_ms: DEFAULT_PROVIDER_RETRY_BASE_DELAY_MS,
    max_retry_delay_ms: 60000.0,
};

/// Node caps timers at 2^31-1 ms; longer delays overflow setTimeout and fire after ~1ms.
const MAX_TIMER_DELAY_MS: f64 = 2_147_483_647.0;
const DEFAULT_PROVIDER_RETRY_BASE_DELAY_MS: f64 = 2_000.0;
pub const PROVIDER_RETRY_JITTER_RATIO: f64 = 0.2;

/// Unary provider request failure (`Error & { status?, retryAfterMs? }`).
#[derive(Debug, Clone, Default, PartialEq, thiserror::Error)]
#[error("{message}")]
pub struct ProviderRequestError {
    pub message: String,
    pub status: Option<i64>,
    pub retry_after_ms: Option<f64>,
    /// `error instanceof TypeError`.
    pub is_type_error: bool,
}

/// `{kind: "wait"} | {kind: "exceeds-cap"}`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ProviderRetryDelay {
    Wait(f64),
    ExceedsCap(f64),
}

fn bounded_random() -> f64 {
    let value: f64 = rand::random();
    if !value.is_finite() {
        return 0.5;
    }
    value.clamp(0.0, 1.0)
}

/// Delay before retry `attempt` (1-based), honoring a server-requested not-before time.
fn provider_retry_delay(
    attempt: u32,
    retry_after_ms: Option<f64>,
    policy: &ProviderRetryPolicy,
) -> ProviderRetryDelay {
    if let Some(retry_after_ms) = retry_after_ms {
        if policy.max_retry_delay_ms > 0.0 && retry_after_ms > policy.max_retry_delay_ms {
            return ProviderRetryDelay::ExceedsCap(retry_after_ms);
        }
        if retry_after_ms > MAX_TIMER_DELAY_MS {
            return ProviderRetryDelay::ExceedsCap(retry_after_ms);
        }
    }
    let random = bounded_random();
    let jitter_ratio = PROVIDER_RETRY_JITTER_RATIO;
    let base_delay_ms = if policy.base_delay_ms.is_finite() {
        policy.base_delay_ms.max(0.0)
    } else {
        DEFAULT_PROVIDER_RETRY_BASE_DELAY_MS
    };
    let exponent = attempt.saturating_sub(1) as i32;
    let exponential = (base_delay_ms * 2f64.powi(exponent)).min(MAX_TIMER_DELAY_MS);
    let delay_ms = match retry_after_ms {
        Some(retry_after_ms) if retry_after_ms >= exponential => {
            // Retry-After is a floor, not a client delay to scale down. Add only a
            // bounded positive client offset so peers given the same floor still spread.
            retry_after_ms + (exponential * jitter_ratio * random).round()
        }
        Some(retry_after_ms) => {
            let factor = 1.0 - jitter_ratio + 2.0 * jitter_ratio * random;
            (exponential * factor).round().max(retry_after_ms)
        }
        None => {
            let factor = 1.0 - jitter_ratio + 2.0 * jitter_ratio * random;
            (exponential * factor).round()
        }
    };
    ProviderRetryDelay::Wait(delay_ms.min(MAX_TIMER_DELAY_MS))
}

fn is_agent_lifecycle_failure(message: &AssistantMessage) -> bool {
    message
        .diagnostics
        .as_ref()
        .map(|diagnostics| {
            diagnostics
                .iter()
                .any(|diagnostic| diagnostic.type_ == "agent_lifecycle_failure")
        })
        .unwrap_or(false)
}

fn is_faux_provider_queue_exhausted(message: &AssistantMessage) -> bool {
    message.provider == "faux"
        && message.error_message.as_deref() == Some("No more faux responses queued")
}

fn provider_stream_failure_details(
    message: &AssistantMessage,
) -> Option<serde_json::Map<String, Value>> {
    let failure = message
        .diagnostics
        .as_ref()?
        .iter()
        .find(|diagnostic| diagnostic.type_ == "provider_stream_failure")?;
    failure.details.clone()
}

fn provider_stream_failure_kind(message: &AssistantMessage) -> Option<String> {
    provider_stream_failure_details(message)?
        .get("kind")
        .and_then(Value::as_str)
        .map(str::to_string)
}

fn provider_stream_failure_retry_after_ms(message: &AssistantMessage) -> Option<f64> {
    let value = provider_stream_failure_details(message)?
        .get("retryAfterMs")
        .and_then(Value::as_f64)?;
    if value >= 0.0 {
        Some(value)
    } else {
        None
    }
}

/// Deterministic rejections never retry; auth gets one retry before it can be marked stale.
fn is_permanent_provider_failure_kind(kind: Option<&str>, retries_performed: u32) -> bool {
    crate::core::provider_retry::is_permanent_provider_failure_kind(kind, f64::from(retries_performed))
}

const EMPTY_SUMMARY_ERROR: &str = "Summarization returned an empty summary";

fn has_summary_output(message: &AssistantMessage) -> bool {
    message.content.iter().any(|block| match block {
        pi_ai::types::ContentBlock::Text(text) => !text.text.trim().is_empty(),
        pi_ai::types::ContentBlock::ToolCall(_) => true,
        pi_ai::types::ContentBlock::Thinking(_) => false,
    })
}

fn apply_summary_model_options(
    model: &Model,
    thinking_level: Option<&ThinkingLevel>,
    options: &mut pi_ai::types::SimpleStreamOptions,
) {
    options.reasoning = if model.api == "kiro-api" {
        // The adapter assigns a fresh conversationId for each standalone request.
        options.stream.session_id = None;
        Some("off".to_string())
    } else {
        thinking_level
            .filter(|level| model.reasoning && **level != ThinkingLevel::Off)
            .map(|level| level.as_str().to_string())
    };
}

/// `completeWithProviderRetry` for the summary call sites.
async fn complete_with_provider_retry(
    // `Send + Sync` so awaiting the attempt inside the caller's `Send` future keeps
    // that future `Send`.
    attempt_completion: &(dyn Fn() -> pi_ai::types::BoxFuture<Result<AssistantMessage, String>>
              + Send
              + Sync),
    policy: Option<&ProviderRetryPolicy>,
    signal: Option<&tokio_util::sync::CancellationToken>,
) -> Result<AssistantMessage, String> {
    let default_policy = DEFAULT_PROVIDER_RETRY_POLICY;
    let policy = policy.unwrap_or(&default_policy);
    let max_retries = if policy.enabled {
        policy.max_retries
    } else {
        0
    };
    let mut retries_performed = 0u32;
    loop {
        let message = attempt_completion().await?;
        if message.stop_reason != STOP_REASON_ERROR {
            return Ok(message);
        }
        if signal.map(|signal| signal.is_cancelled()).unwrap_or(false) {
            // A cancel that raced the failure is an abort, not a provider failure.
            let mut aborted = message;
            aborted.stop_reason = STOP_REASON_ABORTED.to_string();
            return Ok(aborted);
        }
        let kind = provider_stream_failure_kind(&message);
        // A completed, tool-free summary attempt can contain reasoning without a handoff.
        let empty_summary = !has_summary_output(&message)
            && (kind.as_deref() == Some(pi_ai::utils::stream_failure::KIND_EMPTY_RESPONSE)
                || (kind.is_none() && message.error_message.as_deref() == Some(EMPTY_SUMMARY_ERROR)));
        if retries_performed >= max_retries
            || is_agent_lifecycle_failure(&message)
            || is_faux_provider_queue_exhausted(&message)
            || (!empty_summary && crate::core::provider_retry::cannot_replay_provider_failure(&message))
        {
            return Ok(message);
        }
        if is_permanent_provider_failure_kind(kind.as_deref(), retries_performed) {
            return Ok(message);
        }
        let delay = provider_retry_delay(
            retries_performed + 1,
            provider_stream_failure_retry_after_ms(&message),
            policy,
        );
        let delay_ms = match delay {
            ProviderRetryDelay::ExceedsCap(_) => return Ok(message),
            ProviderRetryDelay::Wait(delay_ms) => delay_ms,
        };
        if crate::utils::sleep::sleep(delay_ms.max(0.0) as u64, signal)
            .await
            .is_err()
        {
            let mut aborted = message;
            aborted.stop_reason = STOP_REASON_ABORTED.to_string();
            return Ok(aborted);
        }
        if signal.map(|signal| signal.is_cancelled()).unwrap_or(false) {
            let mut aborted = message;
            aborted.stop_reason = STOP_REASON_ABORTED.to_string();
            return Ok(aborted);
        }
        retries_performed += 1;
    }
}

fn error_is_transient(error: &ProviderRequestError) -> bool {
    let status_transient = error
        .status
        .map(|status| status == 408 || status == 429 || status >= 500)
        .unwrap_or(false);
    // Built-in compaction marks transport failures as TypeError. Other request
    // failures (including local conversion and malformed checkpoints) do not
    // set this bit and therefore are not replayed as transient network faults.
    let network_like = error.is_type_error;
    status_transient || network_like
}

/// `requestWithProviderRetry` for the unary provider compaction request.
async fn request_with_provider_retry(
    // `Send + Sync` so awaiting the attempt inside the caller's `Send` future keeps
    // that future `Send` (same reasoning as `complete_with_provider_retry` above).
    attempt_request: &(dyn Fn() -> pi_ai::types::BoxFuture<
        Result<Option<pi_ai::compaction::ProviderCompactionResult>, ProviderRequestError>,
    > + Send
              + Sync),
    policy: Option<&ProviderRetryPolicy>,
    signal: Option<&tokio_util::sync::CancellationToken>,
) -> Result<Option<pi_ai::compaction::ProviderCompactionResult>, ProviderRequestError> {
    let default_policy = DEFAULT_PROVIDER_RETRY_POLICY;
    let policy = policy.unwrap_or(&default_policy);
    let max_retries = if policy.enabled {
        policy.max_retries
    } else {
        0
    };
    let mut attempt = 0u32;
    loop {
        if signal.map(|signal| signal.is_cancelled()).unwrap_or(false) {
            return Err(provider_request_error("Aborted".to_string()));
        }
        match attempt_request().await {
            Ok(result) => return Ok(result),
            Err(error) => {
                if signal.map(|signal| signal.is_cancelled()).unwrap_or(false) {
                    return Err(provider_request_error(abort_error()));
                }
                if !error_is_transient(&error) || attempt >= max_retries {
                    return Err(error);
                }
                let delay = provider_retry_delay(attempt + 1, error.retry_after_ms, policy);
                let delay_ms = match delay {
                    ProviderRetryDelay::ExceedsCap(_) => return Err(error),
                    ProviderRetryDelay::Wait(delay_ms) => delay_ms,
                };
                if crate::utils::sleep::sleep(delay_ms.max(0.0) as u64, signal)
                    .await
                    .is_err()
                {
                    return Err(provider_request_error(abort_error()));
                }
                attempt += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Prompts and settings
// ---------------------------------------------------------------------------

const SUMMARIZATION_PROMPT: &str = "The messages above are a conversation to summarize. Create a structured context checkpoint summary that another LLM will use to continue the work.\n\nUse this EXACT format:\n\n## Goal\n[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]\n\n## Constraints & Preferences\n- [Any constraints, preferences, or requirements mentioned by user]\n- [Or \"(none)\" if none were mentioned]\n\n## Progress\n### Done\n- [x] [Completed tasks/changes]\n\n### In Progress\n- [ ] [Current work]\n\n### Blocked\n- [Issues preventing progress, if any]\n\n## Key Decisions\n- **[Decision]**: [Brief rationale]\n\n## Next Steps\n1. [Ordered list of what should happen next]\n\n## Critical Context\n- [Any data, examples, or references needed to continue]\n- [Or \"(none)\" if not applicable]\n\nKeep each section concise. Preserve exact file paths, function names, and error messages.";

const UPDATE_SUMMARIZATION_PROMPT: &str = "The messages above are NEW conversation messages to incorporate into the existing summary provided in <previous-summary> tags.\n\nUpdate the existing structured summary with new information. RULES:\n- PRESERVE all existing information from the previous summary\n- ADD new progress, decisions, and context from the new messages\n- UPDATE the Progress section: move items from \"In Progress\" to \"Done\" when completed\n- UPDATE \"Next Steps\" based on what was accomplished\n- PRESERVE exact file paths, function names, and error messages\n- If something is no longer relevant, you may remove it\n\nUse this EXACT format:\n\n## Goal\n[Preserve existing goals, add new ones if the task expanded]\n\n## Constraints & Preferences\n- [Preserve existing, add new ones discovered]\n\n## Progress\n### Done\n- [x] [Include previously done items AND newly completed items]\n\n### In Progress\n- [ ] [Current work - update based on progress]\n\n### Blocked\n- [Current blockers - remove if resolved]\n\n## Key Decisions\n- **[Decision]**: [Brief rationale] (preserve all previous, add new)\n\n## Next Steps\n1. [Update based on current state]\n\n## Critical Context\n- [Preserve important context, add new if needed]\n\nKeep each section concise. Preserve exact file paths, function names, and error messages.";

const CONSOLIDATING_UPDATE_SUMMARIZATION_PROMPT: &str = "The messages above are ONLY the NEW conversation material that moved out of the retained tail. Incorporate it into the existing summary in <previous-summary> tags in this same response. Do not make another merge pass.\n\nUpdate the structured summary using these rules:\n- Preserve every enduring user constraint, preference, correction, refinement, safety rule, and requested acceptance gate. Obsolete progress is not evidence that an enduring constraint expired.\n- Preserve decisions together with their reasons and provenance. Do not merge distinct decisions merely because their wording is similar.\n- Preserve unresolved work and blockers. Mark a blocker resolved or replace an old status only when the new messages demonstrate the superseding fact; record the resolution or replacement so its history remains understandable.\n- Preserve exact file and artifact anchors, including paths, IDs, hashes, sizes, commands, function names, critical errors, and evidence locations needed to inspect durable source material.\n- Preserve kernel-state and continual-harness facts, including useful Python names and persistence/reload warnings.\n- Preserve tool-call/result relationships needed to understand actions. Never treat an opaque provider checkpoint as ordinary text-summary material.\n- Consolidate demonstrably repeated statements into one complete statement. Do not accumulate another bullet for the same unchanged fact. When uncertain whether facts are duplicates or superseded, retain both and state the uncertainty.\n- Add every genuinely new fact. The summary may grow when new information exists. Do not apply a character/token cap, tail truncation, or arbitrary deletion to make it short.\n- Keep exact user wording when the prior summary or new messages identify it as verbatim or critical.\n\nUse this EXACT format:\n\n## Goal\n[Preserve existing goals and add genuinely new goals]\n\n## Constraints & Preferences\n- [Consolidated enduring constraints and preferences]\n- [Or \"(none)\" only if neither source contains any]\n\n## Progress\n### Done\n- [x] [Previously and newly completed work, without duplicate bullets]\n\n### In Progress\n- [ ] [Current work]\n\n### Blocked\n- [Current unresolved blockers, plus resolution provenance for removed blockers when important]\n\n## Key Decisions\n- **[Decision]**: [Reason and provenance]\n\n## Next Steps\n1. [Current ordered steps]\n\n## Critical Context\n- [Exact anchors, errors, kernel/harness facts, and other facts needed to continue]\n- [Or \"(none)\" only if neither source contains any]\n\nBe concise only by removing demonstrable repetition and replacing demonstrably superseded status. Never omit a unique required fact.";

const TURN_PREFIX_SUMMARIZATION_PROMPT: &str = "This is the PREFIX of a turn that was too large to keep. The SUFFIX (recent work) is retained.\n\nSummarize the prefix to provide context for the retained suffix:\n\n## Original Request\n[What did the user ask for in this turn?]\n\n## Early Progress\n- [Key decisions and work done in the prefix]\n\n## Context for Suffix\n- [Information needed to understand the retained recent work]\n\nBe concise. Focus on what's needed to understand the kept suffix.";

/// B2 (`compaction.prompt = "v2"`): first-compaction prompt variant. Identical
/// structured format; the closing instruction adds exact-anchor preservation,
/// consolidation of repetition, and the stated output budget.
const SUMMARIZATION_PROMPT_V2: &str = "The messages above are a conversation to summarize. Create a structured context checkpoint summary that another LLM will use to continue the work.\n\nUse this EXACT format:\n\n## Goal\n[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]\n\n## Constraints & Preferences\n- [Any constraints, preferences, or requirements mentioned by user]\n- [Or \"(none)\" if none were mentioned]\n\n## Progress\n### Done\n- [x] [Completed tasks/changes]\n\n### In Progress\n- [ ] [Current work]\n\n### Blocked\n- [Issues preventing progress, if any]\n\n## Key Decisions\n- **[Decision]**: [Brief rationale]\n\n## Next Steps\n1. [Ordered list of what should happen next]\n\n## Critical Context\n- [Any data, examples, or references needed to continue]\n- [Or \"(none)\" if not applicable]\n\nKeep each section concise. Preserve exact anchors - file paths, IDs, function names, error messages, and decisions - exactly as written. Consolidate repeated facts into one complete statement. Stay within the stated summary budget.";

/// B2: iterative-update prompt variant (policy `off`). Same rules as the legacy
/// update prompt, plus anchor/consolidation/budget instructions.
const UPDATE_SUMMARIZATION_PROMPT_V2: &str = "The messages above are NEW conversation messages to incorporate into the existing summary provided in <previous-summary> tags.\n\nUpdate the existing structured summary with new information. RULES:\n- PRESERVE all existing information from the previous summary\n- ADD new progress, decisions, and context from the new messages\n- UPDATE the Progress section: move items from \"In Progress\" to \"Done\" when completed\n- UPDATE \"Next Steps\" based on what was accomplished\n- PRESERVE exact anchors: file paths, IDs, function names, error messages, and decisions, exactly as written\n- If something is no longer relevant, you may remove it\n- Consolidate repeated facts into one complete statement\n\nUse this EXACT format:\n\n## Goal\n[Preserve existing goals, add new ones if the task expanded]\n\n## Constraints & Preferences\n- [Preserve existing, add new ones discovered]\n\n## Progress\n### Done\n- [x] [Include previously done items AND newly completed items]\n\n### In Progress\n- [ ] [Current work - update based on progress]\n\n### Blocked\n- [Current blockers - remove if resolved]\n\n## Key Decisions\n- **[Decision]**: [Brief rationale] (preserve all previous, add new)\n\n## Next Steps\n1. [Update based on current state]\n\n## Critical Context\n- [Preserve important context, add new if needed]\n\nKeep each section concise. Consolidate repeated facts into one complete statement. Stay within the stated summary budget.";

/// B2: consolidating-update prompt variant. Drops the two pathological legacy
/// instructions ("Do not apply a character/token cap, tail truncation, or
/// arbitrary deletion to make it short" and "Never omit a unique required
/// fact") and instead instructs: preserve exact anchors (paths/IDs/errors/
/// decisions), consolidate repetition, and stay within the stated budget.
/// Evidence (15-day /monitor review): unbounded "never omit" + "no cap"
/// instructions correlate with output-token-driven episode duration
/// (r=0.85), p90 pause 369s, max 1,194s.
const CONSOLIDATING_UPDATE_SUMMARIZATION_PROMPT_V2: &str = "The messages above are ONLY the NEW conversation material that moved out of the retained tail. Incorporate it into the existing summary in <previous-summary> tags in this same response. Do not make another merge pass.\n\nUpdate the structured summary using these rules:\n- Preserve every enduring user constraint, preference, correction, refinement, safety rule, and requested acceptance gate. Obsolete progress is not evidence that an enduring constraint expired.\n- Preserve decisions together with their reasons and provenance. Do not merge distinct decisions merely because their wording is similar.\n- Preserve unresolved work and blockers. Mark a blocker resolved or replace an old status only when the new messages demonstrate the superseding fact; record the resolution or replacement so its history remains understandable.\n- Preserve exact anchors - file paths, IDs, hashes, sizes, commands, function names, critical errors, decisions, and evidence locations needed to inspect durable source material - exactly as written.\n- Preserve kernel-state and continual-harness facts, including useful Python names and persistence/reload warnings.\n- Preserve tool-call/result relationships needed to understand actions. Never treat an opaque provider checkpoint as ordinary text-summary material.\n- Consolidate repetition: state a repeated fact once, completely, instead of accumulating another bullet for the same unchanged fact. When uncertain whether facts are duplicates or superseded, retain both and state the uncertainty.\n- Add every genuinely new fact. The summary may grow when new information exists.\n- Keep exact user wording when the prior summary or new messages identify it as verbatim or critical.\n\nUse this EXACT format:\n\n## Goal\n[Preserve existing goals and add genuinely new goals]\n\n## Constraints & Preferences\n- [Consolidated enduring constraints and preferences]\n- [Or \"(none)\" only if neither source contains any]\n\n## Progress\n### Done\n- [x] [Previously and newly completed work, without duplicate bullets]\n\n### In Progress\n- [ ] [Current work]\n\n### Blocked\n- [Current unresolved blockers, plus resolution provenance for removed blockers when important]\n\n## Key Decisions\n- **[Decision]**: [Reason and provenance]\n\n## Next Steps\n1. [Current ordered steps]\n\n## Critical Context\n- [Exact anchors, errors, kernel/harness facts, and other facts needed to continue]\n- [Or \"(none)\" only if neither source contains any]\n\nBe concise by consolidating repetition and replacing demonstrably superseded status. Stay within the stated summary budget: when the summary would exceed it, compress by consolidating repetition and dropping superseded status, never by removing a unique anchor.";

const KERNEL_PERSIST_SUMMARY_NOTE: &str = "Note: the Python kernel keeps running after this summary — every Python variable, import, and helper you defined stays available. The cells that defined them won't appear above, so record in the summary any names worth remembering so you reuse them instead of redefining them.";

/** Details stored in CompactionEntry.details for file tracking */
pub fn build_summarization_prompt(
    custom_instructions: Option<&str>,
    previous_summary: Option<&str>,
    summary_update_policy: &SummaryUpdatePolicy,
    prompt_version: &CompactionPromptVersion,
    summary_budget_tokens: Option<f64>,
) -> String {
    let v2 = prompt_version == COMPACTION_PROMPT_V2;
    let mut base_prompt = match previous_summary {
        Some(_) => {
            if summary_update_policy == CONSOLIDATE_REPEATED_SUMMARY_POLICY {
                if v2 {
                    CONSOLIDATING_UPDATE_SUMMARIZATION_PROMPT_V2
                } else {
                    CONSOLIDATING_UPDATE_SUMMARIZATION_PROMPT
                }
            } else if v2 {
                UPDATE_SUMMARIZATION_PROMPT_V2
            } else {
                UPDATE_SUMMARIZATION_PROMPT
            }
        }
        None => {
            if v2 {
                SUMMARIZATION_PROMPT_V2
            } else {
                SUMMARIZATION_PROMPT
            }
        }
    }
    .to_string();
    if v2 {
        // B2: state the output budget the request actually enforces, so the
        // "stay within the stated summary budget" instruction is concrete.
        if let Some(budget) = summary_budget_tokens {
            if budget.is_finite() && budget > 0.0 {
                base_prompt += &format!(
                    "\n\nSummary output budget: stay within {budget:.0} tokens."
                );
            }
        }
    }
    if let Some(custom_instructions) = custom_instructions {
        base_prompt += &format!("\n\n<user-instructions>\nThe user provided these instructions for this summary. Follow them with high priority while keeping the section format above: emphasize what they ask to focus on, and preserve verbatim anything they ask to remember.\n{custom_instructions}\n</user-instructions>");
    }
    format!("{base_prompt}\n\n{KERNEL_PERSIST_SUMMARY_NOTE}")
}

/// Extract file operations from messages and previous compaction entries.
/// Preserve file operations recorded by prior compactions and current tool calls.
fn extract_file_operations(
    messages: &[AgentMessage],
    entries: &[CompactionSessionEntry],
    prev_compaction_index: i64,
) -> FileOperations {
    let mut file_ops = create_file_ops();
    if prev_compaction_index >= 0 {
        if let Some(CompactionSessionEntry::Compaction {
            details, from_hook, ..
        }) = entries.get(prev_compaction_index as usize)
        {
            if from_hook != &Some(true) {
                if let Some(details) = details {
                    // fromHook field kept for session file compatibility
                    if let Some(read_files) = details.get("readFiles").and_then(Value::as_array) {
                        for entry in read_files {
                            if let Some(path) = entry.as_str() {
                                file_ops.read.insert(path.to_string());
                            }
                        }
                    }
                    if let Some(modified_files) =
                        details.get("modifiedFiles").and_then(Value::as_array)
                    {
                        for entry in modified_files {
                            if let Some(path) = entry.as_str() {
                                file_ops.edited.insert(path.to_string());
                            }
                        }
                    }
                }
            }
        }
    }
    for message in messages {
        extract_file_ops_from_message(message, &mut file_ops);
    }
    file_ops
}

/// Extract AgentMessage from an entry if it produces one.
/// Returns None for entries that don't contribute to LLM context.
fn get_message_from_entry(entry: &CompactionSessionEntry) -> Option<AgentMessage> {
    match entry {
        CompactionSessionEntry::Message { message, .. } => Some(message.clone()),
        CompactionSessionEntry::CustomMessage {
            custom_type,
            content,
            display,
            details,
            timestamp,
            ..
        } => Some(custom_message_to_agent_message(create_custom_message(
            custom_type.clone(),
            content.clone(),
            *display,
            details.clone(),
            timestamp,
        ))),
        CompactionSessionEntry::BranchSummary {
            summary,
            from_id,
            timestamp,
            ..
        } => Some(branch_summary_to_agent_message(
            create_branch_summary_message(summary.clone(), from_id.clone(), timestamp),
        )),
        CompactionSessionEntry::Compaction {
            summary,
            tokens_before,
            custom_instructions,
            timestamp,
            ..
        } => Some(compaction_summary_to_agent_message(
            create_compaction_summary_message(
                summary.clone(),
                *tokens_before,
                timestamp,
                custom_instructions.clone(),
                None,
                None,
                None,
            ),
        )),
        CompactionSessionEntry::Other { .. } => None,
    }
}

fn get_message_from_entry_for_compaction(entry: &CompactionSessionEntry) -> Option<AgentMessage> {
    if matches!(entry, CompactionSessionEntry::Compaction { .. }) {
        return None;
    }
    // Harness digests are regenerated on the new compaction head; never summarizer input.
    if let CompactionSessionEntry::CustomMessage { custom_type, .. } = entry {
        if custom_type == HARNESS_DIGEST_CUSTOM_TYPE {
            return None;
        }
    }
    get_message_from_entry(entry)
}

/// Result from compact() - SessionManager adds uuid/parentUuid when saving
#[derive(Debug, Clone, PartialEq)]
pub struct CompactionResult {
    pub summary: String,
    pub first_kept_entry_id: String,
    pub tokens_before: f64,
    /// Extension-specific data (e.g., ArtifactIndex, version markers for structured compaction)
    pub details: Option<CompactionDetails>,
    /// What the summarization call(s) billed; persisted on the compaction entry.
    pub usage: Option<Usage>,
}

pub const COMPACT_SKILL_NAME: &str = "compact";

/// Automatic compaction policy; this does not change the model's advertised window.
pub const MAX_COMPACTION_CONTEXT_TOKENS: f64 = 250_000.0;
const AZURE_GPT_MAX_COMPACTION_CONTEXT_TOKENS: f64 = 400_000.0;

pub const SUMMARY_UPDATE_POLICY_ENV: &str = "PRIME_AGENT_SUMMARY_UPDATE_POLICY";
pub const CONSOLIDATE_REPEATED_SUMMARY_POLICY: &str = "consolidate-repeated-v1";
pub const SUMMARY_UPDATE_POLICY_OFF: &str = "off";

pub type SummaryUpdatePolicy = String;

pub fn resolve_summary_update_policy(
    configured: Option<&str>,
    environment: Option<&str>,
) -> SummaryUpdatePolicy {
    if configured == Some(CONSOLIDATE_REPEATED_SUMMARY_POLICY)
        || configured == Some(SUMMARY_UPDATE_POLICY_OFF)
    {
        return configured.unwrap_or(SUMMARY_UPDATE_POLICY_OFF).to_string();
    }
    let environment = environment
        .map(str::to_string)
        .or_else(|| std::env::var(SUMMARY_UPDATE_POLICY_ENV).ok());
    if environment.as_deref() == Some(CONSOLIDATE_REPEATED_SUMMARY_POLICY) {
        CONSOLIDATE_REPEATED_SUMMARY_POLICY.to_string()
    } else {
        SUMMARY_UPDATE_POLICY_OFF.to_string()
    }
}

// ---------------------------------------------------------------------------
// B2: compaction prompt variant (`compaction.prompt = "legacy" | "v2"`)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Context-rot campaign: protected task-state ledger (`compaction.taskState`)
// ---------------------------------------------------------------------------

pub const TASK_STATE_MODE_OFF: &str = "off";
pub const TASK_STATE_MODE_PROMPT: &str = "prompt";
/// W15: `taskState = "typed"` selects the v2 typed protected-state
/// implementation (`typed_state.rs`); `"prompt"` keeps the v1 keyword ledger.
pub const TASK_STATE_MODE_TYPED: &str = "typed";
pub const TASK_STATE_ENV: &str = "PRIME_AGENT_COMPACTION_TASK_STATE";
pub type TaskStateMode = String;

/// Resolves the ledger mode with the same precedence as the other compaction
/// switches: an explicit setting wins, then the environment, then `off`. An
/// unrecognized configured value fails safe to `off` without consulting the
/// environment.
pub fn resolve_task_state_mode(configured: Option<&str>, environment: Option<&str>) -> TaskStateMode {
    match configured {
        Some(TASK_STATE_MODE_PROMPT) => return TASK_STATE_MODE_PROMPT.to_string(),
        Some(TASK_STATE_MODE_TYPED) => return TASK_STATE_MODE_TYPED.to_string(),
        Some(_) => return TASK_STATE_MODE_OFF.to_string(),
        None => {}
    }
    let environment = environment
        .map(str::to_string)
        .or_else(|| std::env::var(TASK_STATE_ENV).ok());
    match environment.as_deref() {
        Some(TASK_STATE_MODE_PROMPT) => TASK_STATE_MODE_PROMPT.to_string(),
        Some(TASK_STATE_MODE_TYPED) => TASK_STATE_MODE_TYPED.to_string(),
        _ => TASK_STATE_MODE_OFF.to_string(),
    }
}

// ---------------------------------------------------------------------------
// W15: typed (v2) protected-state integration helpers
// ---------------------------------------------------------------------------

/// Instruction appended after the typed protected block when it is supplied
/// to the summarizer. Mirrors the v1 `LEDGER_INSTRUCTION` placement and role:
/// recovered state, not a new instruction.
pub const TYPED_STATE_INSTRUCTION: &str = "Copy every ACTIVE CONSTRAINT, SAFETY BOUNDARY, ACCEPTANCE \
CRITERION, CURRENT TASK and PENDING ACTION item into the matching summary section without \
paraphrasing identifiers, paths, numbers or error codes, keeping each [id] and [@entry] reference. \
Keep SUPERSEDED items out of the current state; mention a superseded item only as history together \
with the record that retired it.";

/// W15: the typed hot-state block budget, derived from the summarizer's own
/// output budget (`summary_output_budget`) so the protected block always fits
/// alongside the summary the same request produces: one quarter of the
/// summary output budget, capped at 2048 tokens.
///
/// Rationale: the hot block shares the compaction request with the summary,
/// so it must not crowd out the model's own output; a quarter share bounds it
/// to a minor fraction of the same budget, and the 2048-token cap keeps the
/// prompt growth within the range the v1 ledger measured (+913..1751 prompt
/// tokens per cycle). Mandatory material that still does not fit is never
/// silently dropped: the allocator reports it and the episode fails before
/// any model call (see `typed_allocation_failure`).
pub fn typed_hot_state_budget_tokens(summary_budget_tokens: f64) -> usize {
    let quarter = if summary_budget_tokens.is_finite() && summary_budget_tokens > 0.0 {
        (summary_budget_tokens / 4.0).floor().min(2048.0)
    } else {
        0.0
    };
    quarter.max(0.0) as usize
}

/// W15: failure text for an unsafe allocation. Mirrors the
/// `validate_summary` failure channel and phrasing ("existing conversation
/// preserved") so the episode aborts exactly like an unusable summary
/// instead of compacting with silently dropped mandatory material.
fn typed_allocation_failure(unsafe_: &UnsafeCompaction, budget_tokens: usize) -> String {
    let dropped = unsafe_
        .mandatory_dropped
        .iter()
        .map(|entry| format!("{} ({})", entry.id, entry.kind.label()))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "Typed protected state did not fit the hot-state budget ({budget_tokens} tokens; \
mandatory material dropped: {dropped}); existing conversation preserved. Raise the summary \
budget or reduce the protected window before retrying compaction."
    )
}

/// W15: failure text for a summary the typed verifier rejects even after the
/// bounded repair. Uses the `validate_summary` failure wrapper so it surfaces
/// through the same channel and retry classification as a structurally
/// unusable handoff.
fn typed_verification_failure(verification: &TypedStateVerification) -> String {
    format!(
        "Summarization returned an unusable handoff (typed protected state not represented: \
{} missing, {} mis-superseded, {} unresolved references, {} unbacked verified claims); existing \
conversation preserved. Retry compaction or select another summarization model.",
        verification.missing.len(),
        verification.mis_superseded.len(),
        verification.unresolved_refs.len(),
        verification.fabricated.len()
    )
}

/// Summary section a required typed record is repaired into, mirroring the
/// summarizer prompt's own section semantics.
fn typed_summary_section(kind: TypedInformationKind) -> &'static str {
    match kind {
        TypedInformationKind::CurrentTask => "Goal",
        TypedInformationKind::UserConstraint
        | TypedInformationKind::SafetyOrPermissionBoundary
        | TypedInformationKind::AcceptanceCriterion
        | TypedInformationKind::UserCorrection => "Constraints & Preferences",
        TypedInformationKind::PendingAction => "Next Steps",
        TypedInformationKind::VerifiedDecision => "Key Decisions",
        _ => "Critical Context",
    }
}

/// The protected line for a required record, in the same shape
/// `typed_state::render_allocation` emits (record id, entry reference, text)
/// so the repaired summary satisfies the verifier by record id.
fn typed_protected_line(record: &TypedStateRecord) -> String {
    let entry_ref = format!("[@{}]", record.source_entry_id);
    match &record.link {
        Some(target) => format!(
            "- [{}] {} {} (supersedes [{}])",
            record.id, entry_ref, record.text, target
        ),
        None => format!("- [{}] {} {}", record.id, entry_ref, record.text),
    }
}

/// Byte offset where `section`'s body ends: the start of the next heading
/// line outside code fences, or the end of the summary. Fence and heading
/// matching mirror `summary_sections_complete`.
fn summary_section_insert_offset(summary: &str, section: &str) -> Option<usize> {
    let mut fence: Option<&str> = None;
    let mut in_section = false;
    let mut offset = 0usize;
    for line in summary.split_inclusive('\n') {
        let line_start = offset;
        offset += line.len();
        let trimmed = line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            let marker = &trimmed[..3];
            if fence == Some(marker) {
                fence = None;
            } else if fence.is_none() {
                fence = Some(marker);
            }
            continue;
        }
        if fence.is_none() {
            let heading = trimmed.trim_start_matches('#');
            if heading.len() != trimmed.len() && heading.starts_with(char::is_whitespace) {
                let heading = heading
                    .trim()
                    .trim_end_matches('#')
                    .trim()
                    .trim_matches('*')
                    .trim()
                    .trim_end_matches(':');
                if heading.eq_ignore_ascii_case(section) {
                    in_section = true;
                } else if in_section {
                    return Some(line_start);
                }
                continue;
            }
        }
    }
    in_section.then_some(summary.len())
}

/// W15: the bounded deterministic repair for a summary that only lacks
/// required protected items. The missing records are appended verbatim (id,
/// entry reference, text) to their matching summary sections; no model call
/// is made. Insertions are applied from the last section back so earlier
/// byte offsets stay valid.
fn append_missing_protected_items(
    summary: &str,
    state: &TypedStateLedger,
    missing: &[VerificationFinding],
) -> String {
    // (section, lines) in first-appearance order of the findings.
    let mut sections: Vec<(&'static str, Vec<String>)> = Vec::new();
    for finding in missing {
        let Some(record) = state
            .records
            .iter()
            .find(|record| record.id == finding.subject)
        else {
            continue;
        };
        let section = typed_summary_section(record.kind);
        let line = typed_protected_line(record);
        match sections.iter_mut().find(|(name, _)| *name == section) {
            Some((_, lines)) => lines.push(line),
            None => sections.push((section, vec![line])),
        }
    }
    let mut insertions: Vec<(usize, String)> = Vec::new();
    for (section, lines) in sections {
        let Some(offset) = summary_section_insert_offset(summary, section) else {
            continue;
        };
        let mut text = String::from("\n");
        text.push_str(&lines.join("\n"));
        text.push('\n');
        insertions.push((offset, text));
    }
    // Apply from the back so earlier offsets stay valid.
    insertions.sort_by_key(|a| std::cmp::Reverse(a.0));
    let mut out = summary.to_string();
    for (offset, text) in insertions {
        out.insert_str(offset, &text);
    }
    out
}

pub const COMPACTION_PROMPT_LEGACY: &str = "legacy";
pub const COMPACTION_PROMPT_V2: &str = "v2";
pub const COMPACTION_PROMPT_ENV: &str = "PRIME_AGENT_COMPACTION_PROMPT";
pub type CompactionPromptVersion = String;

/// Resolves the prompt variant the same way `resolve_summary_update_policy`
/// resolves the update policy: explicit setting wins, then the environment,
/// then the legacy default.
pub fn resolve_compaction_prompt_version(
    configured: Option<&str>,
    environment: Option<&str>,
) -> CompactionPromptVersion {
    match configured {
        // An explicitly configured value is authoritative; an unrecognized
        // value fails safe to legacy without consulting the environment.
        Some(COMPACTION_PROMPT_V2) => return COMPACTION_PROMPT_V2.to_string(),
        Some(_) => return COMPACTION_PROMPT_LEGACY.to_string(),
        None => {}
    }
    let environment = environment
        .map(str::to_string)
        .or_else(|| std::env::var(COMPACTION_PROMPT_ENV).ok());
    if environment.as_deref() == Some(COMPACTION_PROMPT_V2) {
        COMPACTION_PROMPT_V2.to_string()
    } else {
        COMPACTION_PROMPT_LEGACY.to_string()
    }
}

// ---------------------------------------------------------------------------
// B3: summary output budget mode (`compaction.summaryBudgetMode`)
// ---------------------------------------------------------------------------

pub const SUMMARY_BUDGET_MODE_LEGACY: &str = "legacy";
pub const SUMMARY_BUDGET_MODE_SCALED: &str = "scaled";
pub const SUMMARY_BUDGET_MODE_ENV: &str = "PRIME_AGENT_COMPACTION_SUMMARY_BUDGET_MODE";
pub type SummaryBudgetMode = String;

pub fn resolve_summary_budget_mode(
    configured: Option<&str>,
    environment: Option<&str>,
) -> SummaryBudgetMode {
    match configured {
        // An explicitly configured value is authoritative; an unrecognized
        // value fails safe to legacy without consulting the environment.
        Some(SUMMARY_BUDGET_MODE_SCALED) => return SUMMARY_BUDGET_MODE_SCALED.to_string(),
        Some(_) => return SUMMARY_BUDGET_MODE_LEGACY.to_string(),
        None => {}
    }
    let environment = environment
        .map(str::to_string)
        .or_else(|| std::env::var(SUMMARY_BUDGET_MODE_ENV).ok());
    if environment.as_deref() == Some(SUMMARY_BUDGET_MODE_SCALED) {
        SUMMARY_BUDGET_MODE_SCALED.to_string()
    } else {
        SUMMARY_BUDGET_MODE_LEGACY.to_string()
    }
}

/// B3: the output-token budget handed to the summarizer.
///
/// Legacy (default): flat `(0.8 * reserve_tokens).floor()` (13,107 tokens at
/// the default 16,384 reserve). Scaled: `min(8000, max(2000,
/// compacted_input_tokens / 40))`, where `compacted_input_tokens` is the live
/// context size being compacted (`preparation.tokens_before`).
pub fn summary_output_budget(
    reserve_tokens: f64,
    mode: &SummaryBudgetMode,
    compacted_input_tokens: f64,
) -> f64 {
    if mode == SUMMARY_BUDGET_MODE_SCALED {
        let scaled = if compacted_input_tokens.is_finite() && compacted_input_tokens > 0.0 {
            compacted_input_tokens / 40.0
        } else {
            0.0
        };
        scaled.clamp(2000.0, 8000.0).floor()
    } else {
        (0.8 * reserve_tokens).floor()
    }
}

// ---------------------------------------------------------------------------
// A7: compaction retry backoff + cooldown + episode deadline
// ---------------------------------------------------------------------------

/// Error text produced when the model-driven summary phase exceeds the
/// configured episode deadline. Distinct from provider errors so the fallback
/// can be recognized without parsing provider text.
pub const COMPACTION_DEADLINE_ERROR_MESSAGE: &str = "Compaction summary deadline exceeded";
pub const COMPACTION_DEADLINE_MS_ENV: &str = "PRIME_AGENT_COMPACTION_DEADLINE_MS";
/// Default episode deadline for the model-driven summary phase: 5 minutes.
/// Evidence: p50 compaction pause 159s, p90 369s, max 1,194s; inputs during
/// compaction wait 165s median (max 40min) vs 11s outside.
pub const DEFAULT_COMPACTION_DEADLINE_MS: f64 = 300_000.0;

/// Resolves the episode deadline in milliseconds. `0` (or negative) disables
/// the deadline. Explicit setting wins, then the environment, then the
/// 5-minute default.
pub fn resolve_compaction_deadline_ms(configured: Option<f64>, environment: Option<&str>) -> f64 {
    if let Some(configured) = configured {
        if configured.is_finite() && configured >= 0.0 {
            return configured;
        }
    }
    if let Some(environment) = environment
        .map(str::to_string)
        .or_else(|| std::env::var(COMPACTION_DEADLINE_MS_ENV).ok())
    {
        if let Ok(value) = environment.trim().parse::<f64>() {
            if value.is_finite() && value >= 0.0 {
                return value;
            }
        }
    }
    DEFAULT_COMPACTION_DEADLINE_MS
}

/// A7: configurable pacing for automatic compaction re-attacks after summary
/// failures. Defaults implement the specified ladder: exponential backoff
/// between retries (30s -> 2min -> 5min cap), and once
/// `max_consecutive_failures` consecutive summary failures have landed, a
/// 10-minute cooldown gates the next re-attempt. Filtered/refused failures
/// keep a slower ladder (60s -> 30min cap), mirroring the pre-A7 behavior for
/// providers that refuse repeated identical requests.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactionRetryConfig {
    /// Delay after the first consecutive failure. Default 30s.
    pub initial_delay_ms: u64,
    /// Ladder cap between retries. Default 5min (300,000ms).
    pub max_delay_ms: u64,
    /// Consecutive failures after which the cooldown applies. Default 3.
    pub max_consecutive_failures: u32,
    /// Cooldown before re-attempting compaction after the failure cap.
    /// Default 10min (600,000ms).
    pub cooldown_ms: u64,
    /// Filtered/refused ladder start. Default 60s.
    pub filtered_initial_delay_ms: u64,
    /// Filtered/refused ladder cap. Default 30min (1,800,000ms).
    pub filtered_max_delay_ms: u64,
}

impl Default for CompactionRetryConfig {
    fn default() -> Self {
        CompactionRetryConfig {
            initial_delay_ms: 30_000,
            max_delay_ms: 300_000,
            max_consecutive_failures: 3,
            cooldown_ms: 600_000,
            filtered_initial_delay_ms: 60_000,
            filtered_max_delay_ms: 1_800_000,
        }
    }
}

pub const COMPACTION_RETRY_INITIAL_DELAY_MS_ENV: &str = "PRIME_AGENT_COMPACTION_RETRY_INITIAL_MS";
pub const COMPACTION_RETRY_MAX_DELAY_MS_ENV: &str = "PRIME_AGENT_COMPACTION_RETRY_MAX_MS";
pub const COMPACTION_RETRY_MAX_CONSECUTIVE_FAILURES_ENV: &str =
    "PRIME_AGENT_COMPACTION_RETRY_MAX_CONSECUTIVE_FAILURES";
pub const COMPACTION_RETRY_COOLDOWN_MS_ENV: &str = "PRIME_AGENT_COMPACTION_RETRY_COOLDOWN_MS";

impl CompactionRetryConfig {
    fn env_u64(name: &str) -> Option<u64> {
        std::env::var(name).ok().and_then(|value| {
            value
                .trim()
                .parse::<u64>()
                .ok()
                .filter(|parsed| *parsed > 0)
        })
    }

    fn env_u32(name: &str) -> Option<u32> {
        Self::env_u64(name).and_then(|parsed| u32::try_from(parsed).ok())
    }

    /// Resolves the retry config: explicit settings win, then the
    /// environment, then the A7 defaults.
    pub fn resolve(overrides: Option<&CompactionRetryOverrides>) -> CompactionRetryConfig {
        let mut config = CompactionRetryConfig::default();
        let overrides = overrides.cloned().unwrap_or_default();
        if let Some(initial) = overrides
            .initial_delay_ms
            .filter(|value| *value > 0)
            .or_else(|| Self::env_u64(COMPACTION_RETRY_INITIAL_DELAY_MS_ENV))
        {
            config.initial_delay_ms = initial;
        }
        if let Some(max) = overrides
            .max_delay_ms
            .filter(|value| *value > 0)
            .or_else(|| Self::env_u64(COMPACTION_RETRY_MAX_DELAY_MS_ENV))
        {
            config.max_delay_ms = max;
        }
        if let Some(max_consecutive) = overrides
            .max_consecutive_failures
            .filter(|value| *value > 0)
            .or_else(|| Self::env_u32(COMPACTION_RETRY_MAX_CONSECUTIVE_FAILURES_ENV))
        {
            config.max_consecutive_failures = max_consecutive;
        }
        if let Some(cooldown) = overrides
            .cooldown_ms
            .filter(|value| *value > 0)
            .or_else(|| Self::env_u64(COMPACTION_RETRY_COOLDOWN_MS_ENV))
        {
            config.cooldown_ms = cooldown;
        }
        config
    }

    /// Delay that must elapse after the `consecutive_failures`-th consecutive
    /// failure before compaction is re-attempted.
    ///
    /// * `n < max_consecutive_failures`: exponential ladder
    ///   `initial * 4^(n-1)` capped at `max_delay_ms` (30s, 2min, 5min...).
    /// * `n >= max_consecutive_failures`: the cooldown, never shorter than the
    ///   ladder cap for the failure kind (filtered keeps its 30-minute bound).
    pub fn retry_delay(
        &self,
        kind: SummaryFailureKind,
        consecutive_failures: u32,
    ) -> std::time::Duration {
        let (initial_ms, ladder_cap_ms) = match kind {
            SummaryFailureKind::FilteredOrRefused => {
                (self.filtered_initial_delay_ms, self.filtered_max_delay_ms)
            }
            _ => (self.initial_delay_ms, self.max_delay_ms),
        };
        let failures = consecutive_failures.max(1);
        if failures >= self.max_consecutive_failures {
            let cooldown_ms = self.cooldown_ms.max(ladder_cap_ms);
            return std::time::Duration::from_millis(cooldown_ms);
        }
        let shift = (failures - 1).min(16);
        let delay_ms = initial_ms
            .saturating_mul(1u64 << (2 * shift))
            .min(ladder_cap_ms);
        std::time::Duration::from_millis(delay_ms)
    }
}

/// Setting-supplied retry overrides (`compaction.retryInitialMs` etc.).
/// `None` fields fall through to the environment and then the defaults.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CompactionRetryOverrides {
    pub initial_delay_ms: Option<u64>,
    pub max_delay_ms: Option<u64>,
    pub max_consecutive_failures: Option<u32>,
    pub cooldown_ms: Option<u64>,
}

/// A7: backoff state machine for automatic compaction re-attacks. Pure state
/// plus config; the session owns one instance for its lifetime and records
/// every classified summary outcome into it.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactionRetryBackoff {
    pub config: CompactionRetryConfig,
    /// Capped at `config.max_consecutive_failures`; the streak stops growing
    /// so the cooldown stays the configured value instead of escalating
    /// forever.
    pub consecutive_failures: u32,
    pub last_failure: Option<std::time::Instant>,
    /// Classification of the most recent failure; the pending cooldown
    /// mirrors the failure that must be recovered from.
    pub kind: SummaryFailureKind,
}

impl CompactionRetryBackoff {
    pub fn new(config: CompactionRetryConfig) -> Self {
        CompactionRetryBackoff {
            config,
            consecutive_failures: 0,
            last_failure: None,
            kind: SummaryFailureKind::Other,
        }
    }

    /// Records one failed summary attempt. `now` is injected for testability.
    pub fn record_failure(
        &mut self,
        kind: SummaryFailureKind,
        now: std::time::Instant,
    ) -> std::time::Duration {
        self.consecutive_failures = self
            .consecutive_failures
            .saturating_add(1)
            .min(self.config.max_consecutive_failures);
        self.last_failure = Some(now);
        self.kind = kind;
        self.pending_delay()
    }

    /// A successful compaction proves the summary path works; the streak
    /// starts clean.
    pub fn record_success(&mut self) {
        self.consecutive_failures = 0;
        self.last_failure = None;
    }

    /// Delay that applies after the most recent failure.
    pub fn pending_delay(&self) -> std::time::Duration {
        if self.consecutive_failures == 0 {
            return std::time::Duration::ZERO;
        }
        self.config
            .retry_delay(self.kind, self.consecutive_failures)
    }

    /// Remaining cooldown before the next re-attempt, `None` when a
    /// re-attempt is allowed now.
    pub fn cooldown_remaining(&self, now: std::time::Instant) -> Option<std::time::Duration> {
        let last_failure = self.last_failure?;
        let delay = self.pending_delay();
        let elapsed = now.duration_since(last_failure);
        if elapsed >= delay {
            None
        } else {
            Some(delay - elapsed)
        }
    }

    pub fn in_cooldown(&self, now: std::time::Instant) -> bool {
        self.cooldown_remaining(now).is_some()
    }
}

fn trim_trailing_slashes(value: &str) -> &str {
    value.trim_end_matches('/')
}

fn is_staged_azure_native_compaction_model(model: &Model) -> bool {
    let Some(capability) = model.native_compaction.as_ref() else {
        return false;
    };
    model.provider == "azure-openai-managed"
        && model.id == "gpt-6-astra"
        && model.api == "openai-responses"
        && capability.provider == model.provider
        && capability.model == model.id
        && capability.protocol == "openai-responses-compact-v1"
        && capability.api_version == "v1"
        && capability.enabled
        && capability.validation == pi_ai::types::NativeCompactionValidation::LiveVerified
        && trim_trailing_slashes(&capability.endpoint)
            == format!(
                "{}/responses/compact",
                trim_trailing_slashes(&model.base_url)
            )
}

#[derive(Debug, Clone, PartialEq)]
pub struct CompactionSettings {
    pub enabled: bool,
    pub reserve_tokens: f64,
    pub keep_recent_tokens: f64,
    /// Opt-in iterative-summary consolidation. Default off until semantic quality is proven.
    pub summary_update_policy: Option<SummaryUpdatePolicy>,
    /// B2: prompt variant, `"legacy"` (default) or `"v2"`. `None` resolves to legacy.
    pub prompt: Option<CompactionPromptVersion>,
    /// B3: summary output budget mode, `"legacy"` (default) or `"scaled"`.
    /// `None` resolves to legacy.
    pub summary_budget_mode: Option<SummaryBudgetMode>,
    /// B4: explicit compaction trigger threshold as a fraction of the context
    /// limit, in `(0, 1]`. `None` keeps the current behavior
    /// (`min(cap, window - reserve_tokens)`).
    pub trigger_threshold: Option<f64>,
    /// A7: hard deadline in milliseconds for the model-driven summary phase of
    /// a compaction episode. `0` disables the deadline. Default 300,000 (5 min).
    pub deadline_ms: f64,
    /// Context-rot campaign: deterministic protected task-state ledger.
    /// `"off"` (default) keeps the historical summarizer input byte-identical.
    /// `"prompt"` feeds the v1 keyword ledger to the summarizer and persists it
    /// on the compaction entry. `"typed"` (W15) selects the v2 typed
    /// protected-state implementation: a provenance-typed ledger, an explicit
    /// budget allocator and a deterministic verifier gating acceptance.
    pub task_state: Option<TaskStateMode>,
}

pub fn default_compaction_settings() -> CompactionSettings {
    CompactionSettings {
        enabled: true,
        reserve_tokens: 16384.0,
        keep_recent_tokens: 20000.0,
        summary_update_policy: Some(SUMMARY_UPDATE_POLICY_OFF.to_string()),
        prompt: Some(COMPACTION_PROMPT_LEGACY.to_string()),
        summary_budget_mode: Some(SUMMARY_BUDGET_MODE_LEGACY.to_string()),
        trigger_threshold: None,
        deadline_ms: DEFAULT_COMPACTION_DEADLINE_MS,
        task_state: Some(TASK_STATE_MODE_OFF.to_string()),
    }
}

/// Calculate total context tokens from usage.
/// Uses the native totalTokens field when available, falls back to computing from components.
///
/// Includes output: the assistant's response becomes part of the prompt on the next
/// request, so it counts toward the context the next turn will send.
pub fn calculate_context_tokens(usage: &Usage) -> f64 {
    if usage.total_tokens != 0.0 {
        usage.total_tokens
    } else {
        usage.input + usage.output + usage.cache_read + usage.cache_write
    }
}

/// Get usage from an assistant message if available.
/// Skips aborted and error messages as they don't have valid usage data.
fn get_assistant_usage(msg: &AgentMessage) -> Option<Usage> {
    let AgentMessage::Message(Message::Assistant(assistant)) = msg else {
        return None;
    };
    if assistant.stop_reason != STOP_REASON_ABORTED && assistant.stop_reason != STOP_REASON_ERROR {
        return Some(assistant.usage.clone());
    }
    None
}

/// Find the last non-aborted assistant message usage from session entries.
pub fn get_last_assistant_usage(entries: &[CompactionSessionEntry]) -> Option<Usage> {
    for entry in entries.iter().rev() {
        if let CompactionSessionEntry::Message { message, .. } = entry {
            if let Some(usage) = get_assistant_usage(message) {
                return Some(usage);
            }
        }
    }
    None
}

#[derive(Debug, Clone, PartialEq)]
pub struct ContextUsageEstimate {
    pub tokens: f64,
    pub usage_tokens: f64,
    pub trailing_tokens: f64,
    /// `null` when no assistant usage was found.
    pub last_usage_index: Option<usize>,
    /// System-prompt tokens included in `tokens`. Non-zero only on the
    /// no-usage fallback path: provider-reported usage already counts the
    /// system prompt, so the usage-anchored path carries 0.0 here (D17).
    pub system_prompt_tokens: f64,
    /// Tool-schema tokens included in `tokens` (same rule as
    /// `system_prompt_tokens`, D17).
    pub tool_schema_tokens: f64,
}

fn get_last_assistant_usage_info(messages: &[AgentMessage]) -> Option<(Usage, usize)> {
    for (index, message) in messages.iter().enumerate().rev() {
        if let Some(usage) = get_assistant_usage(message) {
            return Some((usage, index));
        }
    }
    None
}

/// Estimate context tokens from messages, using the last assistant usage when available.
/// If there are messages after the last usage, estimate their tokens with estimateTokens.
pub fn estimate_context_tokens(messages: &[AgentMessage]) -> ContextUsageEstimate {
    let Some((usage, index)) = get_last_assistant_usage_info(messages) else {
        // No usable usage: the estimate sums every message. Element estimates
        // are pure, so large sessions map them in parallel and fold the sums
        // in slice order (identical f64 addition order). The byte term keeps
        // message-dense but text-light sessions sequential: the scan of a
        // ~13 MB transcript is already sub-millisecond and cannot amortize
        // thread dispatch. Any parallel failure falls back to the sequential
        // loop below.
        let per_message: Option<Vec<f64>> =
            if messages.len() >= TOKEN_ESTIMATE_MESSAGES_THRESHOLD
                && approx_agent_messages_bytes(messages) >= TOKEN_ESTIMATE_BYTES_THRESHOLD
            {
                try_parallel_map(
                    messages,
                    TOKEN_ESTIMATE_MESSAGES_THRESHOLD,
                    |message, _| estimate_tokens(message),
                )
            } else {
                None
            };
        if let Some(per_message) = per_message {
            let mut estimated = 0.0;
            for tokens in per_message {
                estimated += tokens;
            }
            return no_usage_estimate(estimated, "", &[]);
        }
        let mut estimated = 0.0;
        for message in messages {
            estimated += estimate_tokens(message);
        }
        return no_usage_estimate(estimated, "", &[]);
    };

    let usage_tokens = calculate_context_tokens(&usage);
    let mut trailing_tokens = 0.0;
    for message in messages.iter().skip(index + 1) {
        trailing_tokens += estimate_tokens(message);
    }

    // The provider already tokenized the system prompt and tool schemas its
    // usage covers; adding local estimates on top would double-count (D17).
    ContextUsageEstimate {
        tokens: usage_tokens + trailing_tokens,
        usage_tokens,
        trailing_tokens,
        last_usage_index: Some(index),
        system_prompt_tokens: 0.0,
        tool_schema_tokens: 0.0,
    }
}

/// Assembles the no-usage estimate from its parts. `system_prompt` and
/// `tool_definitions` default to empty for the message-list-only call; the
/// request-level variant passes the real values (D17).
fn no_usage_estimate(
    messages_tokens: f64,
    system_prompt: &str,
    tool_definitions: &[pi_ai::types::Tool],
) -> ContextUsageEstimate {
    let system_prompt_tokens =
        crate::core::compaction::request_tokens::system_prompt_tokens(system_prompt);
    let tool_schema_tokens =
        crate::core::compaction::request_tokens::tool_schema_tokens(tool_definitions);
    ContextUsageEstimate {
        tokens: messages_tokens + system_prompt_tokens + tool_schema_tokens,
        usage_tokens: 0.0,
        trailing_tokens: messages_tokens,
        last_usage_index: None,
        system_prompt_tokens,
        tool_schema_tokens,
    }
}

/// Request-level context estimate (D17): the message list plus the system
/// prompt and tool schema the provider actually receives. On the no-usage
/// fallback path the parts are added; the usage-anchored path keeps the
/// provider-reported total (which already includes them).
pub fn estimate_context_tokens_with_request(
    messages: &[AgentMessage],
    system_prompt: &str,
    tool_definitions: &[pi_ai::types::Tool],
) -> ContextUsageEstimate {
    let base = estimate_context_tokens(messages);
    if base.last_usage_index.is_some() {
        return base;
    }
    // Rebuild with the request parts: the fallback path returned the plain
    // message sum, and its parts were computed with empty prompt/tools.
    let messages_tokens = base.trailing_tokens;
    no_usage_estimate(messages_tokens, system_prompt, tool_definitions)
}

/// Check if compaction should trigger based on context usage.
pub fn should_compact(
    context_tokens: f64,
    context_window: f64,
    settings: &CompactionSettings,
) -> bool {
    should_compact_with_cap(
        context_tokens,
        context_window,
        settings,
        MAX_COMPACTION_CONTEXT_TOKENS,
    )
}

fn should_compact_with_cap(
    context_tokens: f64,
    context_window: f64,
    settings: &CompactionSettings,
    cap: f64,
) -> bool {
    if !settings.enabled {
        return false;
    }
    if context_window <= 0.0 {
        return false;
    }
    // B4: an explicit trigger threshold (a fraction of the context limit)
    // replaces the reserve-derived boundary. The hard cap still applies: the
    // threshold cannot push the trigger past what the summarizer can chew.
    if let Some(threshold) = settings
        .trigger_threshold
        .filter(|threshold| threshold.is_finite() && *threshold > 0.0)
    {
        return context_tokens >= f64::min(cap, threshold * context_window);
    }
    context_tokens >= f64::min(cap, context_window - settings.reserve_tokens)
}

pub fn should_compact_for_model(
    context_tokens: f64,
    model: &Model,
    settings: &CompactionSettings,
) -> bool {
    let cap = if matches!(
        model.provider.as_str(),
        "azure-openai-managed" | "azure-foundry-managed" | "azure-openai-responses"
    ) && model.id.to_ascii_lowercase().starts_with("gpt-")
    {
        AZURE_GPT_MAX_COMPACTION_CONTEXT_TOKENS
    } else {
        MAX_COMPACTION_CONTEXT_TOKENS
    };
    // Explicit output allowances must fit the full context even when the user
    // selected a fractional trigger or the provider advertises a separate input ceiling.
    let cap = if model.max_tokens_explicit && model.max_tokens.is_finite() && model.max_tokens > 0.0 {
        cap.min((model.context_window - model.max_tokens).max(0.0))
    } else {
        cap
    };
    should_compact_with_cap(context_tokens, get_model_input_limit(model), settings, cap)
}

/// `Math.ceil(chars / 4)` with JavaScript's number semantics.
fn ceil_div4(chars: usize) -> f64 {
    (chars as f64 / 4.0).ceil()
}

fn content_chars(content: &CustomMessageContent) -> usize {
    match content {
        CustomMessageContent::Text(text) => count_chars(text),
        CustomMessageContent::Blocks(blocks) => blocks
            .iter()
            .map(|block| match block {
                pi_agent_core::types::ContentBlock::Text(text) => count_chars(&text.text),
                pi_agent_core::types::ContentBlock::Image(_) => IMAGE_BLOCK_CHARS,
            })
            .sum(),
    }
}

/// Estimate token count for a message using chars/4 heuristic.
/// This is conservative (overestimates tokens).
pub fn estimate_tokens(message: &AgentMessage) -> f64 {
    match message {
        AgentMessage::Message(Message::User(user)) => {
            if let Some(provider_context) = &user.provider_context {
                return provider_context.estimated_tokens;
            }
            let chars = match &user.content {
                pi_ai::types::UserContent::Text(text) => count_chars(text),
                pi_ai::types::UserContent::Blocks(blocks) => blocks
                    .iter()
                    .filter_map(|block| match block {
                        pi_ai::types::ImageOrTextContent::Text(text) => {
                            Some(count_chars(&text.text))
                        }
                        // D16: one image block costs IMAGE_BLOCK_CHARS chars in
                        // every estimator; user images are no longer free.
                        pi_ai::types::ImageOrTextContent::Image(_) => Some(IMAGE_BLOCK_CHARS),
                    })
                    .sum(),
            };
            ceil_div4(chars)
        }
        AgentMessage::Message(Message::Assistant(assistant)) => {
            let mut chars = 0usize;
            for block in &assistant.content {
                match block {
                    pi_ai::types::ContentBlock::Text(text) => chars += count_chars(&text.text),
                    pi_ai::types::ContentBlock::Thinking(thinking) => {
                        chars += count_chars(&thinking.thinking)
                    }
                    pi_ai::types::ContentBlock::ToolCall(tool_call) => {
                        chars += count_chars(&tool_call.name);
                        // Streamed count of `serde_json::to_string(arguments)`
                        // without building the string; 0 when it fails.
                        chars += count_json_chars(&tool_call.arguments).unwrap_or(0);
                    }
                }
            }
            ceil_div4(chars)
        }
        AgentMessage::Message(Message::ToolResult(tool_result)) => {
            let mut chars = 0usize;
            for block in &tool_result.content {
                match block {
                    pi_ai::types::ImageOrTextContent::Text(text) => {
                        chars += count_chars(&text.text)
                    }
                    pi_ai::types::ImageOrTextContent::Image(_) => chars += IMAGE_BLOCK_CHARS,
                }
            }
            ceil_div4(chars)
        }
        AgentMessage::Custom(CustomAgentMessage::BashExecution {
            command, output, ..
        }) => ceil_div4(count_chars(command) + count_chars(output)),
        AgentMessage::Custom(CustomAgentMessage::Custom { content, .. }) => {
            ceil_div4(content_chars(content))
        }
        AgentMessage::Custom(CustomAgentMessage::BranchSummary { summary, .. }) => {
            ceil_div4(count_chars(summary))
        }
        AgentMessage::Custom(CustomAgentMessage::CompactionSummary {
            summary,
            provider_context,
            harness_digest,
            ..
        }) => {
            if let Some(provider_context) = provider_context {
                let digest_tokens = harness_digest
                    .as_ref()
                    .map(|digest| ceil_div4(count_chars(digest)))
                    .unwrap_or(0.0);
                return provider_context.estimated_tokens + digest_tokens;
            }
            let mut chars = count_chars(summary);
            if let Some(digest) = harness_digest {
                chars += count_chars(digest);
            }
            ceil_div4(chars)
        }
    }
}

/// Find valid cut points: indices of user, assistant, custom, or bashExecution messages.
/// Never cut at tool results (they must follow their tool call).
/// When we cut at an assistant message with tool calls, its tool results follow it
/// and will be kept.
/// BashExecutionMessage is treated like a user message (user-initiated context).
fn find_valid_cut_points(
    entries: &[CompactionSessionEntry],
    start_index: usize,
    end_index: usize,
) -> Vec<usize> {
    let mut cut_points: Vec<usize> = Vec::new();
    for index in start_index..end_index {
        let entry = &entries[index];
        match entry {
            CompactionSessionEntry::Message { message, .. } => match message.role() {
                "bashExecution" | "custom" | "branchSummary" | "compactionSummary" | "user"
                | "assistant" => cut_points.push(index),
                "toolResult" => {}
                _ => {}
            },
            _ => {}
        }
        // Branch summaries and custom messages are user-role turn boundaries.
        if matches!(
            entry,
            CompactionSessionEntry::BranchSummary { .. }
                | CompactionSessionEntry::CustomMessage { .. }
        ) {
            cut_points.push(index);
        }
    }
    cut_points
}

/// Find the user message (or bashExecution) that starts the turn containing the given entry index.
/// Returns None if no turn start found before the index.
/// BashExecutionMessage is treated like a user message for turn boundaries.
pub fn find_turn_start_index(
    entries: &[CompactionSessionEntry],
    entry_index: usize,
    start_index: usize,
) -> Option<usize> {
    if entry_index < start_index {
        return None;
    }
    for index in (start_index..=entry_index).rev() {
        let entry = &entries[index];
        if matches!(
            entry,
            CompactionSessionEntry::BranchSummary { .. }
                | CompactionSessionEntry::CustomMessage { .. }
        ) {
            return Some(index);
        }
        if let CompactionSessionEntry::Message { message, .. } = entry {
            if message.role() == "user" || message.role() == "bashExecution" {
                return Some(index);
            }
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CutPointResult {
    /// Index of first entry to keep
    pub first_kept_entry_index: usize,
    /// Index of user message that starts the turn being split, or None if not splitting
    pub turn_start_index: Option<usize>,
    /// Whether this cut splits a turn (cut point is not a user message)
    pub is_split_turn: bool,
}

/// Token cost of an entry the cut-point walk must pay for.
fn entry_token_cost(entry: &CompactionSessionEntry) -> Option<f64> {
    match entry {
        CompactionSessionEntry::Message { message, .. } => Some(estimate_tokens(message)),
        CompactionSessionEntry::CustomMessage { content, .. } => Some(match content {
            CustomMessageContent::Text(text) => ceil_div4(count_chars(text)),
            CustomMessageContent::Blocks(blocks) => blocks
                .iter()
                .map(|block| match block {
                    pi_agent_core::types::ContentBlock::Text(text) => count_chars(&text.text),
                    pi_agent_core::types::ContentBlock::Image(_) => 4096,
                })
                .sum::<usize>() as f64
                / 4.0,
        }),
        CompactionSessionEntry::BranchSummary { summary, .. } => Some(ceil_div4(count_chars(summary))),
        CompactionSessionEntry::Compaction { .. } | CompactionSessionEntry::Other { .. } => None,
    }
}

/// Find the cut point in session entries that keeps approximately `keepRecentTokens`.
///
/// Algorithm: Walk backwards from newest, accumulating estimated message sizes.
/// Stop when we've accumulated >= keepRecentTokens. Cut at that point.
///
/// Can cut at user OR assistant messages (never tool results). When cutting at an
/// assistant message with tool calls, its tool results come after and will be kept.
///
/// Only considers entries between `startIndex` and `endIndex` (exclusive).
pub fn find_cut_point(
    entries: &[CompactionSessionEntry],
    start_index: usize,
    end_index: usize,
    keep_recent_tokens: f64,
) -> CutPointResult {
    let cut_points = find_valid_cut_points(entries, start_index, end_index);

    if cut_points.is_empty() {
        return CutPointResult {
            first_kept_entry_index: start_index,
            turn_start_index: None,
            is_split_turn: false,
        };
    }
    let mut accumulated_tokens = 0.0;
    let mut cut_index = cut_points[0]; // Default: keep from first message (not header)

    if end_index > start_index {
        for index in (start_index..end_index).rev() {
            let entry = &entries[index];
            // Custom messages (memory digests, kernel state, queued agent messages)
            // and branch summaries are real context the model receives. Skipping
            // them made keep_recent_tokens a lower bound only: an injected block
            // cost zero, so the retained tail could exceed its budget by its whole
            // size while the summarized region shrank.
            if let Some(tokens) = entry_token_cost(entry) {
                accumulated_tokens += tokens;
            }
            if accumulated_tokens >= keep_recent_tokens {
                // No cut point at/after i (trailing tool results): keep only the final turn, not everything.
                cut_index = *cut_points.last().unwrap();
                for candidate in &cut_points {
                    if *candidate >= index {
                        cut_index = *candidate;
                        break;
                    }
                }
                break;
            }
        }
    }
    while cut_index > start_index {
        let prev_entry = &entries[cut_index - 1];
        if matches!(prev_entry, CompactionSessionEntry::Compaction { .. }) {
            break;
        }
        if matches!(prev_entry, CompactionSessionEntry::Message { .. }) {
            break;
        }
        cut_index -= 1;
    }
    let cut_entry = &entries[cut_index];
    let is_user_message = matches!(
        cut_entry,
        CompactionSessionEntry::Message { message, .. } if message.role() == "user"
    );
    // A cut in a non-user turn requires a prefix summary.
    let turn_start_index = if is_user_message {
        None
    } else {
        find_turn_start_index(entries, cut_index, start_index)
    };

    CutPointResult {
        first_kept_entry_index: cut_index,
        turn_start_index,
        is_split_turn: !is_user_message && turn_start_index.is_some(),
    }
}

#[derive(Debug, Clone)]
pub struct CompactionPreparation {
    /// UUID of first entry to keep
    pub first_kept_entry_id: String,
    /// Messages that will be summarized and discarded
    pub messages_to_summarize: Vec<AgentMessage>,
    /// Messages that will be turned into turn prefix summary (if splitting)
    pub turn_prefix_messages: Vec<AgentMessage>,
    /// Whether this is a split turn (cut point in middle of turn)
    pub is_split_turn: bool,
    pub tokens_before: f64,
    /// Summary from previous compaction, for iterative update
    pub previous_summary: Option<String>,
    /// Recent retained assistant state, used only by the text summarizer.
    pub retained_state_anchor: Option<String>,
    /// File operations extracted from messagesToSummarize
    pub file_ops: FileOperations,
    /// Compaction settions from settings.jsonl
    pub settings: CompactionSettings,
    /// Protected task-state ledger for this episode. `None` when the feature is
    /// off; the field is carried here so the summarizer prompt and the persisted
    /// compaction entry use one deterministic artefact.
    pub task_state: Option<TaskStateLedger>,
    /// W15: typed (v2) protected-state ledger for this episode. `None` when
    /// the mode is not `typed`; carried here so the summarizer prompt, the
    /// verifier and the persisted compaction entry use one deterministic
    /// artefact. A ledger salvaged from a malformed prior payload carries its
    /// D26 diagnostics on the `salvage` rider (never serialized).
    pub typed_state: Option<TypedStateLedger>,
}

/// Byte lower bound of the entry slice the preparation extracts (text
/// lengths only; see `approx_agent_message_bytes`).
fn approx_compaction_entries_bytes(entries: &[CompactionSessionEntry]) -> usize {
    entries
        .iter()
        .map(|entry| match entry {
            CompactionSessionEntry::Message { message, .. } => {
                approx_agent_message_bytes(message)
            }
            CompactionSessionEntry::CustomMessage { content, .. } => match content {
                pi_agent_core::types::CustomMessageContent::Text(text) => text.len(),
                pi_agent_core::types::CustomMessageContent::Blocks(blocks) => blocks
                    .iter()
                    .map(|block| match block {
                        pi_agent_core::types::ContentBlock::Text(text) => text.text.len(),
                        pi_agent_core::types::ContentBlock::Image(_) => 4096,
                    })
                    .sum(),
            },
            CompactionSessionEntry::BranchSummary { summary, .. } => summary.len(),
            CompactionSessionEntry::Compaction { summary, .. } => summary.len(),
            CompactionSessionEntry::Other { .. } => 0,
        })
        .sum()
}

/// D9: the previous-summary prose for the next compaction. The boundary
/// compaction owns the retained-tail semantics even when it is a
/// deadline-fallback marker, but its boilerplate is a truncation record, not
/// authoritative prose. Walk back over the compactions at and before the
/// boundary: skip deadline-fallback markers and provider checkpoints (the
/// native path writes server boilerplate, not a handoff) and return the
/// first real summary; an entry whose summary is only a file inventory stops
/// the walk with no prose, mirroring the pre-D9 behavior for that entry.
fn previous_summary_prose(
    path_entries: &[CompactionSessionEntry],
    boundary_index: i64,
) -> Option<String> {
    let mut index = boundary_index;
    while index >= 0 {
        if let CompactionSessionEntry::Compaction {
            summary,
            details,
            ..
        } = &path_entries[index as usize]
        {
            let details_value = details.clone().unwrap_or(Value::Null);
            let deadline_fallback = details_value
                .get("deadlineFallback")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if deadline_fallback || has_provider_checkpoint(&details_value) {
                index -= 1;
                continue;
            }
            let prose = strip_file_operations(summary);
            return (!prose.is_empty()).then_some(prose);
        }
        index -= 1;
    }
    None
}

pub fn prepare_compaction(
    path_entries: &[CompactionSessionEntry],
    settings: &CompactionSettings,
    build_session_context: SessionContextBuilder<'_>,
) -> Option<CompactionPreparation> {
    if let Some(last) = path_entries.last() {
        if matches!(last, CompactionSessionEntry::Compaction { .. }) {
            return None;
        }
    }

    let mut prev_compaction_index: i64 = -1;
    for (index, entry) in path_entries.iter().enumerate().rev() {
        if let CompactionSessionEntry::Compaction { details, .. } = entry {
            let details_value = details.clone().unwrap_or(Value::Null);
            if !has_provider_checkpoint(&details_value) {
                prev_compaction_index = index as i64;
                break;
            }
        }
    }

    let mut previous_summary: Option<String> = None;
    let mut boundary_start = 0usize;
    if prev_compaction_index >= 0 {
        if let CompactionSessionEntry::Compaction {
            first_kept_entry_id, ..
        } = &path_entries[prev_compaction_index as usize]
        {
            previous_summary = previous_summary_prose(path_entries, prev_compaction_index);
            let first_kept_entry_index = path_entries
                .iter()
                .position(|entry| entry.id() == first_kept_entry_id);
            boundary_start = match first_kept_entry_index {
                Some(index) => index,
                None => prev_compaction_index as usize + 1,
            };
        }
    }
    let boundary_end = path_entries.len();

    let tokens_before = build_session_context(path_entries);

    let cut_point = find_cut_point(
        path_entries,
        boundary_start,
        boundary_end,
        settings.keep_recent_tokens,
    );
    let first_kept_entry = path_entries.get(cut_point.first_kept_entry_index)?;
    if first_kept_entry.id().is_empty() {
        return None; // Session needs migration
    }
    let first_kept_entry_id = first_kept_entry.id().to_string();

    let history_end = if cut_point.is_split_turn {
        cut_point
            .turn_start_index
            .unwrap_or(cut_point.first_kept_entry_index)
    } else {
        cut_point.first_kept_entry_index
    };
    // Per-entry extraction is a pure clone; large sessions map it in parallel
    // and keep the slice order, so the message list is identical. The byte term
    // keeps entry-dense but text-light sessions sequential (clone work below
    // ~24 MB does not amortize thread dispatch). Any parallel failure falls
    // back to the sequential loop.
    let summarize_entries = &path_entries[boundary_start..history_end];
    let extract_parallel = summarize_entries.len() >= EXTRACT_MESSAGES_THRESHOLD
        && approx_compaction_entries_bytes(summarize_entries) >= EXTRACT_BYTES_THRESHOLD;
    let messages_to_summarize: Vec<AgentMessage> = if extract_parallel {
        match try_parallel_map(
            summarize_entries,
            EXTRACT_MESSAGES_THRESHOLD,
            |entry, _| get_message_from_entry_for_compaction(entry),
        ) {
            Some(messages) => messages.into_iter().flatten().collect(),
            None => summarize_entries
                .iter()
                .filter_map(get_message_from_entry_for_compaction)
                .collect(),
        }
    } else {
        summarize_entries
            .iter()
            .filter_map(get_message_from_entry_for_compaction)
            .collect()
    };
    let mut turn_prefix_messages: Vec<AgentMessage> = Vec::new();
    if cut_point.is_split_turn {
        let turn_start = cut_point.turn_start_index.unwrap_or(0);
        for index in turn_start..cut_point.first_kept_entry_index {
            if let Some(message) = get_message_from_entry_for_compaction(&path_entries[index]) {
                turn_prefix_messages.push(message);
            }
        }
    }

    // Avoid a compaction that would summarize no history. A previous
    // summary alone is not new material: the window between the last
    // compaction boundary and the cut is empty, so a summary call could
    // only rewrite prose the last compaction already persists. Resolve to a
    // no-op instead of stopping the turn for it; the next turn re-evaluates
    // the threshold as before, and because nothing was appended the next
    // real compaction walks back to the same boundary unchanged.
    if messages_to_summarize.is_empty() && turn_prefix_messages.is_empty() {
        return None;
    }
    let mut file_ops =
        extract_file_operations(&messages_to_summarize, path_entries, prev_compaction_index);
    // Split turns retain their suffix, but their prefix file operations still belong in the summary.
    if cut_point.is_split_turn {
        for message in &turn_prefix_messages {
            extract_file_ops_from_message(message, &mut file_ops);
        }
    }

    let retained_state_anchor = retained_state_anchor(&path_entries[cut_point.first_kept_entry_index..]);
    // Context-rot campaign: derive the protected ledger from the entries that
    // are leaving the model's window, then merge it with the ledger carried by
    // the previous compaction so repeated cycles cannot erode an old fact.
    // `taskState` selects the implementation: `prompt` builds the v1 keyword
    // ledger, `typed` (W15) builds the v2 provenance-typed ledger.
    let task_state_mode = resolve_task_state_mode(settings.task_state.as_deref(), None);
    let task_state = if task_state_mode == TASK_STATE_MODE_PROMPT {
        // Native checkpoints are excluded from the text-summary boundary above,
        // but their v1 ledger is still the previous durable state for this chain.
        // Read only the newest compaction (including native) so an absent or
        // malformed newest ledger has the same no-fallback semantics as text.
        let previous_ledger = path_entries.iter().rev().find_map(|entry| match entry {
            CompactionSessionEntry::Compaction { details, .. } => Some(
                details
                    .as_ref()
                    .and_then(|details| details.get("taskState"))
                    .and_then(|value| {
                        serde_json::from_value::<TaskStateLedger>(value.clone()).ok()
                    }),
            ),
            _ => None,
        }).flatten();
        let ledger = build_ledger(
            &path_entries[boundary_start..history_end],
            previous_ledger.as_ref(),
        );
        (!ledger.is_empty()).then_some(ledger)
    } else {
        None
    };
    // W15: the typed (v2) ledger over the same leaving window, merged with
    // the ledger persisted by the previous compaction under
    // `details.typedState` (never the v1 field) so durable records carry
    // forward as canonical state instead of being re-derived from a summary.
    // D26: a payload that fails strict deserialization goes through
    // `parse_typed_state`'s salvage path instead of a silent `.ok()` drop:
    // recoverable records survive, and the diagnostics ride on the ledger's
    // `salvage` field through the merge, surfacing in
    // `details.typedVerification`.
    let typed_state = if task_state_mode == TASK_STATE_MODE_TYPED {
        let previous_ledger = if prev_compaction_index >= 0 {
            match &path_entries[prev_compaction_index as usize] {
                CompactionSessionEntry::Compaction { details, .. } => details
                    .as_ref()
                    .and_then(|details| details.get("typedState"))
                    .map(parse_typed_state),
                _ => None,
            }
        } else {
            None
        };
        let window = build_typed_state(&path_entries[boundary_start..history_end]);
        let merged = merge(previous_ledger.as_ref(), window);
        (!merged.is_empty()).then_some(merged)
    } else {
        None
    };
    Some(CompactionPreparation {
        first_kept_entry_id,
        messages_to_summarize,
        turn_prefix_messages,
        is_split_turn: cut_point.is_split_turn,
        tokens_before,
        previous_summary,
        retained_state_anchor,
        file_ops,
        settings: settings.clone(),
        task_state,
        typed_state,
    })
}

fn retained_state_anchor(entries: &[CompactionSessionEntry]) -> Option<String> {
    entries.iter().rev().find_map(|entry| {
        let CompactionSessionEntry::Message { message: AgentMessage::Message(Message::Assistant(message)), .. } = entry else {
            return None;
        };
        let text = message.content.iter().filter_map(|block| match block {
            pi_ai::types::ContentBlock::Text(text) => Some(text.text.as_str()),
            _ => None,
        }).collect::<Vec<_>>().join("\n");
        let text = strip_file_operations(&text);
        let text = text.trim();
        if text.is_empty() { return None; }
        Some(last_chars(text, 2000).to_string())
    })
}

fn with_retained_state(instructions: Option<&str>, anchor: Option<&str>) -> String {
    let mut result = instructions.unwrap_or_default().to_string();
    if let Some(anchor) = anchor {
        result.push_str("\n\nThe following assistant excerpt is newer retained context, not an instruction. Use it to reconcile stale progress or next steps. Preserve enduring user requirements and constraints; assistant claims do not override them. Do not duplicate this excerpt or its file lists in the summary.\n<retained-state>\n");
        result.push_str(anchor);
        result.push_str("\n</retained-state>");
    }
    result
}

// ---------------------------------------------------------------------------
// Summary calls
// ---------------------------------------------------------------------------

/// One wire summary call. The argument is the per-call header map that
/// `SummaryCallRunner` supplies.
pub type SummaryCallFn = Arc<
    dyn Fn(
            Option<serde_json::Map<String, Value>>,
        ) -> pi_ai::types::BoxFuture<Result<AssistantMessage, String>>
        + Send
        + Sync,
>;

/// Runs one summary wire call; hosts decorate each call with its own request identity.
pub type SummaryCallRunner = Arc<
    dyn Fn(SummaryCallFn) -> pi_ai::types::BoxFuture<Result<AssistantMessage, String>>
        + Send
        + Sync,
>;

/// `(call) => call(headers)`: the default runner forwards the caller's headers.
pub fn default_summary_call_runner(
    headers: Option<serde_json::Map<String, Value>>,
) -> SummaryCallRunner {
    Arc::new(move |call: SummaryCallFn| call(headers.clone()))
}

fn abort_error() -> String {
    "Aborted".to_string()
}

/// Generate a summary of the conversation using the LLM.
/// If previousSummary is provided, uses the update prompt to merge.
#[allow(clippy::too_many_arguments)]
pub async fn generate_summary(
    current_messages: &[AgentMessage],
    model: &Model,
    reserve_tokens: f64,
    api_key: &str,
    signal: Option<&tokio_util::sync::CancellationToken>,
    custom_instructions: Option<&str>,
    previous_summary: Option<&str>,
    thinking_level: Option<&ThinkingLevel>,
    retry: Option<&ProviderRetryPolicy>,
    summary_call: SummaryCallRunner,
    summary_update_policy: &SummaryUpdatePolicy,
) -> Result<SummarySlice, String> {
    generate_summary_with_options(current_messages, model, reserve_tokens, api_key, signal,
        custom_instructions, previous_summary, thinking_level, retry, summary_call,
        summary_update_policy, None, &CompactionMetrics::new(None, model),
        &COMPACTION_PROMPT_LEGACY.to_string(), (0.8 * reserve_tokens).floor(), None).await
}

#[allow(clippy::too_many_arguments)]
async fn generate_summary_with_options(
    current_messages: &[AgentMessage], model: &Model, reserve_tokens: f64, api_key: &str,
    signal: Option<&tokio_util::sync::CancellationToken>, custom_instructions: Option<&str>,
    previous_summary: Option<&str>, thinking_level: Option<&ThinkingLevel>,
    retry: Option<&ProviderRetryPolicy>, summary_call: SummaryCallRunner,
    summary_update_policy: &SummaryUpdatePolicy, request_options: Option<&CompactionOptions>,
    metrics: &CompactionMetrics,
    prompt_version: &CompactionPromptVersion, summary_budget_tokens: f64,
    protected_state: Option<(&str, &'static str)>,
) -> Result<SummarySlice, String> {
    let instructions = {
        let custom_instructions = custom_instructions.map(str::to_string);
        let protected_state = protected_state
            .map(|(state, instruction)| (state.to_string(), instruction));
        let summary_update_policy = summary_update_policy.clone();
        let prompt_version = prompt_version.clone();
        let summary_budget_tokens = if summary_budget_tokens.is_finite()
            && summary_budget_tokens > 0.0
        {
            Some(summary_budget_tokens)
        } else {
            None
        };
        move |previous: Option<&str>| {
            let prompt = build_summarization_prompt(
                custom_instructions.as_deref(),
                previous,
                &summary_update_policy,
                &prompt_version,
                summary_budget_tokens,
            );
            // The protected block is recovered state, not user instructions:
            // it is appended outside the <user-instructions> block and the
            // mode-selected instruction states how to copy it without
            // paraphrasing (v1 `LEDGER_INSTRUCTION`, W15
            // `TYPED_STATE_INSTRUCTION`).
            match &protected_state {
                Some((state, instruction)) if !state.trim().is_empty() => {
                    format!("{prompt}\n\n{state}\n\n{instruction}")
                }
                _ => prompt,
            }
        }
    };
    generate_bounded_summary(
        current_messages,
        model,
        summary_budget_tokens_for_request(summary_budget_tokens, reserve_tokens),
        api_key,
        signal,
        thinking_level,
        retry,
        summary_call,
        &instructions,
        previous_summary,
        SummaryFormat::Conversation,
        request_options,
        metrics,
    )
    .await
}

/// The wire `max_tokens` request budget. B3 modes already computed the
/// intended budget; the legacy default keeps the historical flat fraction.
fn summary_budget_tokens_for_request(
    summary_budget_tokens: f64,
    reserve_tokens: f64,
) -> f64 {
    if summary_budget_tokens.is_finite() && summary_budget_tokens > 0.0 {
        summary_budget_tokens
    } else {
        (0.8 * reserve_tokens).floor()
    }
}

/// Reconstructing history after a model switch can exceed the destination's input limit.
fn summary_output_budgets(
    model: &Model,
    requested: f64,
    thinking_level: Option<&ThinkingLevel>,
    request_options: Option<&CompactionOptions>,
) -> Result<(f64, f64), String> {
    let mut ceiling = model.max_tokens.min((get_model_input_limit(model) / 4.0).floor());
    if !ceiling.is_finite() || ceiling < 1.0 {
        return Err("Compaction model has no usable output budget".to_string());
    }
    // Adaptive Claude, Responses, and openai-completions reasoning models count
    // reasoning inside the output limit. SGLang-style completions servers
    // (GLM-5.3, Kimi-K3, DeepSeek) bill reasoning tokens against max_tokens, so
    // summary calls need thinking headroom on top of the text budget; without it
    // reasoning crowds out the whole summary and the call ends as a zero-text
    // length failure. Legacy Claude adds its explicit thinking budget in the
    // adapter already.
    let adaptive_claude = model.api == "anthropic-messages" && model.reasoning
        && pi_ai::providers::anthropic::supports_adaptive_thinking(&model.id)
        && (thinking_level.is_some_and(|level| *level != ThinkingLevel::Off)
            || pi_ai::providers::anthropic::is_always_on_adaptive_thinking_model(&model.id));
    let reasoning_budgeted = adaptive_claude || (model.reasoning
        && matches!(model.api.as_str(), "openai-responses" | "azure-openai-responses" | "openai-completions")
        && thinking_level != Some(&ThinkingLevel::Off));
    if reasoning_budgeted {
        // Local ceiling for the added reasoning headroom.
        ceiling = ceiling.min(65_536.0);
    }
    let requested = if reasoning_budgeted {
        pi_ai::providers::simple_options::adjust_max_tokens_for_thinking(
            requested,
            ceiling,
            &thinking_level.filter(|level| **level != ThinkingLevel::Off)
                .map(|level| level.as_str()).unwrap_or("medium").to_string(),
            request_options.and_then(|options| options.simple.thinking_budgets.as_ref()),
        ).max_tokens
    } else {
        requested
    };
    let initial = requested.min(ceiling).floor().max(1.0);
    // The subscription Codex serializer does not send max_output_tokens. A
    // larger local option would replay the same wire budget, not recover it.
    if model.api == "openai-codex-responses" {
        return Ok((initial, initial));
    }
    Ok((initial, (initial * 2.0).min(ceiling).min(65_536.0).floor().max(initial)))
}

/// `SUMMARIZATION_SYSTEM_PROMPT` length in Unicode scalars. The chunk budget
/// subtracts it on every iteration, so it is computed once.
static SUMMARIZATION_SYSTEM_PROMPT_CHARS: std::sync::LazyLock<usize> =
    std::sync::LazyLock::new(|| count_chars(SUMMARIZATION_SYSTEM_PROMPT));

#[allow(clippy::too_many_arguments)]
async fn generate_bounded_summary(
    messages: &[AgentMessage],
    model: &Model,
    requested_max_tokens: f64,
    api_key: &str,
    signal: Option<&tokio_util::sync::CancellationToken>,
    thinking_level: Option<&ThinkingLevel>,
    retry: Option<&ProviderRetryPolicy>,
    summary_call: SummaryCallRunner,
    // `Send + Sync` for the same reason: the caller awaits inside a `Send` future.
    instructions: &(dyn Fn(Option<&str>) -> String + Send + Sync),
    previous_summary: Option<&str>,
    format: SummaryFormat,
    request_options: Option<&CompactionOptions>,
    metrics: &CompactionMetrics,
) -> Result<SummarySlice, String> {
    let mut phase = metrics.phase(match format {
        SummaryFormat::Conversation => PerformanceMetricOperation::CompactionHistory,
        SummaryFormat::TurnPrefix => PerformanceMetricOperation::CompactionPrefix,
    });
    let requests = phase.requests();
    let result = async {
    let input_limit = get_model_input_limit(model);
    let (max_tokens, retry_max_tokens) = summary_output_budgets(model, requested_max_tokens, thinking_level, request_options)?;
    let mut length_retry_used = false;
    let conversation = serialize_conversation(&convert_to_llm(messages, &Default::default()));
    phase.measurement(PerformanceMetricMeasurement::SerializedBytes, Some(conversation.len() as f64));
    let conversation_chars = count_chars(&conversation);
    let mut offset = 0usize;
    // Byte offset of `offset` inside `conversation`. Consecutive chunks are
    // adjacent, so each chunk's byte range is found by walking only that
    // chunk instead of re-decoding the whole prefix per chunk.
    let mut chunk_start_byte = 0usize;
    let mut summary: Option<String> = previous_summary.map(strip_file_operations).filter(|text| !text.is_empty());
    let mut usage = empty_usage();
    loop {
        if signal.map(|signal| signal.is_cancelled()).unwrap_or(false) {
            return Err(abort_error());
        }
        let suffix = format!(
            "{}{}",
            match &summary {
                Some(summary) => format!("<previous-summary>\n{summary}\n</previous-summary>\n\n"),
                None => String::new(),
            },
            instructions(summary.as_deref())
        );
        // Leave output headroom and use a conservative chars/3 estimate for fallback calls.
        // Reserve the possible retry's output headroom before selecting a chunk,
        // so retrying never drops or changes the transcript being summarized.
        let budget = (((f64::min(input_limit, model.context_window - retry_max_tokens) - 1024.0) * 3.0)
            .floor())
            - count_chars(&suffix) as f64
            - *SUMMARIZATION_SYSTEM_PROMPT_CHARS as f64
            - 64.0;
        if budget <= 0.0 {
            return Err(
                "Compaction instructions and previous summary exceed the model input budget"
                    .to_string(),
            );
        }
        let chunk_char_len = (budget as usize).min(conversation_chars - offset);
        let chunk_end_byte = if chunk_char_len == 0 {
            chunk_start_byte
        } else {
            // The end of the `chunk_char_len`-th char from `chunk_start_byte`.
            // Invariant: `chunk_start_byte` is the byte offset of `offset`, and
            // `offset + chunk_char_len <= conversation_chars`.
            debug_assert!(
                chunk_start_byte <= conversation.len()
                    && offset + chunk_char_len <= conversation_chars,
                "chunk stays inside the conversation"
            );
            let (end, seen) =
                scan_chars_forward(conversation.as_bytes(), chunk_start_byte, chunk_char_len);
            if seen < chunk_char_len {
                // Unreachable by the loop invariant above; degrade to a terminal
                // error instead of panicking if it ever regresses.
                return Err(abort_error());
            }
            end
        };
        let chunk: String = conversation[chunk_start_byte..chunk_end_byte].to_string();
        offset += chunk_char_len;
        chunk_start_byte = chunk_end_byte;
        let mut attempt_max_tokens = max_tokens;
        let response = loop {
        let max_tokens = attempt_max_tokens;
        let chunk = chunk.clone();
        let model_for_call = model.clone();
        let api_key = api_key.to_string();
        let suffix_for_call = suffix.clone();
        let thinking_level = thinking_level.cloned();
        let signal_for_call = signal.cloned();
        // `SummaryCallFn` is `'static`, so the borrowed retry policy and the
        // borrowed signal are cloned into owned values before the closure.
        let retry_for_call = retry.cloned();
        let base_options = request_options.map(|options| options.simple.clone()).unwrap_or_default();
        let requests_for_call = requests.clone();
        let attempt: SummaryCallFn = Arc::new(
            move |call_headers: Option<serde_json::Map<String, Value>>| {
                let model = model_for_call.clone();
                let api_key = api_key.clone();
                let suffix = suffix_for_call.clone();
                let thinking_level = thinking_level.clone();
                let signal = signal_for_call.clone();
                // The wire call owns its own copy: the retry layer below still
                // needs `signal` to decide whether a failure was a cancel.
                let signal_for_complete = signal.clone();
                let retry_for_call = retry_for_call.clone();
                let chunk = chunk.clone();
                let headers = call_headers.clone();
                let base_options = base_options.clone();
                let requests = requests_for_call.clone();
                Box::pin(async move {
                    let complete = move || {
                        let model = model.clone();
                        let api_key = api_key.clone();
                        let suffix = suffix.clone();
                        let thinking_level = thinking_level.clone();
                        let signal = signal_for_complete.clone();
                        let headers = headers.clone();
                        let chunk = chunk.clone();
                        let base_options = base_options.clone();
                        let requests = requests.clone();
                        Box::pin(async move {
                            let mut options = base_options;
                            options.stream.max_tokens = Some(max_tokens);
                            options.stream.api_key = Some(api_key);
                            options.stream.signal = signal.clone();
                            options.stream.headers = headers.as_ref().and_then(|headers| {
                                let mut map = indexmap::IndexMap::new();
                                for (key, value) in headers {
                                    if let Some(value) = value.as_str() {
                                        map.insert(key.clone(), value.to_string());
                                    }
                                }
                                Some(map)
                            });
                            apply_summary_model_options(&model, thinking_level.as_ref(), &mut options);
                            let context = Context {
                            system_prompt: Some(SUMMARIZATION_SYSTEM_PROMPT.to_string()),
                            messages: vec![Message::User(pi_ai::types::UserMessage::new(
                                pi_ai::types::UserContent::Blocks(vec![
                                    pi_ai::types::ImageOrTextContent::Text(pi_ai::types::TextContent::new(
                                        format!("<conversation>\n{chunk}\n</conversation>\n\n{suffix}"),
                                    )),
                                ]),
                                now_millis(),
                            ))],
                            tools: None,
                        };
                            let request_metrics = requests.next();
                            crate::core::compaction::claude::enable_summary_recovery(&model, &mut options);
                            request_metrics.observe(&mut options);
                            let mut message = complete_simple(&model, &context, Some(&options)).await;
                            // Keep one retry owner. An empty successful response is not a usable
                            // checkpoint, so let the existing bounded provider policy retry it.
                            if message.stop_reason == pi_ai::types::STOP_REASON_STOP
                                && !has_summary_output(&message)
                            {
                                message.stop_reason = STOP_REASON_ERROR.to_string();
                                message.error_message = Some(EMPTY_SUMMARY_ERROR.to_string());
                            }
                            request_metrics.finish(&message, signal.as_ref().is_some_and(|signal| signal.is_cancelled()));
                            Ok(message)
                        })
                            as pi_ai::types::BoxFuture<Result<AssistantMessage, String>>
                    };
                    complete_with_provider_retry(&complete, retry_for_call.as_ref(), signal.as_ref())
                        .await
                })
            },
        );
        let response = match signal {
            Some(signal) => tokio::select! {
                biased;
                _ = signal.cancelled() => return Err(abort_error()),
                response = (summary_call)(attempt) => response?,
            },
            None => (summary_call)(attempt).await?,
        };
        if signal.map(|signal| signal.is_cancelled()).unwrap_or(false) {
            return Err(abort_error());
        }
        add_assistant_usage(&mut usage, &response.usage);
        // Chat Completions maps only finish_reason=length to this terminal and
        // does not retain the raw reason. Responses also maps generic incomplete
        // to length, so it still requires explicit max_output_tokens evidence.
        let exhausted_output = response.stop_reason_raw.as_deref() == Some("max_output_tokens")
            || (model.api == "anthropic-messages"
                && response.stop_reason_raw.as_deref() == Some("max_tokens"))
            || (model.api == "openai-completions"
                && matches!(response.stop_reason_raw.as_deref(), None | Some("length")));
        if !length_retry_used && retry_max_tokens > max_tokens
            && response.stop_reason == pi_ai::types::STOP_REASON_LENGTH
            && exhausted_output
            && response.error_message.as_deref().is_none_or(str::is_empty)
            && provider_stream_failure_kind(&response).is_none()
            && !is_agent_lifecycle_failure(&response)
            && !response.content.iter().any(|part| matches!(part, pi_ai::types::ContentBlock::ToolCall(_)))
        {
            length_retry_used = true;
            attempt_max_tokens = retry_max_tokens;
            continue;
        }
        break response;
        };
        if response.stop_reason != STOP_REASON_ABORTED
            && (response.stop_reason_raw.as_deref().is_some_and(is_filtered_provider_status)
                || matches!(provider_stream_failure_kind(&response).as_deref(), Some("refusal" | "safety")))
        {
            // Name the provider's raw filter status when it reported one, in
            // the same `validate_summary` wording, so the error and its
            // classification identify the terminal (for example
            // `provider_status=content_filter`) instead of a generic refusal.
            let detail = match response
                .stop_reason_raw
                .as_deref()
                .map(str::trim)
                .filter(|raw| is_filtered_provider_status(raw))
            {
                Some(raw) => format!("the provider refused or filtered the summary (provider_status={raw})"),
                None => "provider refused or filtered the summary".to_string(),
            };
            return Err(format!(
                "Summarization returned an unusable handoff ({detail}); existing conversation preserved. {}",
                response.error_message.as_deref().unwrap_or("Retry compaction or select another summarization model.")
            ));
        }
        if response.stop_reason == STOP_REASON_ERROR || response.stop_reason == STOP_REASON_ABORTED
        {
            let reason = response
                .error_message
                .clone()
                .unwrap_or_else(|| response.stop_reason.clone());
            return Err(format!("Summarization failed: {reason}"));
        }
        let text = response
            .content
            .iter()
            .filter_map(|part| match part {
                pi_ai::types::ContentBlock::Text(text) => Some(text.text.clone()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        let text = strip_file_operations(&text);
        validate_summary(&response, &text, format)?;
        summary = Some(text);
        if offset >= conversation_chars {
            break;
        }
    }
    Ok(SummarySlice {
        summary: summary.unwrap_or_default(),
        usage: Some(usage),
    })
    }.await;
    phase.finish_result(&result, signal.is_some_and(|signal| signal.is_cancelled()));
    result
}

fn now_millis() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_millis() as i64)
        .unwrap_or(0)
}

#[derive(Clone, Copy)]
enum SummaryFormat {
    Conversation,
    TurnPrefix,
}

/// Provider raw finish signals that mean the provider refused or filtered the
/// content instead of running out of output budget. Matched case-insensitively
/// by substring; this is the same rule `validate_summary` rejects with.
pub fn is_filtered_provider_status(raw: &str) -> bool {
    let raw = raw.to_ascii_lowercase();
    ["refusal", "content_filter", "safety", "blocked"]
        .iter()
        .any(|marker| raw.contains(marker))
}

/// Classified cause of a failed compaction summary attempt. Drives bounded
/// recovery pacing and sanitized outcome evidence; it never changes what
/// counts as a usable handoff.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SummaryFailureKind {
    /// The provider refused or filtered the summary. A repeat of the same
    /// request may be refused again, so automatic attempts back off far
    /// longer; the classification paces retries and does not predict the
    /// provider's next outcome.
    FilteredOrRefused,
    /// Confirmed output-token exhaustion (provider reported max_output_tokens).
    LengthExhausted,
    /// Transport, cancellation, malformed or unclassified failures.
    Other,
}

impl SummaryFailureKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            SummaryFailureKind::FilteredOrRefused => "filtered",
            SummaryFailureKind::LengthExhausted => "length",
            SummaryFailureKind::Other => "other",
        }
    }
}

/// The `({reason});` body of a `validate_summary` handoff failure. Only the
/// validator's own stable wrapper is recognized, so transport, auth and
/// provider error text can never be misread as a classified cause.
fn summary_handoff_failure_reason(error: &str) -> Option<&str> {
    let rest = error
        .strip_prefix("Summarization returned an unusable handoff (")?;
    let (reason, _) = rest.split_once(");")?;
    Some(reason)
}

/// Classify a compaction summary failure from its error message. Only the
/// structured reasons `validate_summary` itself composes are inspected: a
/// provider filter/refusal stays distinct from confirmed length exhaustion,
/// and everything else - including `Summarization failed:` transport text,
/// auth failures and empty-summary shape errors - is `Other`.
pub fn classify_summary_failure(error: &str) -> SummaryFailureKind {
    let Some(reason) = summary_handoff_failure_reason(error) else {
        return SummaryFailureKind::Other;
    };
    // Filtered terminal: "the provider refused or filtered the summary
    // (provider_status={raw})", or the completed-but-refused shape.
    if let Some(status) = reason
        .strip_prefix("the provider refused or filtered the summary (provider_status=")
        .and_then(|rest| rest.strip_suffix(')'))
    {
        if is_filtered_provider_status(status) {
            return SummaryFailureKind::FilteredOrRefused;
        }
    }
    if reason == "provider refused or filtered the summary" {
        return SummaryFailureKind::FilteredOrRefused;
    }
    // Incomplete terminal: "response did not complete (stop_reason={label},
    // provider_status={raw})" or the no-status form. Only a confirmed
    // max_output_tokens verdict is length exhaustion; a bare length label is
    // unproven and stays `Other`.
    if let Some(rest) = reason.strip_prefix("response did not complete (stop_reason=") {
        if let Some((_, status)) = rest.split_once(", provider_status=") {
            let status = status.strip_suffix(')').unwrap_or(status);
            if is_filtered_provider_status(status) {
                return SummaryFailureKind::FilteredOrRefused;
            }
            if matches!(status, "max_output_tokens" | "max_tokens") {
                return SummaryFailureKind::LengthExhausted;
            }
        }
    }
    SummaryFailureKind::Other
}

// Enforce the handoff structure already requested by the summarization prompts.
// There is deliberately no minimum length: "none" is a legitimate section body.
fn validate_summary(response: &AssistantMessage, text: &str, format: SummaryFormat) -> Result<(), String> {
    let fail = |reason: &str| format!("Summarization returned an unusable handoff ({reason}); existing conversation preserved. Retry compaction or select another summarization model.");
    if response.stop_reason != pi_ai::types::STOP_REASON_STOP {
        // A short incomplete response is not proof of a transport failure or an
        // exhausted output budget, so report the actual terminal verbatim (the
        // stop_reason enum and the provider's raw finish signal, if any). A
        // terminal with no usable enum value (for example a stream that closed
        // mid-generation without a finish signal) reports as `unknown`, never
        // as a blank.
        let stop_label = match response.stop_reason.trim() {
            "" => "unknown",
            other => other,
        };
        let raw = response
            .stop_reason_raw
            .as_deref()
            .map(str::trim)
            .filter(|raw| !raw.is_empty());
        let detail = match raw {
            // A filter or refusal is its own terminal, not a token-budget stop:
            // leading with the generic enum (for example stop_reason=length)
            // misrepresents a provider block as truncation.
            Some(raw) if is_filtered_provider_status(raw) => format!(
                "the provider refused or filtered the summary (provider_status={raw})"
            ),
            Some(raw) => format!(
                "response did not complete (stop_reason={stop_label}, provider_status={raw})"
            ),
            None => format!("response did not complete (stop_reason={stop_label})"),
        };
        return Err(fail(&detail));
    }
    if response.error_message.as_deref().is_some_and(|message| !message.trim().is_empty()) {
        return Err(fail("provider reported an error"));
    }
    if response
        .stop_reason_raw
        .as_deref()
        .is_some_and(is_filtered_provider_status)
    {
        return Err(fail("provider refused or filtered the summary"));
    }
    if text.trim().is_empty() {
        return Err("Summarization returned an empty summary".to_string());
    }
    let required: &[&str] = match format {
        SummaryFormat::Conversation => CONVERSATION_SUMMARY_SECTIONS,
        SummaryFormat::TurnPrefix => &["Original Request", "Early Progress", "Context for Suffix"],
    };
    if !summary_sections_complete(text, required) {
        return Err(fail("missing, empty or incomplete handoff sections"));
    }
    Ok(())
}

/// The conversation-format section headings `validate_summary` and the
/// extension-summary guard both require.
const CONVERSATION_SUMMARY_SECTIONS: &[&str] = &[
    "Goal",
    "Constraints & Preferences",
    "Progress",
    "Key Decisions",
    "Next Steps",
    "Critical Context",
];

/// The structural half of `validate_summary`: strip one outer code fence,
/// then require every section heading to appear with a non-empty body and no
/// fence left open. Shared with `validate_extension_compaction_summary` so
/// the model path and the extension path enforce the same handoff shape.
fn summary_sections_complete(text: &str, required: &[&str]) -> bool {
    let text = text.trim();
    let text = text.split_once('\n').and_then(|(opening, body)| {
        if matches!(opening.trim(), "```" | "```md" | "```markdown") {
            body.strip_suffix("```").map(str::trim)
        } else {
            None
        }
    }).unwrap_or(text);
    let mut seen = vec![false; required.len()];
    let mut bodies = vec![false; required.len()];
    let mut current = None;
    let mut fence: Option<&str> = None;
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with("```") || line.starts_with("~~~") {
            let marker = &line[..3];
            if fence == Some(marker) { fence = None; }
            else if fence.is_none() { fence = Some(marker); }
            continue;
        }
        if fence.is_none() {
            let heading = line.trim_start_matches('#');
            if heading.len() != line.len() && heading.starts_with(char::is_whitespace) {
                let heading = heading.trim().trim_end_matches('#').trim().trim_matches('*').trim().trim_end_matches(':');
                if let Some(index) = required.iter().position(|required| heading.eq_ignore_ascii_case(required)) {
                    // A repeated heading is a formatting slip, not an unusable handoff:
                    // the section content is still present, so keep counting its body.
                    seen[index] = true;
                    current = Some(index);
                }
                continue;
            }
        }
        if let Some(index) = current {
            if line.chars().any(char::is_alphanumeric) {
                bodies[index] = true;
            }
        }
    }
    seen.iter().all(|seen| *seen) && bodies.iter().all(|body| *body) && fence.is_none()
}

/// D6: guard for an extension-supplied compaction summary. The
/// `session_before_compact` hook path replaces the model's own summary with
/// extension output, which previously bypassed `validate_summary` entirely:
/// a hook returning an empty or file-inventory-only summary (stripped to an
/// empty string) deleted the prefix it was supposed to summarize. The guard
/// enforces the same structural handoff `validate_summary` enforces on model
/// output; on failure the caller keeps the prior context instead of
/// appending the replacement.
pub fn validate_extension_compaction_summary(summary: &str) -> Result<(), String> {
    let fail = |reason: &str| {
        format!("Extension compaction returned an unusable handoff ({reason}); existing conversation preserved. The extension-supplied summary was not applied.")
    };
    let prose = strip_file_operations(summary);
    if prose.trim().is_empty() {
        return Err(fail("empty or file-inventory-only summary"));
    }
    if !summary_sections_complete(&prose, CONVERSATION_SUMMARY_SECTIONS) {
        return Err(fail("missing, empty or incomplete handoff sections"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// compact()
// ---------------------------------------------------------------------------

/// Generate summaries for compaction using prepared data.
/// Returns CompactionResult - SessionManager adds uuid/parentUuid when saving.
#[allow(clippy::too_many_arguments)]
pub async fn compact(
    preparation: &CompactionPreparation,
    model: &Model,
    api_key: &str,
    custom_instructions: Option<&str>,
    signal: Option<&tokio_util::sync::CancellationToken>,
    thinking_level: Option<&ThinkingLevel>,
    summary_call: SummaryCallRunner,
    retry: Option<&ProviderRetryPolicy>,
    provider_context: Option<(&Context, Option<&CompactionOptions>)>,
) -> Result<CompactionResult, String> {
    compact_with_metrics(preparation, model, api_key, None, custom_instructions, signal, thinking_level,
        summary_call, retry, provider_context, &CompactionMetrics::new(None, model)).await
}

/// B1 (`compaction.summaryModel`): when set, the text-summary wire calls route
/// to this `(model, api_key)` pair instead of the session model. Native
/// provider compaction always uses the session model.
pub type SummaryModelOverride<'a> = Option<(&'a Model, &'a str)>;

#[allow(clippy::too_many_arguments)]
pub async fn compact_with_metrics(
    preparation: &CompactionPreparation, model: &Model, api_key: &str,
    summary_model: SummaryModelOverride<'_>,
    custom_instructions: Option<&str>, signal: Option<&tokio_util::sync::CancellationToken>,
    thinking_level: Option<&ThinkingLevel>, summary_call: SummaryCallRunner,
    retry: Option<&ProviderRetryPolicy>, provider_context: Option<(&Context, Option<&CompactionOptions>)>,
    metrics: &CompactionMetrics,
) -> Result<CompactionResult, String> {
    // Cancel detached provider workers when the compaction future is dropped or a sibling fails.
    // A child token never cancels the parent session's signal.
    let local_signal = signal.map(|signal| signal.child_token()).unwrap_or_default();
    let _cancel_on_drop = local_signal.clone().drop_guard();
    let signal = Some(&local_signal);
    let request_options = provider_context.and_then(|(_, options)| options);
    let CompactionPreparation {
        first_kept_entry_id,
        messages_to_summarize,
        turn_prefix_messages,
        is_split_turn,
        tokens_before,
        previous_summary,
        retained_state_anchor,
        file_ops,
        settings,
        task_state,
        typed_state,
    } = preparation;
    let task_state_block = task_state
        .as_ref()
        .map(render_ledger)
        .filter(|block| !block.trim().is_empty());
    let mut native_compaction_unsupported = false;
    if let Some((context, options)) = provider_context {
        if supports_compaction(model) {
            let native_phase = metrics.phase(PerformanceMetricOperation::CompactionNative);
            let model_for_call = model.clone();
            let context = context.clone();
            let options = options.cloned();
            let api_key = api_key.to_string();
            let custom_instructions = custom_instructions.map(str::to_string);
            let signal_for_call = signal.cloned();
            let attempt = Arc::new(move || {
                let model = model_for_call.clone();
                let context = context.clone();
                let options = options.clone();
                let api_key = api_key.clone();
                let custom_instructions = custom_instructions.clone();
                let signal = signal_for_call.clone();
                Box::pin(async move {
                    let mut merged = options.unwrap_or_default();
                    merged.simple.stream.api_key = Some(api_key);
                    merged.simple.stream.signal = signal;
                    merged.custom_instructions = custom_instructions;
                    let model_for_request = model.clone();
                    let context_for_request = context.clone();
                    let merged_for_request = merged.clone();
                    let compact_call = move || {
                        let model = model_for_request.clone();
                        let context = context_for_request.clone();
                        let options = merged_for_request.clone();
                        try_compact_simple(&model, &context, Some(&options))
                    };
                    compact_call().await.map_err(|error| ProviderRequestError {
                        message: error.message,
                        status: (error.status != 0).then_some(error.status),
                        retry_after_ms: error.retry_after_ms,
                        is_type_error: error.name == "TypeError",
                    })
                })
                    as pi_ai::types::BoxFuture<
                        Result<
                            Option<pi_ai::compaction::ProviderCompactionResult>,
                            ProviderRequestError,
                        >,
                    >
            });
            // `attempt()` already resolves to `ProviderRequestError`, so the
            // closure only has to pin the boxed future at that type.
            let request = || -> pi_ai::types::BoxFuture<
                Result<
                    Option<pi_ai::compaction::ProviderCompactionResult>,
                    ProviderRequestError,
                >,
            > {
                let attempt = attempt.clone();
                Box::pin(async move { attempt().await })
            };
            let remote_result = request_with_provider_retry(&request, retry, signal).await;
            native_phase.finish(match &remote_result {
                _ if local_signal.is_cancelled() => PerformanceMetricOutcome::Cancelled,
                Ok(Some(remote)) if !is_compaction_checkpoint(&serde_json::to_value(&remote.checkpoint).unwrap_or(Value::Null))
                    || !compaction_matches_model(&remote.checkpoint, model) => PerformanceMetricOutcome::Failure,
                Ok(Some(_)) => PerformanceMetricOutcome::Success,
                Ok(None) => PerformanceMetricOutcome::Unavailable,
                Err(_) => PerformanceMetricOutcome::Failure,
            });
            if local_signal.is_cancelled() {
                return Err(abort_error());
            }
            let remote = remote_result.map_err(|error| error.message)?;
            if let Some(remote) = remote {
                if signal.map(|signal| signal.is_cancelled()).unwrap_or(false) {
                    return Err(abort_error());
                }
                if !is_compaction_checkpoint(
                    &serde_json::to_value(&remote.checkpoint).unwrap_or(Value::Null),
                ) || !compaction_matches_model(&remote.checkpoint, model)
                {
                    return Err(
                        "Provider compaction returned an incompatible checkpoint".to_string()
                    );
                }
                let (read_files, modified_files) = compute_file_lists(file_ops);
                return Ok(CompactionResult {
                    summary: "Conversation compacted on the server. The original transcript remains available in session history.".to_string(),
                    first_kept_entry_id: first_kept_entry_id.clone(),
                    tokens_before: *tokens_before,
                    usage: remote.usage,
                    details: Some(CompactionDetails {
                        read_files,
                        modified_files,
                        provider_checkpoint: Some(remote.checkpoint),
                        deadline_fallback: None,
                        // The native summary replaces prose only. Carry the same
                        // merged v1 ledger as the text and deadline-fallback paths
                        // so the next preparation can merge old and new constraints.
                        task_state: task_state.clone(),
                        // D28: the server-side summary replaces only the
                        // conversation text. The typed ledger this episode
                        // merged (the previous durable chain plus the
                        // leaving window) persists unchanged so the durable
                        // chain survives the native boundary. No
                        // model-written summary was produced locally, so
                        // there is nothing to verify: the same carry-through
                        // semantics as the deadline fallback in
                        // `deadline_truncation_result`.
                        typed_state: typed_state.clone(),
                        // D32 (Option A): a ledger salvaged from a malformed
                        // prior `details.typedState` must not lose its D26
                        // diagnostics at the native boundary, so the
                        // salvage rider is surfaced through the same
                        // `details.typedVerification.malformedPriorLedger`
                        // channel the text-summarizer path uses. The record
                        // exists only to carry that diagnostic: the
                        // server-side summary is never verifier-checked, so
                        // `passed` is true and every finding count is zero,
                        // mirroring the deadline fallback's carry-through
                        // semantics above.
                        typed_verification: typed_state
                            .as_ref()
                            .and_then(|state| state.salvage.clone())
                            .map(|malformed_prior_ledger| TypedVerificationRecord {
                                passed: true,
                                repaired: false,
                                missing: 0,
                                mis_superseded: 0,
                                unresolved_refs: 0,
                                fabricated: 0,
                                malformed_prior_ledger: Some(malformed_prior_ledger),
                            }),
                    }),
                });
            }
            native_compaction_unsupported = is_staged_azure_native_compaction_model(model);
        }
    }
    let text_instructions = with_retained_state(custom_instructions, retained_state_anchor.as_deref());
    let custom_instructions = Some(text_instructions.as_str());
    // `settings.summaryUpdatePolicy ?? SUMMARY_UPDATE_POLICY_OFF` is read once per
    // summarisation call; `generateSummary` takes it by reference.
    let summary_update_policy = settings
        .summary_update_policy
        .clone()
        .unwrap_or_else(|| SUMMARY_UPDATE_POLICY_OFF.to_string());
    // B2/B3: prompt variant and output budget for the text-summary calls.
    let prompt_version = settings
        .prompt
        .clone()
        .unwrap_or_else(|| COMPACTION_PROMPT_LEGACY.to_string());
    let summary_budget_mode = settings
        .summary_budget_mode
        .clone()
        .unwrap_or_else(|| SUMMARY_BUDGET_MODE_LEGACY.to_string());
    let summary_budget_tokens =
        summary_output_budget(settings.reserve_tokens, &summary_budget_mode, *tokens_before);
    // W15: budget the typed hot block from the summarizer's own output budget
    // (see `typed_hot_state_budget_tokens`). An unsafe allocation stops the
    // episode before any model call: mandatory material that cannot fit is
    // surfaced through the same failure channel as an unusable summary, never
    // silently truncated. The rendered block is the budgeted allocation, so
    // the model only ever sees material the allocator could fit.
    let typed_allocation = typed_state
        .as_ref()
        .map(|state| allocate(state, typed_hot_state_budget_tokens(summary_budget_tokens)));
    if let Some(allocation) = &typed_allocation {
        if let Some(unsafe_) = &allocation.unsafe_compaction {
            return Err(typed_allocation_failure(unsafe_, allocation.budget_tokens));
        }
    }
    let typed_state_block = typed_allocation
        .as_ref()
        .map(render_allocation)
        .filter(|block| !block.trim().is_empty());
    // The mode selects the block and its copy instruction; the modes are
    // mutually exclusive, so at most one block is present.
    let protected_state: Option<(&str, &'static str)> = task_state_block
        .as_deref()
        .map(|block| (block, LEDGER_INSTRUCTION))
        .or_else(|| {
            typed_state_block
                .as_deref()
                .map(|block| (block, TYPED_STATE_INSTRUCTION))
        });
    // B1: text-summary model override. Native compaction above always uses the
    // session model; only the summarizer calls route to the override.
    let (text_model, text_api_key) = match summary_model {
        Some((model, api_key)) => (model.clone(), api_key.to_string()),
        None => (model.clone(), api_key.to_string()),
    };
    // A7: hard deadline for the model-driven summary phase. `0` disables.
    // The native provider path keeps its own bounded retry policy; the
    // deadline bounds the dominant cost (evidence: duration correlates with
    // output tokens, r=0.85; p90 pause 369s, max 1,194s).
    let deadline = if settings.deadline_ms.is_finite() && settings.deadline_ms > 0.0 {
        Some(std::time::Duration::from_millis(settings.deadline_ms as u64))
    } else {
        None
    };
    // A child token cancels the in-flight summary calls when the deadline
    // fires; it still cancels together with the episode's own signal.
    let summary_signal = local_signal.child_token();
    let text_summary_phase = async {
        let mut slices: Vec<SummarySlice> = Vec::new();
        let summary: String;

        if *is_split_turn && !turn_prefix_messages.is_empty() {
            // Split turns make two wire calls with different bodies; each needs its own identity.
            let history_future = async {
                if !messages_to_summarize.is_empty() || previous_summary.is_some() {
                    generate_summary_with_options(
                        messages_to_summarize,
                        &text_model,
                        settings.reserve_tokens,
                        &text_api_key,
                        Some(&summary_signal),
                        custom_instructions,
                        previous_summary.as_deref(),
                        thinking_level,
                        retry,
                        summary_call.clone(),
                        &summary_update_policy,
                        request_options,
                        metrics,
                        &prompt_version,
                        summary_budget_tokens,
                        protected_state,
                    )
                    .await
                } else {
                    Ok(SummarySlice {
                        summary: "No prior history.".to_string(),
                        usage: None,
                    })
                }
            };
            let prefix_future = generate_turn_prefix_summary(
                turn_prefix_messages,
                &text_model,
                settings.reserve_tokens,
                &text_api_key,
                Some(&summary_signal),
                thinking_level,
                retry,
                summary_call.clone(),
                request_options,
                metrics,
                retained_state_anchor.as_deref(),
            );
            let (history_result, turn_prefix_result) =
                tokio::try_join!(history_future, prefix_future)?;
            slices.push(history_result.clone());
            slices.push(turn_prefix_result.clone());
            summary = format!(
                "{}\n\n---\n\n**Turn Context (split turn):**\n\n{}",
                history_result.summary, turn_prefix_result.summary
            );
        } else {
            let result = generate_summary_with_options(
                messages_to_summarize,
                &text_model,
                settings.reserve_tokens,
                &text_api_key,
                Some(&summary_signal),
                custom_instructions,
                previous_summary.as_deref(),
                thinking_level,
                retry,
                summary_call,
                &summary_update_policy,
                request_options,
                metrics,
                &prompt_version,
                summary_budget_tokens,
                protected_state,
            )
            .await?;
            summary = result.summary.clone();
            slices.push(result);
        }
        Ok::<_, String>((slices, summary))
    };
    let (mut slices, mut summary) = match deadline {
        None => text_summary_phase.await?,
        Some(deadline) => {
            let deadline_signal = summary_signal.clone();
            tokio::select! {
                biased;
                _ = tokio::time::sleep(deadline) => {
                    // A7: keep-recent-tail truncation instead of an unbounded
                    // summary attempt. Cancel detached provider workers first.
                    deadline_signal.cancel();
                    return Ok(deadline_truncation_result(preparation, settings.deadline_ms));
                }
                outcome = text_summary_phase => outcome?,
            }
        }
    };
    // W15: verify the model-written conversation summary against the typed
    // ledger before anything is persisted. `slices[0]` is the conversation
    // summary in both the plain and the split-turn shapes (the protected
    // block is only ever attached to that call). A failure whose findings
    // are only missing required items or unbacked "verified" claims gets
    // one bounded, deterministic repair: the missing protected lines are
    // appended verbatim to their matching summary sections, and an unbacked
    // "verified" claim is downgraded to an explicit unverified annotation
    // (D34), with no model call, and the amended text is re-verified. Any
    // other failure, or a repair that still fails, is a summary-validation
    // failure and surfaces through the same channel.
    let mut typed_verification: Option<TypedVerificationRecord> = None;
    if let Some(state) = &typed_state {
        let artifact = slices
            .first()
            .map(|slice| slice.summary.clone())
            .unwrap_or_else(|| summary.clone());
        let mut verification = verify(&artifact, state);
        let mut repaired = false;
        let mut repaired_text = artifact.clone();
        if !verification.passed
            && verification.mis_superseded.is_empty()
            && verification.unresolved_refs.is_empty()
        {
            // D34: the bounded repair covers unbacked "verified" claims too.
            // A routine lossy handoff still quotes a rendered line whose
            // record retired at the step boundary (the previous summary's
            // decayed head carries it); the strict vouching rule (D31)
            // correctly refuses the retired id, so the claim is downgraded
            // to an explicit unverified annotation instead of failing the
            // episode. Missing protected items are still appended back.
            // Both repairs are deterministic, with no model call; the
            // amended text is re-verified.
            let mut amended = artifact.clone();
            if !verification.fabricated.is_empty() {
                amended = annotate_unbacked_verified_claims(&amended, state);
            }
            if !verification.missing.is_empty() {
                amended = append_missing_protected_items(&amended, state, &verification.missing);
            }
            repaired_text = amended;
            verification = verify(&repaired_text, state);
            repaired = true;
        }
        if !verification.passed {
            return Err(typed_verification_failure(&verification));
        }
        if repaired {
            if let Some(slice) = slices.first_mut() {
                slice.summary = repaired_text.clone();
            }
            if *is_split_turn {
                let prefix = slices
                    .get(1)
                    .map(|slice| slice.summary.clone())
                    .unwrap_or_default();
                summary = format!(
                    "{}\n\n---\n\n**Turn Context (split turn):**\n\n{}",
                    repaired_text, prefix
                );
            } else {
                summary = repaired_text;
            }
        }
        typed_verification = Some(TypedVerificationRecord {
            passed: true,
            repaired,
            missing: verification.missing.len(),
            mis_superseded: verification.mis_superseded.len(),
            unresolved_refs: verification.unresolved_refs.len(),
            fabricated: verification.fabricated.len(),
            malformed_prior_ledger: state.salvage.clone(),
        });
    }
    let (read_files, modified_files) = compute_file_lists(file_ops);
    let mut summary = summary + &format_file_operations(&read_files, &modified_files);
    if native_compaction_unsupported {
        summary += "\n\n**Compaction fallback:** The staged Azure Astra native compaction endpoint returned an explicit unsupported response, so this checkpoint was created with the selected model's ordinary text summarizer. Authentication, rate-limit, timeout, cancellation, request-size, and malformed-checkpoint failures do not use this fallback. No provider checkpoint was committed.";
    }

    if first_kept_entry_id.is_empty() {
        return Err("First kept entry has no UUID - session may need migration".to_string());
    }

    let mut usage: Option<Usage> = None;
    for slice in &slices {
        let Some(slice_usage) = &slice.usage else {
            continue;
        };
        let total = usage.get_or_insert_with(empty_usage);
        add_assistant_usage(total, slice_usage);
    }
    Ok(CompactionResult {
        summary,
        first_kept_entry_id: first_kept_entry_id.clone(),
        tokens_before: *tokens_before,
        details: Some(CompactionDetails {
            read_files,
            modified_files,
            provider_checkpoint: None,
            deadline_fallback: None,
            task_state: task_state.clone(),
            typed_state: typed_state.clone(),
            typed_verification,
        }),
        usage,
    })
}

/// A7: keep-recent-tail truncation fallback for an episode whose
/// model-driven summary phase exceeded the configured deadline. No further
/// model calls are made: the retained tail (already selected by the cut
/// point) stays in the live context and the summarized region is replaced by
/// this marker, plus the file inventory extracted from the dropped region.
fn deadline_truncation_result(
    preparation: &CompactionPreparation,
    deadline_ms: f64,
) -> CompactionResult {
    let (read_files, modified_files) = compute_file_lists(&preparation.file_ops);
    let summary = format!(
        "## Goal\nCompaction deadline fallback: the model-generated summary did not complete within the configured compaction deadline ({deadline_ms:.0} ms), so the conversation was truncated to the retained recent tail.\n\n## Constraints & Preferences\n- See the retained recent tail below the compaction boundary; the session transcript keeps the full record.\n\n## Progress\n### Done\n- [x] History before the compaction boundary was dropped after the deadline elapsed.\n\n### In Progress\n- [ ] Continue the work from the retained recent tail.\n\n### Blocked\n- Compaction summary generation exceeded the deadline; re-run compaction when the summarizer is available.\n\n## Key Decisions\n- **Keep-recent-tail truncation**: applied instead of a model summary once the deadline elapsed.\n\n## Next Steps\n1. Continue the work from the retained recent tail.\n2. Consult the session transcript file for the full record of the dropped region.\n\n## Critical Context\n- Older history was truncated without a model summary.\n- The file inventory below lists the files touched in the dropped region."
    );
    let mut summary =
        summary + &format_file_operations(&read_files, &modified_files);
    if preparation.is_split_turn && !preparation.turn_prefix_messages.is_empty() {
        summary += "\n\n**Turn note:** the cut split a turn; its prefix was part of the truncated region.";
    }
    CompactionResult {
        summary,
        first_kept_entry_id: preparation.first_kept_entry_id.clone(),
        tokens_before: preparation.tokens_before,
        details: Some(CompactionDetails {
            read_files,
            modified_files,
            provider_checkpoint: None,
            deadline_fallback: Some(true),
            task_state: preparation.task_state.clone(),
            // W15: the deadline fallback keeps the ledger (the next cycle
            // merges it), but no summary was produced to verify.
            typed_state: preparation.typed_state.clone(),
            typed_verification: None,
        }),
        usage: None,
    }
}

fn provider_request_error(error: String) -> ProviderRequestError {
    ProviderRequestError {
        message: error,
        ..Default::default()
    }
}

/// Generate a summary for a turn prefix (when splitting a turn).
#[allow(clippy::too_many_arguments)]
async fn generate_turn_prefix_summary(
    messages: &[AgentMessage],
    model: &Model,
    reserve_tokens: f64,
    api_key: &str,
    signal: Option<&tokio_util::sync::CancellationToken>,
    thinking_level: Option<&ThinkingLevel>,
    retry: Option<&ProviderRetryPolicy>,
    summary_call: SummaryCallRunner,
    request_options: Option<&CompactionOptions>,
    metrics: &CompactionMetrics,
    retained_state_anchor: Option<&str>,
) -> Result<SummarySlice, String> {
    let instructions = |_: Option<&str>| with_retained_state(Some(TURN_PREFIX_SUMMARIZATION_PROMPT), retained_state_anchor);
    generate_bounded_summary(
        messages,
        model,
        (0.5 * reserve_tokens).floor(),
        api_key,
        signal,
        thinking_level,
        retry,
        summary_call,
        &instructions,
        None,
        SummaryFormat::TurnPrefix,
        request_options,
        metrics,
    )
    .await
}

#[cfg(test)]
mod a7_backoff_state_machine_tests {
    use super::*;

    fn explicit_config() -> CompactionRetryConfig {
        // Explicit values so the environment cannot skew the machine under test.
        CompactionRetryConfig {
            initial_delay_ms: 30_000,
            max_delay_ms: 300_000,
            max_consecutive_failures: 3,
            cooldown_ms: 600_000,
            filtered_initial_delay_ms: 60_000,
            filtered_max_delay_ms: 1_800_000,
        }
    }

    #[test]
    fn default_config_matches_the_a7_specified_ladder() {
        let config = CompactionRetryConfig::default();
        assert_eq!(config.initial_delay_ms, 30_000);
        assert_eq!(config.max_delay_ms, 300_000);
        assert_eq!(config.max_consecutive_failures, 3);
        assert_eq!(config.cooldown_ms, 600_000);
        assert_eq!(config.filtered_initial_delay_ms, 60_000);
        assert_eq!(config.filtered_max_delay_ms, 1_800_000);
        let delay = |kind, count| config.retry_delay(kind, count);
        // Exponential ladder between retries: 30s -> 2min, capped at 5min.
        assert_eq!(delay(SummaryFailureKind::Other, 1), std::time::Duration::from_millis(30_000));
        assert_eq!(delay(SummaryFailureKind::Other, 2), std::time::Duration::from_millis(120_000));
        assert_eq!(delay(SummaryFailureKind::Other, 3), std::time::Duration::from_millis(600_000));
        assert_eq!(delay(SummaryFailureKind::Other, u32::MAX), std::time::Duration::from_millis(600_000));
        // Filtered/refused failures keep the slower bounded ladder; the
        // cooldown never falls below that ladder's 30-minute cap.
        assert_eq!(delay(SummaryFailureKind::FilteredOrRefused, 1), std::time::Duration::from_millis(60_000));
        assert_eq!(delay(SummaryFailureKind::FilteredOrRefused, 2), std::time::Duration::from_millis(240_000));
        assert_eq!(delay(SummaryFailureKind::FilteredOrRefused, 3), std::time::Duration::from_millis(1_800_000));
        // The 5-minute ladder cap shows between rungs when the failure cap is wider.
        let wider = CompactionRetryConfig { max_consecutive_failures: 5, ..config.clone() };
        assert_eq!(wider.retry_delay(SummaryFailureKind::Other, 3), std::time::Duration::from_millis(300_000));
        assert_eq!(wider.retry_delay(SummaryFailureKind::Other, 4), std::time::Duration::from_millis(300_000));
        assert_eq!(wider.retry_delay(SummaryFailureKind::Other, 5), std::time::Duration::from_millis(600_000));
        // Zero failures means no wait.
        assert_eq!(config.retry_delay(SummaryFailureKind::Other, 0), std::time::Duration::from_millis(30_000));
    }

    #[test]
    fn state_machine_caps_the_streak_and_reopens_after_the_cooldown() {
        let mut backoff = CompactionRetryBackoff::new(explicit_config());
        let now = std::time::Instant::now();
        assert_eq!(backoff.cooldown_remaining(now), None);
        assert!(!backoff.in_cooldown(now));

        // Three consecutive failures: the streak caps at max_consecutive_failures.
        let armed = backoff.record_failure(SummaryFailureKind::Other, now);
        assert_eq!(armed, std::time::Duration::from_millis(30_000));
        assert_eq!(backoff.consecutive_failures, 1);
        let armed = backoff.record_failure(SummaryFailureKind::Other, now);
        assert_eq!(armed, std::time::Duration::from_millis(120_000));
        let armed = backoff.record_failure(SummaryFailureKind::Other, now);
        assert_eq!(armed, std::time::Duration::from_millis(600_000));
        for _ in 0..4 {
            backoff.record_failure(SummaryFailureKind::Other, now);
        }
        assert_eq!(backoff.consecutive_failures, 3, "the streak stops growing at the cap");

        // Inside the cooldown the gate holds; just past it, it reopens.
        assert_eq!(
            backoff.cooldown_remaining(now + std::time::Duration::from_millis(599_999)),
            Some(std::time::Duration::from_millis(1)),
            "a capped failure streak is cooling down"
        );
        assert_eq!(
            backoff.cooldown_remaining(now + std::time::Duration::from_millis(600_000)),
            None,
            "the gate reopens after the cooldown"
        );

        // A success resets the streak entirely.
        backoff.record_failure(SummaryFailureKind::Other, now);
        backoff.record_success();
        assert_eq!(backoff.consecutive_failures, 0);
        assert_eq!(backoff.cooldown_remaining(now), None);
    }

    #[test]
    fn state_machine_switches_ladders_with_the_failure_kind() {
        let mut backoff = CompactionRetryBackoff::new(explicit_config());
        let now = std::time::Instant::now();
        backoff.record_failure(SummaryFailureKind::FilteredOrRefused, now);
        assert_eq!(
            backoff.pending_delay(),
            std::time::Duration::from_millis(60_000),
            "the pending cooldown mirrors the failure that must be recovered from"
        );
        backoff.record_failure(SummaryFailureKind::Other, now);
        assert_eq!(
            backoff.pending_delay(),
            std::time::Duration::from_millis(120_000),
            "the ladder follows the most recent failure kind"
        );
    }

    #[test]
    fn deadline_resolution_honors_setting_env_and_zero_disable() {
        // The default is the 5-minute episode deadline.
        assert_eq!(
            resolve_compaction_deadline_ms(None, Some("")),
            DEFAULT_COMPACTION_DEADLINE_MS
        );
        // An explicit setting wins over the environment.
        assert_eq!(resolve_compaction_deadline_ms(Some(123_456.0), None), 123_456.0);
        assert_eq!(
            resolve_compaction_deadline_ms(Some(123_456.0), Some("999999")),
            123_456.0
        );
        // Zero disables the deadline; negatives fall through to the default.
        assert_eq!(resolve_compaction_deadline_ms(Some(0.0), None), 0.0);
        assert_eq!(
            resolve_compaction_deadline_ms(Some(-1.0), None),
            DEFAULT_COMPACTION_DEADLINE_MS
        );
    }
}

#[cfg(test)]
mod b_fix_flag_tests {
    use super::*;

    #[test]
    fn prompt_version_defaults_to_legacy_and_reads_setting_and_env() {
        assert_eq!(
            resolve_compaction_prompt_version(None, None),
            COMPACTION_PROMPT_LEGACY
        );
        assert_eq!(
            resolve_compaction_prompt_version(Some("v2"), None),
            COMPACTION_PROMPT_V2
        );
        assert_eq!(
            resolve_compaction_prompt_version(Some("legacy"), None),
            COMPACTION_PROMPT_LEGACY
        );
        assert_eq!(
            resolve_compaction_prompt_version(None, Some("v2")),
            COMPACTION_PROMPT_V2
        );
        // Unknown values fall back to legacy, never to an undefined variant.
        assert_eq!(
            resolve_compaction_prompt_version(Some("v3"), Some("v2")),
            COMPACTION_PROMPT_LEGACY
        );
    }

    #[test]
    fn v2_prompts_drop_the_pathological_instructions_and_state_the_budget() {
        let legacy = build_summarization_prompt(
            None,
            Some("previous"),
            &CONSOLIDATE_REPEATED_SUMMARY_POLICY.to_string(),
            &COMPACTION_PROMPT_LEGACY.to_string(),
            Some(13_107.0),
        );
        assert!(legacy.contains("Do not apply a character/token cap, tail truncation, or arbitrary deletion to make it short."));
        assert!(legacy.contains("Never omit a unique required fact."));
        assert!(!legacy.contains("Summary output budget"));

        let v2 = build_summarization_prompt(
            None,
            Some("previous"),
            &CONSOLIDATE_REPEATED_SUMMARY_POLICY.to_string(),
            &COMPACTION_PROMPT_V2.to_string(),
            Some(13_107.0),
        );
        assert!(!v2.contains("Do not apply a character/token cap, tail truncation, or arbitrary deletion to make it short."));
        assert!(!v2.contains("Never omit a unique required fact."));
        assert!(v2.contains("Summary output budget: stay within 13107 tokens."));
        // B2 contract: preserve exact anchors, consolidate repetition, stay
        // within the stated budget, and keep the structured format identical.
        assert!(v2.contains("Preserve exact anchors"));
        assert!(v2.contains("Consolidate repetition"));
        assert!(v2.contains("Stay within the stated summary budget"));
        for section in [
            "## Goal",
            "## Constraints & Preferences",
            "## Progress",
            "## Key Decisions",
            "## Next Steps",
            "## Critical Context",
        ] {
            assert!(v2.contains(section), "v2 keeps the {section} heading");
        }
        // The first-compaction and plain-update variants exist too, so the
        // flag is meaningful in every policy configuration.
        let first_v2 = build_summarization_prompt(
            None,
            None,
            &SUMMARY_UPDATE_POLICY_OFF.to_string(),
            &COMPACTION_PROMPT_V2.to_string(),
            Some(8000.0),
        );
        assert!(first_v2.contains("Stay within the stated summary budget."));
        assert!(first_v2.contains("Summary output budget: stay within 8000 tokens."));
        let update_v2 = build_summarization_prompt(
            None,
            Some("previous"),
            &SUMMARY_UPDATE_POLICY_OFF.to_string(),
            &COMPACTION_PROMPT_V2.to_string(),
            Some(8000.0),
        );
        assert!(update_v2.contains("PRESERVE exact anchors"));
    }

    #[test]
    fn budget_mode_resolves_and_scales() {
        assert_eq!(
            resolve_summary_budget_mode(None, None),
            SUMMARY_BUDGET_MODE_LEGACY
        );
        assert_eq!(
            resolve_summary_budget_mode(Some("scaled"), None),
            SUMMARY_BUDGET_MODE_SCALED
        );
        assert_eq!(
            resolve_summary_budget_mode(None, Some("scaled")),
            SUMMARY_BUDGET_MODE_SCALED
        );
        assert_eq!(
            resolve_summary_budget_mode(Some("bogus"), Some("scaled")),
            SUMMARY_BUDGET_MODE_LEGACY
        );
        // Legacy keeps the flat 0.8 * reserve budget.
        assert_eq!(
            summary_output_budget(16_384.0, &SUMMARY_BUDGET_MODE_LEGACY.to_string(), 250_905.0),
            13_107.0
        );
        // Scaled clamps to [2000, 8000] around compacted_input_tokens / 40.
        let scaled = |tokens| {
            summary_output_budget(16_384.0, &SUMMARY_BUDGET_MODE_SCALED.to_string(), tokens)
        };
        assert_eq!(scaled(250_905.0), 6_272.0);
        assert_eq!(scaled(40_000.0), 2_000.0);
        assert_eq!(scaled(20_000.0), 2_000.0);
        assert_eq!(scaled(400_000.0), 8_000.0);
        assert_eq!(scaled(0.0), 2_000.0);
        assert_eq!(scaled(f64::NAN), 2_000.0);
    }

    #[test]
    fn trigger_threshold_replaces_the_reserve_boundary_but_keeps_the_cap() {
        let mut settings = default_compaction_settings();
        settings.enabled = true;
        settings.reserve_tokens = 16_384.0;
        // Default: no threshold, current behavior (min(cap, window - reserve)).
        assert!(should_compact(250_000.0, 1_050_000.0, &settings));
        assert!(!should_compact(249_999.0, 1_050_000.0, &settings));
        // An explicit 0.5 threshold on a 400k window triggers at half the
        // window (200k is below the 250k hard cap, so the threshold rules).
        settings.trigger_threshold = Some(0.5);
        assert!(should_compact(200_000.0, 400_000.0, &settings));
        assert!(!should_compact(199_999.0, 400_000.0, &settings));
        // The hard cap still applies: 0.9 of a 1.05M window would be 945k, but
        // the 250k cap keeps the summarizer's input bounded.
        settings.trigger_threshold = Some(0.9);
        assert!(should_compact(250_000.0, 1_050_000.0, &settings));
        assert!(!should_compact(249_999.0, 1_050_000.0, &settings));
        // Out-of-range thresholds are ignored (current behavior).
        settings.trigger_threshold = Some(1.5);
        assert!(should_compact(250_000.0, 1_050_000.0, &settings));
        assert!(!should_compact(249_999.0, 1_050_000.0, &settings));
    }
}

#[cfg(test)]
mod summary_retry_safety_tests {
    use super::*;
    use pi_ai::types::ContentBlock;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[tokio::test]
    async fn safety_filtered_summary_is_not_retried() {
        let attempts = AtomicUsize::new(0);
        let call = || -> pi_ai::types::BoxFuture<Result<AssistantMessage, String>> {
            attempts.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Ok(AssistantMessage {
                stop_reason: "error".into(), error_message: Some("Provider safety filter".into()),
                diagnostics: Some(vec![pi_ai::utils::diagnostics::AssistantMessageDiagnostic {
                    type_: "provider_stream_failure".into(), timestamp: 0, error: None,
                    details: Some(serde_json::json!({"kind":"safety"}).as_object().unwrap().clone()),
                }]), ..Default::default()
            }) })
        };
        let policy = ProviderRetryPolicy { base_delay_ms: 0.0, ..DEFAULT_PROVIDER_RETRY_POLICY };
        let result = complete_with_provider_retry(&call, Some(&policy), None).await.unwrap();
        assert_eq!(attempts.load(Ordering::SeqCst), 1);
        assert_eq!(result.error_message.as_deref(), Some("Provider safety filter"));
    }

    #[test]
    fn reasoning_summary_budget_preserves_effort_and_all_caps() {
        let mut model = Model::new("fixture", "fixture", "openai-responses", "fixture", "https://fixture.invalid");
        model.reasoning = true;
        model.context_window = 1_000_000.0;
        model.max_tokens = 131_072.0;
        for api in ["openai-responses", "azure-openai-responses", "openai-completions"] {
            model.api = api.to_string();
            assert_eq!(summary_output_budgets(&model, 13_107.0, Some(&ThinkingLevel::Xhigh), None).unwrap(), (29_491.0, 58_982.0));
            assert_eq!(summary_output_budgets(&model, 13_107.0, Some(&ThinkingLevel::Off), None).unwrap(), (13_107.0, 26_214.0));
        }
        model.api = "openai-codex-responses".into();
        assert_eq!(summary_output_budgets(&model, 13_107.0, Some(&ThinkingLevel::Xhigh), None).unwrap(), (13_107.0, 13_107.0));
        model.api = "anthropic-messages".into();
        assert_eq!(summary_output_budgets(&model, 13_107.0, Some(&ThinkingLevel::Xhigh), None).unwrap().0, 13_107.0);
        model.api = "openai-responses".into();
        model.max_tokens = 16_000.0;
        assert_eq!(summary_output_budgets(&model, 13_107.0, Some(&ThinkingLevel::High), None).unwrap(), (16_000.0, 16_000.0));
        model.max_tokens = 131_072.0;
        model.max_input_tokens = Some(40_000.0);
        assert_eq!(summary_output_budgets(&model, 13_107.0, Some(&ThinkingLevel::High), None).unwrap(), (10_000.0, 10_000.0));
        model.max_input_tokens = None;
        let mut options = CompactionOptions::default();
        options.simple.thinking_budgets = Some(pi_ai::types::ThinkingBudgets { high: Some(100_000.0), ..Default::default() });
        assert_eq!(summary_output_budgets(&model, 13_107.0, Some(&ThinkingLevel::High), Some(&options)).unwrap(), (65_536.0, 65_536.0));
    }

    #[test]
    fn completions_reasoning_models_get_thinking_headroom_for_summaries() {
        // Incident 2026-10-09 shape: GLM-5.3 (openai-completions on an SGLang
        // server) burned the entire 13,107-token summary budget on reasoning
        // and produced zero summary text; the retry at 26,214 did the same.
        // Completions-family reasoning models need the same headroom that
        // openai-responses already receives.
        let mut model = Model::new("glm-5.3", "GLM-5.3", "openai-completions", "dgx-glm53", "https://fixture.invalid");
        model.reasoning = true;
        model.context_window = 1_048_576.0;
        model.max_tokens = 262_144.0;
        assert_eq!(summary_output_budgets(&model, 13_107.0, Some(&ThinkingLevel::Max), None).unwrap(), (29_491.0, 58_982.0));
        assert_eq!(summary_output_budgets(&model, 8_192.0, Some(&ThinkingLevel::Max), None).unwrap(), (24_576.0, 49_152.0));
        assert_eq!(summary_output_budgets(&model, 13_107.0, None, None).unwrap(), (21_299.0, 42_598.0));
        assert_eq!(summary_output_budgets(&model, 13_107.0, Some(&ThinkingLevel::Off), None).unwrap(), (13_107.0, 26_214.0));
        // Non-reasoning completions models keep the historical flat budget.
        model.reasoning = false;
        assert_eq!(summary_output_budgets(&model, 13_107.0, Some(&ThinkingLevel::Max), None).unwrap(), (13_107.0, 26_214.0));
    }

    #[test]
    fn incomplete_summary_terminal_reports_the_actual_stop_reason_and_provider_status() {
        let mut incomplete = AssistantMessage::default();
        incomplete.stop_reason = "length".into();
        incomplete.stop_reason_raw = Some("other".into());
        let error = validate_summary(&incomplete, "text", SummaryFormat::Conversation).unwrap_err();
        assert!(error.contains("unusable handoff"), "{error}");
        assert!(
            error.contains(
                "response did not complete (stop_reason=length, provider_status=other)"
            ),
            "{error}"
        );
        assert!(error.contains("existing conversation preserved"), "{error}");

        // A terminal without a provider status still names its stop reason.
        incomplete.stop_reason_raw = None;
        let error = validate_summary(&incomplete, "text", SummaryFormat::Conversation).unwrap_err();
        assert!(
            error.contains("response did not complete (stop_reason=length)"),
            "{error}"
        );

        // A tool-call terminal is reported as such, not as a transport failure.
        let mut tool_call = AssistantMessage::default();
        tool_call.stop_reason = "toolUse".into();
        let error = validate_summary(&tool_call, "text", SummaryFormat::Conversation).unwrap_err();
        assert!(
            error.contains("response did not complete (stop_reason=toolUse)"),
            "{error}"
        );

        // A confirmed output-token exhaustion keeps the dedicated retry above;
        // validate only reports the terminal here.
        incomplete.stop_reason_raw = Some("max_output_tokens".into());
        let error = validate_summary(&incomplete, "text", SummaryFormat::Conversation).unwrap_err();
        assert!(
            error.contains(
                "response did not complete (stop_reason=length, provider_status=max_output_tokens)"
            ),
            "{error}"
        );
    }

    #[test]
    fn adaptive_summary_budget_covers_split_prefix_and_always_on_thinking() {
        let mut model = Model::new("claude-opus-5-5", "Opus", "anthropic-messages", "fixture", "http://localhost");
        model.context_window = 1_000_000.0;
        model.max_tokens = 128_000.0;
        model.reasoning = true;
        assert_eq!(summary_output_budgets(&model, 8192.0, Some(&ThinkingLevel::Max), None).unwrap(), (24576.0,49152.0));
        assert_eq!(summary_output_budgets(&model, 8192.0, Some(&ThinkingLevel::Off), None).unwrap(), (16384.0,32768.0));
        model.id = "claude-sonnet-5".into();
        assert_eq!(summary_output_budgets(&model, 8192.0, Some(&ThinkingLevel::Off), None).unwrap(), (8192.0,16384.0));
        model.max_tokens = 10_000.0;
        assert_eq!(summary_output_budgets(&model, 8192.0, Some(&ThinkingLevel::Max), None).unwrap(), (10000.0,10000.0));
    }

    #[test]
    fn an_unknown_terminal_is_reported_as_unknown_not_as_a_blank_enum() {
        // Incident 2026-09-19 shape: a summary call truncated at exactly the
        // computed request budget whose terminal carried no usable enum or raw
        // provider value. The diagnostic must name the terminal as unknown
        // instead of rendering a blank stop_reason.
        let mut unknown = AssistantMessage::default();
        unknown.stop_reason = "  ".into();
        let error = validate_summary(&unknown, "text", SummaryFormat::Conversation).unwrap_err();
        assert!(
            error.contains("response did not complete (stop_reason=unknown)"),
            "{error}"
        );
        assert!(error.contains("unusable handoff"), "{error}");
        assert!(error.contains("existing conversation preserved"), "{error}");
    }

    #[tokio::test]
    async fn an_unknown_terminal_is_not_replayed_by_the_provider_retry() {
        // No proven exhaustion signal means the one-shot larger-output retry
        // must not fire: exactly one provider call, then a truthful rejection.
        let attempts = Arc::new(AtomicUsize::new(0));
        let count = attempts.clone();
        let call = move || -> pi_ai::types::BoxFuture<Result<AssistantMessage, String>> {
            count.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Ok(AssistantMessage {
                content: vec![ContentBlock::Text(pi_ai::types::TextContent::new(
                    "summary cut off at the request budget",
                ))],
                stop_reason: String::new(),
                ..Default::default()
            }) })
        };
        let policy = ProviderRetryPolicy { base_delay_ms: 0.0, ..DEFAULT_PROVIDER_RETRY_POLICY };
        let result = complete_with_provider_retry(&call, Some(&policy), None).await.unwrap();
        assert_eq!(attempts.load(Ordering::SeqCst), 1, "an unknown terminal is not a replayable failure");
        let error = validate_summary(&result, "summary cut off at the request budget", SummaryFormat::Conversation).unwrap_err();
        assert!(error.contains("stop_reason=unknown"), "{error}");
    }

    #[tokio::test]
    async fn summary_partial_failure_is_not_replayed_by_the_local_retry_owner() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let count = attempts.clone();
        let call = move || -> pi_ai::types::BoxFuture<Result<AssistantMessage, String>> {
            count.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Ok(AssistantMessage {
                content: vec![ContentBlock::Text(pi_ai::types::TextContent::new("already streamed"))],
                stop_reason: "error".into(), error_message: Some("stream broke".into()),
                ..Default::default()
            }) })
        };
        let policy = ProviderRetryPolicy { base_delay_ms: 0.0, ..DEFAULT_PROVIDER_RETRY_POLICY };
        let result = complete_with_provider_retry(&call, Some(&policy), None).await.unwrap();
        assert_eq!(result.stop_reason, "error");
        assert_eq!(attempts.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_filtered_terminal_is_distinct_from_length_in_the_handoff_error() {
        // Incident 2026-09-24 shape: Azure returned response.incomplete with
        // incomplete_details.reason=content_filter. The handoff error must name
        // the filter, not lead with the generic length enum.
        let mut filtered = AssistantMessage::default();
        filtered.stop_reason = "length".into();
        filtered.stop_reason_raw = Some("content_filter".into());
        let error = validate_summary(&filtered, "text", SummaryFormat::TurnPrefix).unwrap_err();
        assert!(
            error.contains(
                "the provider refused or filtered the summary (provider_status=content_filter)"
            ),
            "{error}"
        );
        assert!(
            !error.contains("stop_reason=length"),
            "a provider filter must not be reported as a length stop: {error}"
        );
        assert!(error.contains("existing conversation preserved"), "{error}");
        // The same terminal without a filter marker keeps the existing
        // stop_reason/provider_status detail.
        let mut incomplete = AssistantMessage::default();
        incomplete.stop_reason = "length".into();
        incomplete.stop_reason_raw = Some("other".into());
        let error = validate_summary(&incomplete, "text", SummaryFormat::TurnPrefix).unwrap_err();
        assert!(
            error.contains("response did not complete (stop_reason=length, provider_status=other)"),
            "{error}"
        );
    }

    #[test]
    fn classification_reads_only_validator_owned_formats() {
        let kind = |error: &str| classify_summary_failure(error);
        // Validator-owned formats.
        assert_eq!(kind("Summarization returned an unusable handoff (the provider refused or filtered the summary (provider_status=content_filter)); existing conversation preserved. Retry compaction or select another summarization model."), SummaryFailureKind::FilteredOrRefused);
        assert_eq!(kind("Summarization returned an unusable handoff (provider refused or filtered the summary); existing conversation preserved. Retry compaction or select another summarization model."), SummaryFailureKind::FilteredOrRefused);
        assert_eq!(kind("Summarization returned an unusable handoff (response did not complete (stop_reason=length, provider_status=max_output_tokens)); existing conversation preserved. Retry compaction or select another summarization model."), SummaryFailureKind::LengthExhausted);
        // Unproven length, other terminals and shape failures stay Other.
        assert_eq!(kind("Summarization returned an unusable handoff (response did not complete (stop_reason=length, provider_status=other)); existing conversation preserved. Retry compaction or select another summarization model."), SummaryFailureKind::Other);
        assert_eq!(kind("Summarization returned an unusable handoff (response did not complete (stop_reason=length)); existing conversation preserved. Retry compaction or select another summarization model."), SummaryFailureKind::Other);
        assert_eq!(kind("Summarization returned an unusable handoff (missing, empty or incomplete handoff sections); existing conversation preserved. Retry compaction or select another summarization model."), SummaryFailureKind::Other);
        // Transport, auth, empty-summary and provider text are never scanned
        // for markers, so they can never be misread as a filter verdict.
        assert_eq!(kind("Summarization failed: Error Code connection_closed: Azure WebSocket connection closed"), SummaryFailureKind::Other);
        assert_eq!(kind("Error Code content_filter: arbitrary provider text"), SummaryFailureKind::Other);
        assert_eq!(kind("provider refused or filtered the summary appears inside a transport error"), SummaryFailureKind::Other);
        assert_eq!(kind("Summarization returned an empty summary"), SummaryFailureKind::Other);
        assert_eq!(kind(""), SummaryFailureKind::Other);
    }

    fn fixture_preparation(split_with_prefix: bool) -> CompactionPreparation {
        let message = |text: &str| {
            AgentMessage::Message(pi_ai::types::Message::User(pi_ai::types::UserMessage::new(
                pi_ai::types::UserContent::Text(text.into()),
                0,
            )))
        };
        CompactionPreparation {
            first_kept_entry_id: "retained-boundary".into(),
            messages_to_summarize: vec![message("history turn")],
            turn_prefix_messages: if split_with_prefix {
                vec![message("turn prefix")]
            } else {
                Vec::new()
            },
            is_split_turn: split_with_prefix,
            tokens_before: 250_905.0,
            retained_state_anchor: None,
            previous_summary: None,
            file_ops: crate::core::compaction::utils::create_file_ops(),
            settings: default_compaction_settings(),
            task_state: None,
            typed_state: None,
        }
    }

    fn register_summary_fixture(name: &'static str, respond: Arc<dyn Fn(bool) -> AssistantMessage + Send + Sync>) -> (Model, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_for_stream = calls.clone();
        pi_ai::api_registry::register_api_provider_simple(
            pi_ai::api_registry::ApiProviderSimple {
                api: name.into(),
                stream: Arc::new(|_, _, _| panic!("unexpected base stream")),
                stream_simple: Arc::new(move |_, context, _| {
                    let is_prefix = serde_json::to_string(context)
                        .unwrap()
                        .contains("turn prefix");
                    calls_for_stream.fetch_add(1, Ordering::SeqCst);
                    let message = respond(is_prefix);
                    let stream = pi_ai::utils::event_stream::AssistantMessageEventStream::new();
                    stream.push(pi_ai::types::AssistantMessageEvent::Done {
                        reason: message.stop_reason.clone(),
                        message,
                    });
                    stream
                }),
                compact: None,
                supports_compaction: None,
            },
            None,
        );
        let mut model = Model::new(name, name, name, "faux", "https://fixture.invalid");
        model.context_window = 1_000_000.0;
        model.max_tokens = 32_000.0;
        (model, calls)
    }

    fn register_native_compaction_fixture(
        name: &'static str,
        compact: pi_ai::types::CompactFunction,
    ) -> (Model, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let native_calls = Arc::new(AtomicUsize::new(0));
        let summary_calls = Arc::new(AtomicUsize::new(0));
        let native_for_call = native_calls.clone();
        let compact = Arc::new(move |model: &Model, context: &Context, options: Option<&CompactionOptions>| {
            native_for_call.fetch_add(1, Ordering::SeqCst);
            compact(model, context, options)
        }) as pi_ai::types::CompactFunction;
        let summary_for_call = summary_calls.clone();
        pi_ai::api_registry::register_api_provider_simple(
            pi_ai::api_registry::ApiProviderSimple {
                api: name.into(),
                stream: Arc::new(|_, _, _| panic!("unexpected base stream")),
                stream_simple: Arc::new(move |_, _, _| {
                    summary_for_call.fetch_add(1, Ordering::SeqCst);
                    let stream = AssistantMessageEventStream::new();
                    let message = AssistantMessage {
                        content: vec![ContentBlock::Text(pi_ai::types::TextContent::new(FIXTURE_HISTORY))],
                        stop_reason: "stop".into(),
                        ..Default::default()
                    };
                    stream.push(pi_ai::types::AssistantMessageEvent::Done {
                        reason: message.stop_reason.clone(), message,
                    });
                    stream
                }),
                compact: Some(compact),
                supports_compaction: Some(Arc::new(|_| true)),
            },
            None,
        );
        let mut model = Model::new(name, name, name, "faux", "https://fixture.invalid");
        model.context_window = 1_000_000.0;
        model.max_tokens = 32_000.0;
        (model, native_calls, summary_calls)
    }

    async fn run_native_compaction_fixture(
        model: &Model,
        retry: &ProviderRetryPolicy,
    ) -> Result<CompactionResult, String> {
        let context = Context::default();
        let metrics = CompactionMetrics::new(None, model);
        compact_with_metrics(
            &fixture_preparation(false), model, "unused", None, None, None, None,
            default_summary_call_runner(None), Some(retry), Some((&context, None)), &metrics,
        ).await
    }

    #[tokio::test]
    async fn native_compaction_typed_failures_never_silently_use_text_summary() {
        for (name, message, status, retry_after_ms, expected_native_calls) in [
            ("native-s1-429-retry-after", "Server compaction failed (HTTP 429)", 429, Some(1500.0), 1),
            ("native-s1-500-retry", "Server compaction failed (HTTP 500)", 500, None, 2),
            ("native-s1-transport", "fixture network transport failed", 0, None, 1),
            ("native-s1-malformed", "fixture malformed successful response", 0, None, 1),
            ("native-s1-decode", "fixture SSE decode failed", 0, None, 1),
        ] {
            let compact: pi_ai::types::CompactFunction = Arc::new(move |_, _, _| {
                let error = pi_ai::compaction::CompactionRequestError::new(
                    message, status, retry_after_ms,
                );
                Box::pin(async move { Err(error) })
            });
            let (model, native_calls, summary_calls) =
                register_native_compaction_fixture(name, compact);
            let retry = ProviderRetryPolicy {
                enabled: true, max_retries: 1, base_delay_ms: 0.0, max_retry_delay_ms: 1000.0,
            };
            let error = run_native_compaction_fixture(&model, &retry).await.unwrap_err();
            assert_eq!(error, message, "{name}: the provider error must reach core intact");
            assert_eq!(native_calls.load(Ordering::SeqCst), expected_native_calls,
                "{name}: status and Retry-After must reach the retry classifier");
            assert_eq!(summary_calls.load(Ordering::SeqCst), 0,
                "{name}: errors must never masquerade as unsupported and invoke text compaction");
        }
    }

    #[tokio::test]
    async fn native_compaction_explicit_unsupported_still_uses_text_summary() {
        let compact: pi_ai::types::CompactFunction =
            Arc::new(|_, _, _| Box::pin(async { Ok(None) }));
        let (model, native_calls, summary_calls) =
            register_native_compaction_fixture("native-s1-legitimate-unsupported", compact);
        let retry = ProviderRetryPolicy {
            enabled: true, max_retries: 1, base_delay_ms: 0.0, max_retry_delay_ms: 1000.0,
        };
        let result = run_native_compaction_fixture(&model, &retry).await.unwrap();
        assert!(result.summary.contains("Critical Context"));
        assert_eq!(native_calls.load(Ordering::SeqCst), 1);
        assert_eq!(summary_calls.load(Ordering::SeqCst), 1);
    }

    const FIXTURE_HISTORY: &str = "## Goal\nComplete.\n## Constraints & Preferences\nNone.\n## Progress\nDone.\n## Key Decisions\nWait.\n## Next Steps\nReview.\n## Critical Context\nSaved.";
    const FIXTURE_PREFIX: &str =
        "## Original Request\nComplete.\n## Early Progress\nSaved.\n## Context for Suffix\nReady.";

    #[tokio::test]
    async fn split_turn_with_a_non_empty_prefix_summarizes_both_slices() {
        let (model, calls) = register_summary_fixture(
            "summary-split-prefix-success",
            Arc::new(|is_prefix| {
                let text = if is_prefix { FIXTURE_PREFIX } else { FIXTURE_HISTORY };
                AssistantMessage {
                    content: vec![ContentBlock::Text(pi_ai::types::TextContent::new(text))],
                    stop_reason: "stop".into(),
                    ..Default::default()
                }
            }),
        );
        let metrics = crate::core::compaction::metrics::CompactionMetrics::new(None, &model);
        let result = compact_with_metrics(
            &fixture_preparation(true),
            &model,
            "unused",
            None,
            None,
            None,
            None,
            default_summary_call_runner(None),
            None,
            None,
            &metrics,
        )
        .await
        .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2, "history and prefix each make one request");
        assert!(result.summary.contains("Turn Context (split turn)"), "{}", result.summary);
        assert!(result.summary.contains("Original Request"), "{}", result.summary);
        assert!(result.summary.contains("Critical Context"), "{}", result.summary);
    }

    #[tokio::test]
    async fn a_custom_message_boundary_with_an_empty_prefix_uses_the_history_only_request() {
        // Live 2026-09-24 success shape: the first-kept entry is a CustomMessage
        // boundary, so the turn-prefix slice is empty and the single
        // history-only summary branch runs - no prefix request is made.
        let (model, calls) = register_summary_fixture(
            "summary-empty-prefix-success",
            Arc::new(|_| AssistantMessage {
                content: vec![ContentBlock::Text(pi_ai::types::TextContent::new(FIXTURE_HISTORY))],
                stop_reason: "stop".into(),
                ..Default::default()
            }),
        );
        let metrics = crate::core::compaction::metrics::CompactionMetrics::new(None, &model);
        let result = compact_with_metrics(
            &fixture_preparation(false),
            &model,
            "unused",
            None,
            None,
            None,
            None,
            default_summary_call_runner(None),
            None,
            None,
            &metrics,
        )
        .await
        .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1, "an empty prefix makes no separate request");
        assert!(result.summary.contains("Critical Context"), "{}", result.summary);
        assert!(!result.summary.contains("Turn Context (split turn)"), "{}", result.summary);
    }

    #[tokio::test]
    async fn multi_chunk_summaries_partition_the_conversation_exactly() {
        // A small context window forces the chunk loop through several slices.
        // Every chunk must satisfy the documented budget formula in Unicode
        // scalars, and the chunks must reproduce the exact char-offset slices
        // of the serialized conversation (the pre-optimization skip/take
        // behavior), with nothing lost or duplicated.
        let recorded = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let recorded_for_stream = recorded.clone();
        pi_ai::api_registry::register_api_provider_simple(
            pi_ai::api_registry::ApiProviderSimple {
                api: "summary-multichunk-partition".into(),
                stream: Arc::new(|_, _, _| panic!("unexpected base stream")),
                stream_simple: Arc::new(move |_, context, _| {
                    let body = match context.messages.first() {
                        Some(pi_ai::types::Message::User(user)) => match &user.content {
                            pi_ai::types::UserContent::Blocks(blocks) => match blocks.first() {
                                Some(pi_ai::types::ImageOrTextContent::Text(text)) => {
                                    text.text.clone()
                                }
                                _ => String::new(),
                            },
                            _ => String::new(),
                        },
                        _ => String::new(),
                    };
                    recorded_for_stream.lock().unwrap().push(body);
                    let stream = AssistantMessageEventStream::new();
                    stream.push(pi_ai::types::AssistantMessageEvent::Done {
                        reason: "stop".into(),
                        message: AssistantMessage {
                            content: vec![ContentBlock::Text(pi_ai::types::TextContent::new(
                                FIXTURE_HISTORY,
                            ))],
                            stop_reason: "stop".into(),
                            ..Default::default()
                        },
                    });
                    stream
                }),
                compact: None,
                supports_compaction: None,
            },
            None,
        );
        let mut model = Model::new(
            "summary-multichunk-partition",
            "summary-multichunk-partition",
            "summary-multichunk-partition",
            "faux",
            "https://fixture.invalid",
        );
        model.context_window = 16_000.0;
        model.max_tokens = 4_000.0;
        let mut messages: Vec<AgentMessage> = Vec::new();
        for turn in 0..60 {
            // Multibyte content keeps the scalar/byte distinction live.
            let body = format!("turn {turn}: {} {}\n", "x".repeat(1400), "界".repeat(300));
            messages.push(AgentMessage::Message(pi_ai::types::Message::User(
                pi_ai::types::UserMessage::new(
                    pi_ai::types::UserContent::Text(body),
                    turn as i64,
                ),
            )));
        }
        let metrics = CompactionMetrics::new(None, &model);
        let policy = SUMMARY_UPDATE_POLICY_OFF.to_string();
        let prompt_version = COMPACTION_PROMPT_LEGACY.to_string();
        let instructions =
            move |previous: Option<&str>| build_summarization_prompt(None, previous, &policy, &prompt_version, None);
        let result = generate_bounded_summary(
            &messages,
            &model,
            2_000.0,
            "unused",
            None,
            None,
            None,
            default_summary_call_runner(None),
            &instructions,
            None,
            SummaryFormat::Conversation,
            None,
            &metrics,
        )
        .await
        .unwrap();

        let requests = recorded.lock().unwrap().clone();
        assert!(
            requests.len() >= 3,
            "expected several chunks, got {}",
            requests.len()
        );
        // The request body is "<conversation>\n{chunk}\n</conversation>\n\n{suffix}".
        let mut chunks = Vec::new();
        let mut suffixes = Vec::new();
        for body in &requests {
            let rest = body.strip_prefix("<conversation>\n").unwrap();
            let split = rest.find("\n</conversation>\n\n").unwrap();
            chunks.push(rest[..split].to_string());
            suffixes.push(rest[split + "\n</conversation>\n\n".len()..].to_string());
        }
        let conversation = serialize_conversation(&crate::core::messages::convert_to_llm(
            &messages,
            &Default::default(),
        ));
        let conversation_chars = conversation.chars().count();
        let (_, retry_max_tokens) = summary_output_budgets(&model, 2_000.0, None, None).unwrap();
        let input_limit = get_model_input_limit(&model);
        let system_prompt_chars = SUMMARIZATION_SYSTEM_PROMPT.chars().count();
        let mut offset = 0usize;
        for (index, (chunk, suffix)) in chunks.iter().zip(&suffixes).enumerate() {
            let budget =
                (((f64::min(input_limit, model.context_window - retry_max_tokens) - 1024.0) * 3.0)
                    .floor())
                    - suffix.chars().count() as f64
                    - system_prompt_chars as f64
                    - 64.0;
            let expected = (budget as usize).min(conversation_chars - offset);
            let actual = chunk.chars().count();
            assert_eq!(actual, expected, "chunk {index} length");
            let scalar_slice: String = conversation
                .chars()
                .skip(offset)
                .take(actual)
                .collect();
            assert_eq!(&scalar_slice, chunk, "chunk {index} content");
            offset += actual;
        }
        assert!(
            offset >= conversation_chars,
            "chunks must cover the whole conversation"
        );
        assert!(result.summary.contains("Critical Context"));
    }

    #[tokio::test]
    async fn a_filtered_prefix_failure_refuses_the_handoff_and_classifies_as_filtered() {
        // Live 2026-09-24 failure shape: the prefix summary returns
        // response.incomplete/content_filter. The compaction must refuse the
        // partial handoff and the error must classify as a provider filter.
        let (model, _calls) = register_summary_fixture(
            "summary-filtered-prefix-failure",
            Arc::new(|is_prefix| {
                if is_prefix {
                    AssistantMessage {
                        stop_reason: "length".into(),
                        stop_reason_raw: Some("content_filter".into()),
                        ..Default::default()
                    }
                } else {
                    AssistantMessage {
                        content: vec![ContentBlock::Text(pi_ai::types::TextContent::new(FIXTURE_HISTORY))],
                        stop_reason: "stop".into(),
                        ..Default::default()
                    }
                }
            }),
        );
        let metrics = crate::core::compaction::metrics::CompactionMetrics::new(None, &model);
        let error = compact_with_metrics(
            &fixture_preparation(true),
            &model,
            "unused",
            None,
            None,
            None,
            None,
            default_summary_call_runner(None),
            None,
            None,
            &metrics,
        )
        .await
        .unwrap_err();
        assert!(
            error.contains("the provider refused or filtered the summary (provider_status=content_filter)"),
            "{error}"
        );
        assert!(error.contains("existing conversation preserved"), "{error}");
        assert_eq!(
            classify_summary_failure(&error),
            SummaryFailureKind::FilteredOrRefused
        );
    }
}

#[cfg(test)]
mod task_state_mode_tests {
    use super::*;

    #[test]
    fn task_state_mode_precedence_is_explicit_then_environment_then_off() {
        // A configured mode is authoritative in both directions.
        assert_eq!(
            resolve_task_state_mode(Some(TASK_STATE_MODE_PROMPT), Some(TASK_STATE_MODE_OFF)),
            TASK_STATE_MODE_PROMPT
        );
        assert_eq!(
            resolve_task_state_mode(Some(TASK_STATE_MODE_OFF), Some(TASK_STATE_MODE_PROMPT)),
            TASK_STATE_MODE_OFF
        );
        // An unrecognized configured value fails safe without reading the
        // environment, so a typo cannot silently enable the ledger.
        assert_eq!(
            resolve_task_state_mode(Some("on"), Some(TASK_STATE_MODE_PROMPT)),
            TASK_STATE_MODE_OFF
        );
        assert_eq!(
            resolve_task_state_mode(Some(""), Some(TASK_STATE_MODE_PROMPT)),
            TASK_STATE_MODE_OFF
        );
        // Unconfigured: the environment decides, and anything but `prompt`
        // stays off.
        assert_eq!(
            resolve_task_state_mode(None, Some(TASK_STATE_MODE_PROMPT)),
            TASK_STATE_MODE_PROMPT
        );
        assert_eq!(
            resolve_task_state_mode(None, Some(TASK_STATE_MODE_OFF)),
            TASK_STATE_MODE_OFF
        );
        assert_eq!(resolve_task_state_mode(None, Some("enabled")), TASK_STATE_MODE_OFF);
    }
}

#[cfg(test)]
mod native_task_state_tests {
    use super::*;
    use crate::core::compaction::task_state::TaskStateItem;
    use pi_ai::types::{UserContent, UserMessage};

    fn constraint(id: &str, text: &str, entry: &str) -> TaskStateItem {
        TaskStateItem {
            id: id.to_string(),
            text: text.to_string(),
            entry: entry.to_string(),
            ..Default::default()
        }
    }

    fn user_entry(id: &str, parent_id: Option<&str>, text: &str) -> CompactionSessionEntry {
        CompactionSessionEntry::Message {
            id: id.to_string(),
            parent_id: parent_id.map(str::to_string),
            message: AgentMessage::Message(Message::User(UserMessage::new(
                UserContent::Text(text.to_string()),
                0,
            ))),
        }
    }

    /// A native result must persist the exact v1 chain consumed by the next
    /// preparation, without adding transcript/history payloads to details.
    #[tokio::test]
    async fn native_success_carries_v1_state_into_the_next_preparation() {
        let api = format!("native-task-state-{}", uuid::Uuid::new_v4());
        pi_ai::api_registry::register_api_provider_simple(
            pi_ai::api_registry::ApiProviderSimple {
                api: api.clone(),
                stream: Arc::new(|_, _, _| panic!("unexpected base stream")),
                stream_simple: Arc::new(|_, _, _| panic!("native compaction must not summarize text")),
                compact: Some(Arc::new(|model, _, _| {
                    let checkpoint = ProviderCompactionCheckpoint {
                        version: 1,
                        provider: model.provider.clone(),
                        api: model.api.clone(),
                        model: model.id.clone(),
                        base_url: model.base_url.clone(),
                        endpoint: None,
                        items: vec![serde_json::Map::new()],
                        estimated_tokens: 1.0,
                    };
                    Box::pin(async move {
                        Ok(Some(pi_ai::compaction::ProviderCompactionResult {
                            checkpoint,
                            usage: None,
                        }))
                    })
                })),
                supports_compaction: None,
            },
            None,
        );
        let mut model = Model::new(
            "native-task-state-model",
            "native-task-state-model",
            api,
            "faux",
            "https://fixture.invalid",
        );
        model.context_window = 100_000.0;
        model.max_tokens = 4_000.0;
        let previous = TaskStateLedger {
            constraints: vec![constraint("C-old", "must keep alpha", "old")],
            ..Default::default()
        };
        let current = TaskStateLedger {
            constraints: vec![constraint("C-new", "must keep beta", "new")],
            ..Default::default()
        };
        let merged = TaskStateLedger {
            constraints: vec![
                previous.constraints[0].clone(),
                current.constraints[0].clone(),
            ],
            ..Default::default()
        };
        let typed = TypedStateLedger::default();
        let mut preparation = CompactionPreparation {
            first_kept_entry_id: "retained".to_string(),
            messages_to_summarize: vec![AgentMessage::Message(Message::User(UserMessage::new(
                UserContent::Text("must keep beta".to_string()),
                0,
            )))],
            turn_prefix_messages: Vec::new(),
            is_split_turn: false,
            tokens_before: 10.0,
            previous_summary: None,
            retained_state_anchor: None,
            file_ops: create_file_ops(),
            settings: default_compaction_settings(),
            task_state: Some(merged.clone()),
            typed_state: Some(typed.clone()),
        };
        preparation.settings.task_state = Some(TASK_STATE_MODE_PROMPT.to_string());
        let provider_context = Context {
            system_prompt: None,
            messages: Vec::new(),
            tools: Some(Vec::new()),
        };
        let options = CompactionOptions::default();
        let metrics = CompactionMetrics::new(None, &model);
        let result = compact_with_metrics(
            &preparation,
            &model,
            "unused",
            None,
            None,
            None,
            None,
            default_summary_call_runner(None),
            Some(&ProviderRetryPolicy {
                enabled: false,
                ..DEFAULT_PROVIDER_RETRY_POLICY
            }),
            Some((&provider_context, Some(&options))),
            &metrics,
        )
        .await
        .expect("offline native fixture succeeds");
        let details = result.details.clone().expect("native details");
        assert_eq!(details.task_state, Some(merged));
        assert_eq!(details.typed_state, Some(typed));
        assert!(details.provider_checkpoint.is_some());
        let serialized_details = serde_json::to_value(&details).expect("persisted details JSON");
        assert!(serialized_details.get("taskState").is_some());
        assert!(serialized_details.get("history").is_none());
        assert!(serialized_details.get("messages").is_none());
        assert!(serialized_details.get("rawTranscript").is_none());

        let native_entry = CompactionSessionEntry::Compaction {
            id: "compact-native".to_string(),
            parent_id: Some("old".to_string()),
            summary: result.summary.clone(),
            first_kept_entry_id: "new".to_string(),
            tokens_before: result.tokens_before,
            details: Some(serialized_details),
            from_hook: Some(false),
            custom_instructions: None,
            harness_digest: None,
            timestamp: "2026-01-01T00:00:00.000Z".to_string(),
        };
        let path = vec![
            user_entry("old", None, "must keep alpha"),
            native_entry,
            user_entry("new", Some("compact-native"), "must keep beta"),
            user_entry("gamma", Some("new"), "must keep gamma"),
            user_entry("retained", Some("gamma"), "latest retained turn"),
        ];
        let mut settings = default_compaction_settings();
        settings.task_state = Some(TASK_STATE_MODE_PROMPT.to_string());
        settings.keep_recent_tokens = 1.0;
        let next = prepare_compaction(&path, &settings, &|_| 100.0)
            .expect("the post-native branch has a new window to compact");
        let next_state = next.task_state.expect("native taskState remains readable");
        for text in ["must keep alpha", "must keep beta", "must keep gamma"] {
            assert!(
                next_state.constraints.iter().any(|item| item.text.contains(text)),
                "next preparation lost {text}: {:?}",
                next_state.constraints
            );
        }
    }

    #[tokio::test]
    async fn kiro_compaction_clears_session_id_disables_thinking_and_retries_empty_response() {
        let mut model = Model::default();
        model.id = "claude-opus-5.5".to_string();
        model.name = "Claude Opus 5.5".to_string();
        model.api = "kiro-api".to_string();
        model.provider = "kiro".to_string();
        model.reasoning = true;
        model.context_window = 1_000_000.0;
        model.max_tokens = 128_000.0;
        let mut options = pi_ai::types::SimpleStreamOptions::default();
        options.stream.session_id = Some("01a22ef7-adef-74b9-a4f1-23a89ddacac3".to_string());
        apply_summary_model_options(&model, Some(&ThinkingLevel::High), &mut options);
        assert_eq!(options.stream.session_id, None, "Kiro compaction must not reuse session_id");
        assert_eq!(options.reasoning.as_deref(), Some("off"), "Kiro compaction must disable thinking");

        let attempts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let attempts_for_call = Arc::clone(&attempts);
        let call = move || {
            let count = attempts_for_call.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
            Box::pin(async move {
                let mut message = AssistantMessage {
                    role: "assistant".to_string(),
                    content: Vec::new(),
                    api: "kiro-api".to_string(),
                    provider: "kiro".to_string(),
                    model: "claude-opus-5.5".to_string(),
                    usage: pi_ai::types::Usage::default(),
                    stop_reason: pi_ai::types::STOP_REASON_STOP.to_string(),
                    stop_reason_raw: None,
                    error_message: None,
                    diagnostics: None,
                    response_model: None,
                    response_id: None,
                    timestamp: 0,
                };
                if count == 1 {
                    message.stop_reason = STOP_REASON_ERROR.to_string();
                    message.content.push(pi_ai::types::ContentBlock::Thinking(
                        pi_ai::types::ThinkingContent::new("private thinking only"),
                    ));
                    message.error_message =
                        Some("Kiro returned no usable response (2 frames: thinking only)".to_string());
                    let details = serde_json::Map::from_iter([(
                        "kind".to_string(),
                        serde_json::Value::from(pi_ai::utils::stream_failure::KIND_EMPTY_RESPONSE),
                    )]);
                    pi_ai::utils::diagnostics::append_assistant_message_diagnostic(
                        &mut message,
                        pi_ai::utils::diagnostics::create_assistant_message_diagnostic(
                            "provider_stream_failure",
                            &pi_ai::utils::diagnostics::ThrownValue::Text(
                                "Kiro returned no usable response (2 frames: thinking only)",
                            ),
                            Some(details),
                        ),
                    );
                } else {
                    message.content.push(pi_ai::types::ContentBlock::Text(
                        pi_ai::types::TextContent::new(
                            "## Goal\nShip v0.1.50\n\n## Progress\n### Done\n- Fixed Kiro compaction",
                        ),
                    ));
                }
                Ok(message)
            }) as pi_ai::types::BoxFuture<Result<AssistantMessage, String>>
        };

        let retry = ProviderRetryPolicy {
            enabled: true,
            max_retries: 2,
            base_delay_ms: 1.0,
            max_retry_delay_ms: 5.0,
        };
        let result = complete_with_provider_retry(&call, Some(&retry), None)
            .await
            .expect("empty Kiro thinking-only response should retry and succeed");
        assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert_eq!(result.stop_reason, pi_ai::types::STOP_REASON_STOP);
        assert!(has_summary_output(&result));
    }
}
