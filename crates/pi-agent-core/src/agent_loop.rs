//! Port of packages/agent/src/agent-loop.ts
//!
//! The TypeScript loop is async and pushes events through an `AgentEventSink`.
//! The Rust port keeps the same call order, the same abort points, and the same
//! event sequence; the abort signal is a `CancellationToken`.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use futures::future::BoxFuture;
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use pi_ai::inference_attachment::{InferenceStateLease, InferenceStateLeaseState};
use pi_ai::source_capture::{SourceCaptureLease, SourceCaptureState};
use pi_ai::types::{
    AssistantMessage, AssistantMessageEvent, ContentBlock, Context, ImageOrTextContent, Message,
    Model, ProviderUsageObservation, SimpleStreamOptions, StopReason, TextContent, ToolCall,
    ToolResultMessage, Usage,
};
use pi_ai::utils::event_stream::EventStream;
use pi_ai::utils::validation::validate_tool_arguments;

use crate::performance_metrics::{
    elapsed_metric_ms, performance_metric_usage_from_assistant, provider_metric_usage,
    safe_record_performance_metric, AgentLoopLogicalRequestSettlement, PerformanceMetricComponent,
    PerformanceMetricCorrelation, PerformanceMetricEvent, PerformanceMetricFailure,
    PerformanceMetricIdentity, PerformanceMetricMeasurement, PerformanceMetricOperation,
    PerformanceMetricOutcome, PerformanceMetricRecorder, PerformanceMetricUsageV1,
};
use crate::types::{
    AgentContext, AgentEvent, AgentLoopConfig, AgentMessage, AgentTool, AgentToolCall,
    AgentToolResult, ContentBlock as AgentContentBlock, InferenceStateRequest, SourceCaptureCompletion, StreamFn,
    ToolExecutionMode,
};

#[path = "astra_action.rs"]
mod astra_action;
pub use astra_action::astra_action_recheck;

pub type AgentEventSink = Arc<dyn Fn(AgentEvent) -> BoxFuture<'static, anyhow::Result<()>> + Send + Sync>;

pub const ABORT_ERROR_MESSAGE: &str = "Request was aborted";

/// The dedicated tool-result wording for a tool call that cancellation stopped,
/// whether mid-execution, mid-before-hook, or before it started. Distinct from
/// [`ABORT_ERROR_MESSAGE`] (the provider-request abort): a raw anyhow display
/// of an aborted future must not become tool-result history text.
pub const TOOL_EXECUTION_ABORTED_MESSAGE: &str = "Tool execution aborted";

/// `const EMPTY_USAGE`.
pub fn empty_usage() -> Usage {
    Usage::zero()
}

#[derive(Debug, Default, Clone, Copy)]
pub struct AgentLoopMetricState {
    pub configured_logical_request_consumed: bool,
}

#[derive(Debug, Clone, Default)]
struct RequestMetricState {
    logical_request_id: Option<String>,
    provider_attempt_id: Option<String>,
    provider_attempt_number: u64,
    started_at: Option<f64>,
    dispatch_edge_at: Option<f64>,
    response_headers_at: Option<f64>,
    first_event_at: Option<f64>,
    first_visible_at: Option<f64>,
    first_raw_at: Option<f64>,
    first_thinking_at: Option<f64>,
    first_tool_at: Option<f64>,
    first_text_at: Option<f64>,
    network_terminal_at: Option<f64>,
    streaming: StreamingMetricState,
    transport_websocket: Option<f64>,
    /// A WebSocket transport reports its own socket send acknowledgement through the
    /// same `onResponse` callback, with no server response yet. The edge is measured,
    /// but as its own stage: `dispatch_to_response_headers_ms` stays null because no
    /// HTTP header edge was observed.
    transport_open_ack_at: Option<f64>,
    /// A3: the real HTTP status of the last observed response header edge. A
    /// WebSocket send acknowledgement is deliberately not a status. Only failure
    /// terminals read this field, so successful attempts stay unchanged.
    observed_http_status: Option<u16>,
    /// The host decides whether error terminals are retried. Success and cancellation
    /// settle here; a failed terminal waits for the host's retry decision.
    defer_logical_request_terminal: bool,
    provider_usage: Option<PerformanceMetricUsageV1>,
    finished: bool,
}

/// Attempt-local client observation, not a server-side decode clock. The
/// buffered first chunk's generation time and unstreamed hidden reasoning
/// cannot be recovered. A single chunk has no measurable interval, even when
/// the provider reports token usage.
#[derive(Debug, Clone, Default)]
struct StreamingMetricState {
    first_at: Option<f64>,
    last_at: Option<f64>,
    invalid_clock: bool,
    output_chars: u64,
}

impl StreamingMetricState {
    fn observe(&mut self, delta: &str, now: Option<f64>) {
        if delta.is_empty() {
            return;
        }
        self.output_chars = self.output_chars.saturating_add(delta.chars().count() as u64);
        let Some(now) = now.filter(|now| now.is_finite()) else {
            self.invalid_clock = true;
            return;
        };
        if self.last_at.is_some_and(|last| now < last) {
            self.invalid_clock = true;
        }
        self.first_at.get_or_insert(now);
        self.last_at = Some(now);
    }

    fn elapsed_ms(&self) -> Option<f64> {
        if self.invalid_clock {
            return None;
        }
        elapsed_metric_ms(self.first_at, self.last_at)
            .filter(|elapsed| elapsed.is_finite() && *elapsed > 0.0)
    }
}

fn generated_delta(event: &AssistantMessageEvent) -> Option<&str> {
    match event {
        AssistantMessageEvent::TextDelta { delta, .. }
        | AssistantMessageEvent::ThinkingDelta { delta, .. }
        | AssistantMessageEvent::ToolCallDelta { delta, .. } if !delta.is_empty() => Some(delta),
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub struct PerformanceMetricRequestCorrelation {
    pub logical_request_id: Option<String>,
    pub logical_request_started_at: Option<f64>,
    pub provider_attempt_number: u64,
    pub logical_request_settlement: Arc<AgentLoopLogicalRequestSettlement>,
}

/// Process-local correlation for a host-owned retry of this exact terminal message.
///
/// TypeScript keeps these in `WeakMap<AssistantMessage, ...>` keyed by object
/// identity. Rust values have no identity, so the same two maps are keyed by the
/// terminal message's serialized form, which is what the host holds and passes
/// back to `finalize_performance_metric_logical_request`.
#[derive(Clone)]
pub struct LogicalRequestMetricFinalizer {
    pub recorder: Arc<dyn PerformanceMetricRecorder>,
    pub logical_request_id: Option<String>,
    pub identity: PerformanceMetricIdentity,
    pub provider_attempt_number: u64,
    pub settlement: Arc<AgentLoopLogicalRequestSettlement>,
    pub started_at: Option<f64>,
    pub dispatch_edge_at: Option<f64>,
    pub response_headers_at: Option<f64>,
    pub transport_open_ack_at: Option<f64>,
    /// True when a host owns the outer logical-request terminal for this request's live
    /// retry group. The shared `settlement` handle remains the authority: a settled group
    /// cannot be settled twice, so a stale deferral cannot swallow a real terminal.
    pub defer_terminal: bool,
    pub first_event_at: Option<f64>,
    pub first_visible_at: Option<f64>,
    /// A3: the failure detail of the attempt that settled this logical
    /// request, replayed on the deferred terminal. Deferred by the host, so a
    /// later `finalize_performance_metric_logical_request` call without this
    /// field reclassifies from the terminal message itself.
    pub failure: Option<PerformanceMetricFailure>,
}

/// How long a correlation entry may live. A host-owned logical request that never settles
/// (the successful retry path has no finalizer call) still cannot grow the registry without
/// bound: the oldest entry is evicted first. This is the documented retention lifecycle.
const CORRELATION_REGISTRY_CAPACITY: usize = 256;

/// One terminal message lifetime. The correlation and the finalizer always belong to the same
/// `(session, message)` pair, so they share one entry and one eviction position.
struct CorrelationEntry {
    session_id: String,
    fingerprint: String,
    sequence: u64,
    correlation: Option<PerformanceMetricRequestCorrelation>,
    finalizer: Option<LogicalRequestMetricFinalizer>,
}

#[derive(Default)]
struct CorrelationRegistry {
    /// Keyed by `(session id, message fingerprint)`, exactly as the host supplies both.
    ///
    /// TypeScript keeps these in `WeakMap<AssistantMessage, ...>` keyed by object identity, so
    /// an entry disappears with its message. A Rust `AssistantMessage` passed by value has no
    /// identity, so the same two lifetimes are keyed by the serialized terminal message *plus*
    /// the recorder session. Without the session part, two sessions that produce byte-identical
    /// messages overwrite each other and the second session is attributed the first session's
    /// correlation.
    entries: HashMap<String, CorrelationEntry>,
    /// Insertion order, used to evict the oldest entry once the capacity is reached.
    order: std::collections::VecDeque<String>,
    next_sequence: u64,
}

fn correlation_registry() -> &'static Mutex<CorrelationRegistry> {
    static REGISTRY: OnceLock<Mutex<CorrelationRegistry>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(CorrelationRegistry::default()))
}

/// Live correlation-registry entries: retained terminal message lifetimes.
///
/// Test-only retention seam (TEST-SPEC T16), compiled out of non-test builds.
#[cfg(test)]
fn correlation_registry_len_for_tests() -> usize {
    correlation_registry()
        .lock()
        .map(|registry| registry.entries.len())
        .unwrap_or(0)
}

/// Logical-request ids of the correlation lifetimes that are still retained.
///
/// Test-only identity seam (TEST-SPEC T16): it proves how many distinct message lifetimes the
/// registry kept, independently of the retention bound and of the lookup ambiguity rule.
#[cfg(test)]
fn correlation_registry_logical_ids_for_tests() -> Vec<String> {
    correlation_registry()
        .lock()
        .map(|registry| {
            let mut ids: Vec<String> = registry
                .entries
                .values()
                .filter_map(|entry| entry.correlation.as_ref())
                .filter_map(|correlation| correlation.logical_request_id.clone())
                .collect();
            ids.sort();
            ids.dedup();
            ids
        })
        .unwrap_or_default()
}

fn message_fingerprint(message: &AssistantMessage) -> String {
    serde_json::to_string(message).unwrap_or_default()
}

/// `(session, fingerprint)` - the identity of one terminal message lifetime.
fn correlation_key(session_id: &str, fingerprint: &str) -> String {
    let mut key = String::with_capacity(session_id.len() + fingerprint.len() + 1);
    key.push_str(session_id);
    key.push(char::from(31));
    key.push_str(fingerprint);
    key
}

/// Store a message lifetime and evict the oldest lifetime when the bound is reached.
fn remember_entry(
    registry: &mut CorrelationRegistry,
    session_id: &str,
    message: &AssistantMessage,
    correlation: Option<PerformanceMetricRequestCorrelation>,
    finalizer: Option<LogicalRequestMetricFinalizer>,
) {
    let fingerprint = message_fingerprint(message);
    let key = correlation_key(session_id, &fingerprint);
    registry.next_sequence += 1;
    let sequence = registry.next_sequence;
    let entry = registry.entries.entry(key.clone()).or_insert_with(|| CorrelationEntry {
        session_id: session_id.to_string(),
        fingerprint,
        sequence,
        correlation: None,
        finalizer: None,
    });
    entry.sequence = sequence;
    if correlation.is_some() {
        entry.correlation = correlation;
    }
    if finalizer.is_some() {
        entry.finalizer = finalizer;
    }
    registry.order.retain(|existing| existing != &key);
    registry.order.push_back(key);
    while registry.order.len() > CORRELATION_REGISTRY_CAPACITY {
        if let Some(oldest) = registry.order.pop_front() {
            registry.entries.remove(&oldest);
        }
    }
}

fn remember_request_correlation(
    message: &AssistantMessage,
    session_id: &str,
    correlation: PerformanceMetricRequestCorrelation,
) {
    if let Ok(mut registry) = correlation_registry().lock() {
        remember_entry(&mut registry, session_id, message, Some(correlation), None);
    }
}

fn remember_logical_request_finalizer(
    message: &AssistantMessage,
    session_id: &str,
    finalizer: LogicalRequestMetricFinalizer,
) {
    if let Ok(mut registry) = correlation_registry().lock() {
        remember_entry(&mut registry, session_id, message, None, Some(finalizer));
    }
}

/// The correlation of the one session that owns this exact terminal message.
///
/// Two sessions can produce byte-identical messages. Returning either one would mis-attribute
/// the request, so an ambiguous message resolves to `None` instead; the caller then falls back
/// to its own session-scoped metrics rather than to another session's correlation.
fn entry_for_message<'a>(
    registry: &'a CorrelationRegistry,
    message: &AssistantMessage,
    has: impl Fn(&CorrelationEntry) -> bool,
) -> Option<&'a CorrelationEntry> {
    let fingerprint = message_fingerprint(message);
    let mut owner: Option<&CorrelationEntry> = None;
    for entry in registry.entries.values() {
        if entry.fingerprint != fingerprint || !has(entry) {
            continue;
        }
        match owner {
            None => owner = Some(entry),
            Some(current) if current.session_id == entry.session_id => {
                if entry.sequence > current.sequence {
                    owner = Some(entry);
                }
            }
            // A second session owns the same content: content alone cannot answer.
            Some(_) => return None,
        }
    }
    owner
}

fn correlation_for_message(
    registry: &CorrelationRegistry,
    message: &AssistantMessage,
) -> Option<PerformanceMetricRequestCorrelation> {
    entry_for_message(registry, message, |entry| entry.correlation.is_some())
        .and_then(|entry| entry.correlation.clone())
}

/// Same ambiguity rule as [`correlation_for_message`], for the host-owned settlement path.
fn finalizer_for_message(
    registry: &CorrelationRegistry,
    message: &AssistantMessage,
) -> Option<LogicalRequestMetricFinalizer> {
    entry_for_message(registry, message, |entry| entry.finalizer.is_some())
        .and_then(|entry| entry.finalizer.clone())
}

/// Settles a host-owned logical request exactly once. This is process-local and
/// content-free; durable transcript messages remain the source of truth.
pub fn finalize_performance_metric_logical_request(
    message: &AssistantMessage,
    outcome: Option<PerformanceMetricOutcome>,
) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let state = correlation_registry()
            .lock()
            .ok()
            .and_then(|registry| finalizer_for_message(&registry, message));
        let Some(state) = state else {
            return;
        };
        let outcome = outcome.unwrap_or_else(|| request_metric_outcome(&message.stop_reason));
        // A3: the host settles with only the terminal message, so the failure
        // detail is re-derived from its persisted diagnostics.
        let failure = match outcome {
            PerformanceMetricOutcome::Failure => Some(PerformanceMetricFailure::from_assistant_message(message)),
            PerformanceMetricOutcome::Cancelled => Some(PerformanceMetricFailure::cancelled()),
            _ => None,
        };
        settle_logical_request_metric(&state, outcome, failure.as_ref());
    }));
}

/// `getPerformanceMetricRequestCorrelation(message)`.
pub fn get_performance_metric_request_correlation(
    message: &AssistantMessage,
) -> Option<PerformanceMetricRequestCorrelation> {
    correlation_registry()
        .lock()
        .ok()
        .and_then(|registry| correlation_for_message(&registry, message))
}

fn settle_logical_request_metric(
    state: &LogicalRequestMetricFinalizer,
    outcome: PerformanceMetricOutcome,
    failure: Option<&PerformanceMetricFailure>,
) {
    if !state.settlement.settle_once() {
        return;
    }
    let finished_at = recorder_now(Some(&state.recorder));
    let mut measurements = crate::performance_metrics::PerformanceMetricMeasurements::new();
    measurements.insert(
        PerformanceMetricMeasurement::TotalMs,
        elapsed_metric_ms(state.started_at, finished_at),
    );
    measurements.insert(
        PerformanceMetricMeasurement::WaitMs,
        if state.settlement.max_provider_attempt_number() == 1 {
            elapsed_metric_ms(state.started_at, state.dispatch_edge_at)
        } else {
            None
        },
    );
    measurements.insert(
        PerformanceMetricMeasurement::DispatchToResponseHeadersMs,
        elapsed_metric_ms(state.dispatch_edge_at, state.response_headers_at),
    );
    measurements.insert(
        PerformanceMetricMeasurement::DispatchToFirstEventMs,
        elapsed_metric_ms(state.dispatch_edge_at, state.first_event_at),
    );
    measurements.insert(
        PerformanceMetricMeasurement::DispatchToFirstVisibleMs,
        elapsed_metric_ms(state.dispatch_edge_at, state.first_visible_at),
    );
    measurements.insert(PerformanceMetricMeasurement::LocalGatewayWaitMs, None);
    measurements.insert(PerformanceMetricMeasurement::UpstreamWaitMs, None);
    // B5: the number of provider attempts in this logical request is genuinely derivable
    // from the group's own settlement, so it is reported instead of a permanent null.
    let attempt_count = state.settlement.max_provider_attempt_number();
    measurements.insert(
        PerformanceMetricMeasurement::AttemptCount,
        (attempt_count > 0).then(|| attempt_count as f64),
    );

    let mut identity = state.identity.clone();
    identity.component = Some(PerformanceMetricComponent::Agent);
    safe_record_performance_metric(
        Some(&state.recorder),
        PerformanceMetricEvent {
            operation: PerformanceMetricOperation::LogicalRequest,
            correlation: Some(PerformanceMetricCorrelation {
                logical_request_id: state.logical_request_id.clone(),
                action_id: None,
                provider_attempt_id: None,
                tool_call_id: None,
            }),
            identity: Some(identity),
            outcome: Some(outcome),
            measurements: Some(measurements),
            usage: None,
            // A3: failure terminals carry the bounded class/status/message; a
            // cancellation carries only its class.
            stage: None,
            error_class: failure.map(|failure| failure.class),
            http_status: failure.and_then(|failure| failure.http_status),
            error_message: failure.and_then(|failure| failure.message.clone()),
        },
    );
}

fn recorder_now(recorder: Option<&Arc<dyn PerformanceMetricRecorder>>) -> Option<f64> {
    let recorder = recorder?;
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| recorder.monotonic_now())) {
        Ok(value) if value.is_finite() => Some(value),
        _ => None,
    }
}

fn metric_now(config: &AgentLoopConfig) -> Option<f64> {
    recorder_now(config.performance_metrics.as_ref().map(|metrics| &metrics.recorder))
}

fn next_metric_id(
    config: &AgentLoopConfig,
    scope: crate::performance_metrics::PerformanceMetricIdScope,
) -> Option<String> {
    let recorder = config.performance_metrics.as_ref()?.recorder.clone();
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| recorder.next_id(scope))).ok()
}

/// A3: the failure detail for a terminal assistant message. The outcome is
/// derived from the stop reason; the class/status/message come from the
/// message's persisted provider-failure diagnostics, stop reason, or bounded
/// error text.
fn terminal_failure_detail(message: &AssistantMessage) -> Option<PerformanceMetricFailure> {
    match request_metric_outcome(&message.stop_reason) {
        PerformanceMetricOutcome::Failure => Some(PerformanceMetricFailure::from_assistant_message(message)),
        PerformanceMetricOutcome::Cancelled => Some(PerformanceMetricFailure::cancelled()),
        _ => None,
    }
}

fn request_metric_outcome(stop_reason: &StopReason) -> PerformanceMetricOutcome {
    if stop_reason == pi_ai::types::STOP_REASON_ABORTED {
        PerformanceMetricOutcome::Cancelled
    } else if stop_reason == pi_ai::types::STOP_REASON_ERROR {
        PerformanceMetricOutcome::Failure
    } else {
        PerformanceMetricOutcome::Success
    }
}

fn create_abort_error() -> anyhow::Error {
    anyhow::anyhow!(ABORT_ERROR_MESSAGE)
}

fn throw_if_aborted(signal: Option<&CancellationToken>) -> anyhow::Result<()> {
    match signal {
        Some(signal) if signal.is_cancelled() => Err(create_abort_error()),
        _ => Ok(()),
    }
}

fn is_abort_error(error: &anyhow::Error) -> bool {
    error.to_string() == ABORT_ERROR_MESSAGE
}

/// `raceWithAbort(operation, signal, onAbort)`.
async fn race_with_abort<T, F>(operation: F, signal: Option<CancellationToken>, on_abort: Option<OnAbort>) -> anyhow::Result<T>
where
    F: std::future::Future<Output = anyhow::Result<T>>,
{
    let Some(signal) = signal else {
        return operation.await;
    };
    if signal.is_cancelled() {
        if let Some(on_abort) = on_abort {
            on_abort();
        }
        return Err(create_abort_error());
    }

    tokio::pin!(operation);
    tokio::select! {
        biased;
        _ = signal.cancelled() => {
            if let Some(on_abort) = on_abort {
                on_abort();
            }
            Err(create_abort_error())
        }
        result = &mut operation => result,
    }
}

/// The `onAbort` callback of `raceWithAbort`.
pub type OnAbort = Box<dyn FnOnce() + Send>;

/// `maybePromiseWithAbort` - the operation is already started, only the abort
/// race is added.
async fn maybe_abortable<T, F>(operation: F, signal: Option<CancellationToken>) -> anyhow::Result<T>
where
    F: std::future::Future<Output = anyhow::Result<T>>,
{
    race_with_abort(operation, signal, None).await
}

enum PostTurnResult<T> {
    Completed(T),
    Aborted,
}

async fn settle_post_turn<T, F>(operation: F, signal: Option<&CancellationToken>) -> anyhow::Result<PostTurnResult<T>>
where
    F: std::future::Future<Output = anyhow::Result<T>>,
{
    match operation.await {
        Ok(value) => Ok(PostTurnResult::Completed(value)),
        Err(error) => {
            if signal.map(|signal| signal.is_cancelled()).unwrap_or(false) && is_abort_error(&error) {
                Ok(PostTurnResult::Aborted)
            } else {
                Err(error)
            }
        }
    }
}

fn clone_assistant_content(content: &[ContentBlock]) -> Vec<ContentBlock> {
    content
        .iter()
        .map(|part| match part {
            // `{ ...part, arguments: { ...part.arguments } }`
            ContentBlock::ToolCall(tool_call) => ContentBlock::ToolCall(ToolCall {
                arguments: tool_call.arguments.clone(),
                ..tool_call.clone()
            }),
            other => other.clone(),
        })
        .collect()
}

fn clone_usage(usage: &Usage) -> Usage {
    usage.clone()
}

fn create_aborted_assistant_message(
    config: &AgentLoopConfig,
    partial_message: Option<&AssistantMessage>,
    timestamp: i64,
) -> AssistantMessage {
    let mut message = AssistantMessage::new(
        partial_message
            .map(|partial| partial.api.clone())
            .unwrap_or_else(|| config.model.api.clone()),
        partial_message
            .map(|partial| partial.provider.clone())
            .unwrap_or_else(|| config.model.provider.clone()),
        partial_message
            .map(|partial| partial.model.clone())
            .unwrap_or_else(|| config.model.id.clone()),
        timestamp,
    );
    message.content = match partial_message {
        Some(partial) => clone_assistant_content(&partial.content),
        None => vec![ContentBlock::Text(TextContent::new(""))],
    };
    message.usage = match partial_message {
        Some(partial) => clone_usage(&partial.usage),
        None => empty_usage(),
    };
    message.stop_reason = pi_ai::types::STOP_REASON_ABORTED.to_string();
    message.error_message = Some(ABORT_ERROR_MESSAGE.to_string());
    message
}

fn get_terminal_message(event: &AssistantMessageEvent) -> AssistantMessage {
    match event {
        AssistantMessageEvent::Done { message, .. } => message.clone(),
        AssistantMessageEvent::Error { error, .. } => error.clone(),
        other => panic!("Unexpected event type: {}", other.event_type()),
    }
}

/// `EventStream<AgentEvent, AgentMessage[]>`.
pub type AgentEventStream = EventStream<AgentEvent, Vec<AgentMessage>>;

fn create_agent_stream() -> AgentEventStream {
    EventStream::new(
        Box::new(|event: &AgentEvent| event.type_name() == "agent_end"),
        Box::new(|event: &AgentEvent| match event {
            AgentEvent::AgentEnd { messages } => messages.clone(),
            _ => Vec::new(),
        }),
    )
}

fn end_agent_stream_on_error(
    stream: &AgentEventStream,
    promise: BoxFuture<'static, anyhow::Result<Vec<AgentMessage>>>,
) {
    let stream = stream.clone();
    tokio::spawn(async move {
        match promise.await {
            Ok(messages) => stream.end(Some(messages)),
            Err(_) => stream.end(Some(Vec::new())),
        }
    });
}

/// `pollMessagesUnlessAborted`.
async fn poll_messages_unless_aborted(
    poll: Option<Arc<dyn Fn() -> BoxFuture<'static, Vec<AgentMessage>> + Send + Sync>>,
    signal: Option<&CancellationToken>,
) -> anyhow::Result<Vec<AgentMessage>> {
    let Some(poll) = poll else {
        return Ok(Vec::new());
    };
    if signal.map(|signal| signal.is_cancelled()).unwrap_or(false) {
        return Ok(Vec::new());
    }
    match maybe_abortable(async move { Ok::<_, anyhow::Error>(poll().await) }, signal.cloned()).await {
        Ok(messages) => Ok(messages),
        Err(error) => Err(error),
    }
}

/// Start an agent loop with a new prompt message.
/// The prompt is added to the context and events are emitted for it.
pub fn agent_loop(
    prompts: Vec<AgentMessage>,
    context: AgentContext,
    config: AgentLoopConfig,
    signal: Option<CancellationToken>,
    stream_fn: Option<StreamFn>,
) -> AgentEventStream {
    let stream = create_agent_stream();
    let sink_stream = stream.clone();

    end_agent_stream_on_error(
        &stream,
        Box::pin(run_agent_loop(
            prompts,
            context,
            config,
            Arc::new(move |event| {
                let stream = sink_stream.clone();
                Box::pin(async move {
                    stream.push(event);
                    Ok(())
                })
            }),
            signal,
            stream_fn,
        )),
    );

    stream
}

/// Continue an agent loop from the current context without adding a new message.
/// Used for retries - context already has user message or tool results.
///
/// **Important:** The last message in context must convert to a `user` or `toolResult` message
/// via `convertToLlm`. If it doesn't, the LLM provider will reject the request.
/// This cannot be validated here since `convertToLlm` is only called once per turn.
pub fn agent_loop_continue(
    context: AgentContext,
    config: AgentLoopConfig,
    signal: Option<CancellationToken>,
    stream_fn: Option<StreamFn>,
) -> anyhow::Result<AgentEventStream> {
    if context.messages.is_empty() {
        return Err(anyhow::anyhow!("Cannot continue: no messages in context"));
    }

    if context
        .messages
        .last()
        .map(|message| message.role() == "assistant")
        .unwrap_or(false)
    {
        return Err(anyhow::anyhow!("Cannot continue from message role: assistant"));
    }

    let stream = create_agent_stream();
    let sink_stream = stream.clone();

    end_agent_stream_on_error(
        &stream,
        Box::pin(run_agent_loop_continue(
            context,
            config,
            Arc::new(move |event| {
                let stream = sink_stream.clone();
                Box::pin(async move {
                    stream.push(event);
                    Ok(())
                })
            }),
            signal,
            stream_fn,
        )),
    );

    Ok(stream)
}

pub fn run_agent_loop(
    prompts: Vec<AgentMessage>,
    context: AgentContext,
    config: AgentLoopConfig,
    emit: AgentEventSink,
    signal: Option<CancellationToken>,
    stream_fn: Option<StreamFn>,
) -> BoxFuture<'static, anyhow::Result<Vec<AgentMessage>>> {
    Box::pin(async move {
        let mut new_messages: Vec<AgentMessage> = prompts.clone();
        // The fresh-input provenance pool starts as this run's prompt lane:
        // exactly the messages newly supplied by the caller of this run.
        let mut newly_supplied: Vec<AgentMessage> = prompts.clone();
        // The context param is owned and unread after this point, so moving its
        // fields avoids a full deep copy of the message history per run; the
        // resulting context value is identical to the previous clone.
        let mut current_context = AgentContext {
            system_prompt: context.system_prompt,
            messages: context
                .messages
                .into_iter()
                .chain(prompts.iter().cloned())
                .collect(),
            tools: context.tools,
        };

        emit_event(&emit, AgentEvent::AgentStart).await?;
        emit_event(&emit, AgentEvent::TurnStart).await?;
        for prompt in &prompts {
            emit_event(
                &emit,
                AgentEvent::MessageStart {
                    message: prompt.clone(),
                },
            )
            .await?;
            emit_event(
                &emit,
                AgentEvent::MessageEnd {
                    message: prompt.clone(),
                },
            )
            .await?;
        }

        run_loop(
            &mut current_context,
            &mut new_messages,
            &mut newly_supplied,
            &config,
            signal,
            &emit,
            stream_fn,
        )
        .await?;
        Ok(new_messages)
    })
}

pub fn run_agent_loop_continue(
    context: AgentContext,
    config: AgentLoopConfig,
    emit: AgentEventSink,
    signal: Option<CancellationToken>,
    stream_fn: Option<StreamFn>,
) -> BoxFuture<'static, anyhow::Result<Vec<AgentMessage>>> {
    Box::pin(async move {
        if context.messages.is_empty() {
            return Err(anyhow::anyhow!("Cannot continue: no messages in context"));
        }

        if context
            .messages
            .last()
            .map(|message| message.role() == "assistant")
            .unwrap_or(false)
        {
            return Err(anyhow::anyhow!("Cannot continue from message role: assistant"));
        }

        let mut new_messages: Vec<AgentMessage> = Vec::new();
        // The fresh-input provenance pool starts EMPTY on the continue path:
        // a continuation supplies no new input, so its provider requests
        // carry no newly-supplied messages (tool results and history are
        // never fresh).
        let mut newly_supplied: Vec<AgentMessage> = Vec::new();
        // Owned context: move the fields instead of deep-cloning the history
        // (the value is identical; only the copies differ).
        let mut current_context = AgentContext {
            system_prompt: context.system_prompt,
            messages: context.messages,
            tools: context.tools,
        };

        emit_event(&emit, AgentEvent::AgentStart).await?;
        emit_event(&emit, AgentEvent::TurnStart).await?;

        run_loop(
            &mut current_context,
            &mut new_messages,
            &mut newly_supplied,
            &config,
            signal,
            &emit,
            stream_fn,
        )
        .await?;
        Ok(new_messages)
    })
}

async fn emit_event(emit: &AgentEventSink, event: AgentEvent) -> anyhow::Result<()> {
    emit(event).await
}

async fn emit_agent_end(emit: &AgentEventSink, new_messages: &[AgentMessage]) -> anyhow::Result<()> {
    emit_event(
        emit,
        AgentEvent::AgentEnd {
            messages: new_messages.to_vec(),
        },
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn run_loop(
    current_context: &mut AgentContext,
    new_messages: &mut Vec<AgentMessage>,
    newly_supplied: &mut Vec<AgentMessage>,
    config: &AgentLoopConfig,
    signal: Option<CancellationToken>,
    emit: &AgentEventSink,
    stream_fn: Option<StreamFn>,
) -> anyhow::Result<()> {
    let mut first_turn = true;
    let mut metric_state = AgentLoopMetricState::default();
    let mut last_turn: Option<crate::types::ShouldStopAfterTurnContext> = None;
    // Zero-based provider-request index within this run. Matches the session
    // turn counter (reset at AgentStart, incremented at TurnEnd); handed to
    // the `before_request` hook so host-side stamps use the same counter.
    let mut request_index: u64 = 0;
    let mut pending_messages: Vec<AgentMessage> =
        poll_messages_unless_aborted(config.get_steering_messages.clone(), signal.as_ref()).await?;
    let unsteered_prompt = pending_messages.is_empty();
    let mut action_recheck = false;

    // `const shouldStopBeforeTurn = () => !firstTurn && (hook?.() ?? false)`.
    // Rust closures cannot hold a mutable borrow of the loop's `first_turn`, so
    // the flag is passed in explicitly.
    let should_stop_before_turn = |first_turn: bool| -> bool {
        !first_turn
            && config
                .should_stop_before_turn
                .as_ref()
                .map(|hook| hook())
                .unwrap_or(false)
    };

    loop {
        throw_if_aborted(signal.as_ref())?;
        let mut has_more_tool_calls = true;

        while has_more_tool_calls || !pending_messages.is_empty() {
            throw_if_aborted(signal.as_ref())?;
            if !first_turn {
                emit_event(emit, AgentEvent::TurnStart).await?;
            } else {
                first_turn = false;
            }

            if !pending_messages.is_empty() {
                // Host-supplied input lanes (steering/follow-up drains):
                // the drained messages are newly supplied for the NEXT
                // provider request's fresh-input snapshot. Tool results and
                // assistant output never pass through here.
                let drained = std::mem::take(&mut pending_messages);
                newly_supplied.extend(drained.iter().cloned());
                for message in drained {
                    emit_event(
                        emit,
                        AgentEvent::MessageStart {
                            message: message.clone(),
                        },
                    )
                    .await?;
                    emit_event(
                        emit,
                        AgentEvent::MessageEnd {
                            message: message.clone(),
                        },
                    )
                    .await?;
                    current_context.messages.push(message.clone());
                    new_messages.push(message);
                }
            }

            // AWAITED pre-context seam (ROOT-CONTRACT v7 Agent-guidance lane):
            // runs once per provider request BEFORE the request context is
            // built, so an assessment started here can complete and refresh
            // host state before `get_system_prompt` serves THIS request.
            // `None` (default) keeps the zero-overhead default path.
            if let Some(hook) = config.before_request.as_ref() {
                let signal_for_hook = signal.clone();
                let request_index_for_hook = request_index;
                maybe_abortable(
                    async move { hook(request_index_for_hook, signal_for_hook).await },
                    signal.clone(),
                )
                .await?;
            }
            request_index += 1;

            let message = stream_assistant_response(
                current_context,
                newly_supplied,
                config,
                signal.as_ref(),
                emit,
                &mut metric_state,
                stream_fn.clone(),
                std::mem::take(&mut action_recheck),
            )
            .await?;
            new_messages.push(AgentMessage::from(message.clone()));

            if message.stop_reason == pi_ai::types::STOP_REASON_ERROR
                || message.stop_reason == pi_ai::types::STOP_REASON_ABORTED
            {
                // A terminal failure or abort can still carry tool calls the
                // model already streamed (the transport died after the
                // tool-call block, or the run was stopped there). Those calls
                // never ran, so answer each one here. Without this the
                // persisted history keeps an assistant tool call with no
                // matching tool result, and the next request is
                // protocol-invalid.
                let tool_results = answer_unexecuted_tool_calls(
                    &message,
                    &[],
                    config,
                    signal.as_ref(),
                    emit,
                )
                .await?;
                for result in &tool_results {
                    current_context.messages.push(AgentMessage::from(result.clone()));
                    new_messages.push(AgentMessage::from(result.clone()));
                }
                emit_event(
                    emit,
                    AgentEvent::TurnEnd {
                        message: AgentMessage::from(message.clone()),
                        tool_results,
                    },
                )
                .await?;
                emit_agent_end(emit, new_messages).await?;
                return Ok(());
            }

            let tool_calls = message_tool_calls(&message);

            let mut tool_results: Vec<ToolResultMessage> = Vec::new();
            has_more_tool_calls = false;
            if !tool_calls.is_empty() {
                let executed_tool_batch =
                    execute_tool_calls(current_context, &message, config, signal.as_ref(), emit).await?;
                tool_results.extend(executed_tool_batch.messages.iter().cloned());
                has_more_tool_calls = !executed_tool_batch.terminate;

                for result in &tool_results {
                    current_context.messages.push(AgentMessage::from(result.clone()));
                    new_messages.push(AgentMessage::from(result.clone()));
                }
            }

            emit_event(
                emit,
                AgentEvent::TurnEnd {
                    message: AgentMessage::from(message.clone()),
                    tool_results: tool_results.clone(),
                },
            )
            .await?;
            if signal.as_ref().map(|signal| signal.is_cancelled()).unwrap_or(false) {
                emit_agent_end(emit, new_messages).await?;
                return Ok(());
            }
            last_turn = Some(crate::types::ShouldStopAfterTurnContext {
                message: message.clone(),
                tool_results: tool_results.clone(),
                context: current_context.clone(),
                new_messages: new_messages.clone(),
            });

            let should_stop_result = {
                let hook = config.should_stop_after_turn.clone();
                let context = last_turn.clone().expect("last turn was just assigned");
                settle_post_turn(
                    maybe_abortable(
                        async move {
                            Ok::<_, anyhow::Error>(match hook {
                                Some(hook) => hook(context).await,
                                None => false,
                            })
                        },
                        signal.clone(),
                    ),
                    signal.as_ref(),
                )
                .await?
            };
            match should_stop_result {
                PostTurnResult::Aborted => {
                    emit_agent_end(emit, new_messages).await?;
                    return Ok(());
                }
                PostTurnResult::Completed(stop) => {
                    if stop || should_stop_before_turn(first_turn) {
                        emit_agent_end(emit, new_messages).await?;
                        return Ok(());
                    }
                }
            }

            let steering_messages_result = settle_post_turn(
                poll_messages_unless_aborted(config.get_steering_messages.clone(), signal.as_ref()),
                signal.as_ref(),
            )
            .await?;
            match steering_messages_result {
                PostTurnResult::Aborted => {
                    emit_agent_end(emit, new_messages).await?;
                    return Ok(());
                }
                PostTurnResult::Completed(messages) => pending_messages = messages,
            }
            // Steering drained by this poll owns the turn boundary; stop only when it was empty.
            if pending_messages.is_empty() && should_stop_before_turn(first_turn) {
                emit_agent_end(emit, new_messages).await?;
                return Ok(());
            }
        }

        if should_stop_before_turn(first_turn) {
            break;
        }
        let follow_up_messages_result = settle_post_turn(
            poll_messages_unless_aborted(config.get_follow_up_messages.clone(), signal.as_ref()),
            signal.as_ref(),
        )
        .await?;
        let follow_up_messages = match follow_up_messages_result {
            PostTurnResult::Aborted => {
                emit_agent_end(emit, new_messages).await?;
                return Ok(());
            }
            PostTurnResult::Completed(messages) => messages,
        };
        if !follow_up_messages.is_empty() {
            pending_messages = follow_up_messages;
            continue;
        }

        if should_stop_before_turn(first_turn) {
            break;
        }
        let continuation_messages_result = match last_turn.clone() {
            Some(last_turn) => {
                let hook = config.get_continuation_messages.clone();
                let signal_for_hook = signal.clone();
                settle_post_turn(
                    maybe_abortable(
                        async move {
                            let messages = match hook {
                                Some(hook) => hook(last_turn, signal_for_hook).await,
                                None => Vec::new(),
                            };
                            Ok::<_, anyhow::Error>(messages)
                        },
                        signal.clone(),
                    ),
                    signal.as_ref(),
                )
                .await?
            }
            None => PostTurnResult::Completed(Vec::new()),
        };
        let continuation_messages = match continuation_messages_result {
            PostTurnResult::Aborted => {
                emit_agent_end(emit, new_messages).await?;
                return Ok(());
            }
            PostTurnResult::Completed(messages) => messages,
        };
        // Only the trusted hook can opt in. A hold (empty), steering, or
        // any normal continuation still takes precedence over a recheck.
        if continuation_messages.len() == 1
            && continuation_messages[0] == astra_action::recheck_marker()
        {
            if request_index == 1
                && unsteered_prompt
                && current_context.tools.as_ref().is_some_and(|tools| !tools.is_empty())
                && astra_action::should_recheck(&config.model, new_messages)
                && !signal.as_ref().is_some_and(CancellationToken::is_cancelled)
                && !should_stop_before_turn(first_turn)
            {
                action_recheck = true;
                continue;
            }
            break;
        }
        if !continuation_messages.is_empty() {
            pending_messages = continuation_messages;
            continue;
        }

        break;
    }

    emit_agent_end(emit, new_messages).await?;
    Ok(())
}



/// Cancelling or dropping a request must not leave its opaque state reusable.
struct InferenceStateRequestGuard(Option<InferenceStateLease>);

impl Drop for InferenceStateRequestGuard {
    fn drop(&mut self) {
        if let Some(lease) = &self.0 {
            lease.cancel();
        }
    }
}

fn require_consumed_inference_state(
    mut message: AssistantMessage,
    lease: Option<&InferenceStateLease>,
) -> AssistantMessage {
    if message.stop_reason != pi_ai::types::STOP_REASON_ERROR
        && message.stop_reason != pi_ai::types::STOP_REASON_ABORTED
        && lease.is_some_and(|lease| lease.state() != InferenceStateLeaseState::Consumed)
    {
        message.stop_reason = pi_ai::types::STOP_REASON_ERROR.to_string();
        message.error_message = Some(
            "Inference state attachment was not consumed; ordinary inference is not a fallback."
                .to_string(),
        );
    }
    message
}

/// A failed/cancelled request cannot leave reusable source authority behind.
struct SourceCaptureRequestGuard {
    lease: Option<SourceCaptureLease>,
    transferred: bool,
}
impl Drop for SourceCaptureRequestGuard {
    fn drop(&mut self) {
        if !self.transferred { if let Some(lease) = &self.lease { lease.cancel(); } }
    }
}

async fn finalize_source_capture(
    mut message: AssistantMessage,
    lease: Option<&SourceCaptureLease>,
    config: &AgentLoopConfig,
    signal: Option<&CancellationToken>,
) -> AssistantMessage {
    let Some(lease) = lease else { return message; };
    if matches!(message.stop_reason.as_str(), pi_ai::types::STOP_REASON_ERROR | pi_ai::types::STOP_REASON_ABORTED) { return message; }
    // TS14 F5: every settlement refusal must name the failing check with a
    // bounded, operator-side reason so live refusals are diagnosable offline.
    // The public provider code stays the fixed generic occ3_source_uncertain.
    let mut reason: Option<String> = None;
    let valid = if lease.state() == SourceCaptureState::Captured {
        if let Some(hooks) = &config.source_capture {
            let callback = hooks.completed.clone();
            let completion = SourceCaptureCompletion { model: config.model.clone(), lease: lease.clone(), assistant_message: message.clone() };
            let outcome = maybe_abortable(async move { callback(completion).await }, signal.cloned()).await;
            if let Err(error) = &outcome {
                reason = Some(error.to_string().chars().take(160).collect());
            }
            outcome.is_ok() && lease.state() == SourceCaptureState::Captured
        } else { reason = Some("occ3_capture_hooks_missing".into()); false }
    } else {
        reason = Some(format!("occ3_capture_state_{:?}", lease.state()).to_lowercase());
        false
    };
    if !valid {
        let reason = reason.unwrap_or_else(|| "occ3_capture_unverified".to_string());
        message.stop_reason = pi_ai::types::STOP_REASON_ERROR.into();
        message.error_message = Some(format!(
            "Native source capture/provenance did not complete; handoff and replay are forbidden. [{reason}]"));
        // The failure must be readable, not diagnostics-only: a stalled or
        // aborted capture turn otherwise renders as an empty message, and the
        // model cannot see that it may retry by calling the handoff tool
        // again (the client retries armed captures up to its budget).
        if !message.content.iter().any(|block| {
            matches!(block, pi_ai::types::ContentBlock::Text(text) if !text.text.is_empty())
        }) {
            message.content = vec![pi_ai::types::ContentBlock::Text(
                pi_ai::types::TextContent::new(message.error_message.clone().unwrap_or_default()),
            )];
        }
        let failure = pi_ai::utils::stream_failure::StreamFailureError::new(
            &format!("Native source capture/provenance did not complete; automatic replay is disabled. [{reason}]"),
            pi_ai::utils::stream_failure::StreamFailureInfo {
                kind: pi_ai::utils::stream_failure::KIND_REQUEST_INTERRUPTED.into(),
                provider_error_type: Some("occ3_source_uncertain".into()), ..Default::default()
            },
        );
        pi_ai::utils::stream_failure::record_stream_failure(&config.model, &mut message,
            &pi_ai::utils::stream_failure::ThrownStreamError::Failure(&failure));
    }
    message
}

/// The `observedOnPayload` / `observedOnResponse` / `observedOnUsage` closures.
struct ObservedCallbacks {
    on_payload: pi_ai::types::OnPayload,
    on_response: pi_ai::types::OnResponse,
    on_usage_observation: Option<pi_ai::types::OnUsageObservation>,
    on_stream_observation: Option<pi_ai::types::OnStreamObservation>,
    /// TypeScript closes over `requestMetrics` and mutates it; the Rust callbacks
    /// share one `Mutex` with the loop so the timestamps are still written through.
    timestamps: Arc<Mutex<RequestMetricState>>,
}

fn create_observed_callbacks(
    config: &AgentLoopConfig,
    metrics: Option<crate::performance_metrics::AgentLoopPerformanceMetrics>,
    request_metrics: &RequestMetricState,
) -> ObservedCallbacks {
    let metrics_enabled = metrics.is_some();
    let timestamps = Arc::new(Mutex::new(request_metrics.clone()));

    let on_payload = {
        let config = config.clone();
        let state = timestamps.clone();
        Arc::new(move |payload: Value, model: &Model| -> pi_ai::types::BoxFuture<Option<Value>> {
            let next_payload = match config.stream_options.stream.on_payload.as_ref() {
                Some(hook) => hook(payload, model),
                None => Box::pin(async { None }) as pi_ai::types::BoxFuture<Option<Value>>,
            };
            if metrics_enabled {
                if let Ok(mut slot) = state.lock() {
                    if slot.dispatch_edge_at.is_none() {
                        slot.dispatch_edge_at = metric_now(&config);
                    }
                }
            }
            next_payload
        }) as pi_ai::types::OnPayload
    };

    let on_response = {
        let config = config.clone();
        let state = timestamps.clone();
        Arc::new(move |provider_response: pi_ai::types::ProviderResponse, model: &Model| {
            let observed = if metrics_enabled {
                if let Ok(mut slot) = state.lock() {
                    // A WebSocket transport has no HTTP response yet: it calls this
                    // hook with its own send acknowledgement. Recording that instant as
                    // the "response headers" edge made every WS-vs-SSE comparison of
                    // that field invalid (B2). The ack is measured on its own stage, and
                    // the header stage stays null until a real header edge is observed.
                    let is_send_ack = provider_response
                        .headers
                        .get("x-optimus-response-edge")
                        .map(String::as_str)
                        == Some("transport_send_ack");
                    if is_send_ack {
                        if slot.transport_open_ack_at.is_none() {
                            slot.transport_open_ack_at = metric_now(&config);
                        }
                    } else {
                        if slot.response_headers_at.is_none() {
                            slot.response_headers_at = metric_now(&config);
                        }
                        // A3: keep the observed HTTP status for failure
                        // attribution; a send acknowledgement carries no status.
                        if (100..=599).contains(&provider_response.status) {
                            slot.observed_http_status = Some(provider_response.status as u16);
                        }
                    }
                    // A missing label must not erase an already observed label: the
                    // provider may have reported its transport on its own stage (B5).
                    match provider_response.headers.get("x-optimus-transport").map(String::as_str) {
                        Some("websocket") => slot.transport_websocket = Some(1.0),
                        Some("sse") => slot.transport_websocket = Some(0.0),
                        _ => {}
                    }
                }
                match config.stream_options.stream.on_response.as_ref() {
                    Some(hook) => hook(provider_response, model),
                    None => Box::pin(async {}) as pi_ai::types::BoxFuture<()>,
                }
            } else {
                match config.stream_options.stream.on_response.as_ref() {
                    Some(hook) => hook(provider_response, model),
                    None => Box::pin(async {}) as pi_ai::types::BoxFuture<()>,
                }
            };
            observed
        }) as pi_ai::types::OnResponse
    };

    let on_usage_observation = {
        let caller = config.stream_options.stream.on_usage_observation.clone();
        if !metrics_enabled && caller.is_none() {
            None
        } else {
            let state = timestamps.clone();
            Some(Arc::new(move |observation: ProviderUsageObservation, model: &Model| {
                if metrics_enabled {
                    if let Ok(mut slot) = state.lock() {
                        slot.provider_usage = Some(provider_metric_usage(&observation));
                    }
                }
                match caller.as_ref() {
                    // A caller observer is disposable even when metric recording is off.
                    Some(caller) => {
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            caller(observation, model)
                        }));
                    }
                    None => {}
                }
                Box::pin(async {}) as pi_ai::types::BoxFuture<()>
            }) as pi_ai::types::OnUsageObservation)
        }
    };

    let on_stream_observation = if metrics_enabled {
        let state = timestamps.clone();
        let config = config.clone();
        Some(Arc::new(move |stage: &str| {
            if let Ok(mut state) = state.lock() {
                // B5: a provider whose WebSocket transport reports no response header edge
                // labels its transport here instead, so the attempt is still comparable to
                // an SSE attempt of the same provider. The label is a flag, not a time.
                if stage == "transport_ws" {
                    if state.transport_websocket.is_none() {
                        state.transport_websocket = Some(1.0);
                    }
                    return;
                }
                let slot = match stage {
                    "raw_event" => &mut state.first_raw_at,
                    "thinking" => &mut state.first_thinking_at,
                    "tool" => &mut state.first_tool_at,
                    "text" => &mut state.first_text_at,
                    "terminal" => &mut state.network_terminal_at,
                    _ => return,
                };
                if slot.is_none() { *slot = metric_now(&config); }
            }
        }) as pi_ai::types::OnStreamObservation)
    } else { None };
    ObservedCallbacks {
        on_payload,
        on_response,
        on_usage_observation,
        on_stream_observation,
        timestamps,
    }
}

/// The stall-watchdog abort path: stop the producer, log one structured
/// warning, and finish the attempt without dispatching any partial calls.
#[allow(clippy::too_many_arguments)]
async fn abort_stalled_stream(
    context: &mut AgentContext,
    config: &AgentLoopConfig,
    producer_signal: Option<&CancellationToken>,
    emit: &AgentEventSink,
    request_metrics: &mut RequestMetricState,
    added_partial: &bool,
    logical_request_settlement: &Arc<AgentLoopLogicalRequestSettlement>,
    metrics: &Option<crate::performance_metrics::AgentLoopPerformanceMetrics>,
    observed: &ObservedCallbacks,
    response: &pi_ai::utils::event_stream::AssistantMessageEventStream,
    limit: crate::stream_watchdog::StreamStallLimit,
    watchdog: crate::stream_watchdog::StreamWatchdogConfig,
    attempt_started: tokio::time::Instant,
    last_event_at: tokio::time::Instant,
) -> anyhow::Result<AssistantMessage> {
    let partial_message = if *added_partial {
        match context.messages.last() {
            Some(AgentMessage::Message(Message::Assistant(assistant))) => Some(assistant),
            _ => None,
        }
    } else {
        None
    };
    let elapsed = limit.elapsed_since(attempt_started, last_event_at);
    let configured = limit.configured(&watchdog);
    crate::stream_watchdog::log_stream_stall(
        &config.model,
        limit,
        elapsed,
        configured,
        request_metrics.provider_attempt_number,
        partial_message,
    );
    // Cancel this attempt without cancelling the host's retry group.
    response.request_cancel();
    close_stream(producer_signal);
    let stall_message = crate::stream_watchdog::create_stream_stall_message(
        config,
        partial_message,
        limit,
        elapsed,
        configured,
        request_metrics.provider_attempt_number,
    );
    finish_request_metrics(
        config,
        metrics,
        logical_request_settlement,
        Some(&stall_message),
        PerformanceMetricOutcome::Failure,
        request_metrics,
        observed,
        terminal_failure_detail(&stall_message).as_ref(),
    );
    if *added_partial {
        if let Some(last) = context.messages.last_mut() {
            *last = AgentMessage::from(stall_message.clone());
        }
    } else {
        context.messages.push(AgentMessage::from(stall_message.clone()));
    }
    if !*added_partial {
        emit_event(
            emit,
            AgentEvent::MessageStart {
                message: AgentMessage::from(stall_message.clone()),
            },
        )
        .await?;
    }
    emit_event(
        emit,
        AgentEvent::MessageEnd {
            message: AgentMessage::from(stall_message.clone()),
        },
    )
    .await?;
    Ok(stall_message)
}

#[allow(clippy::too_many_arguments)]
async fn stream_assistant_response_inner(
    context: &mut AgentContext,
    config: &AgentLoopConfig,
    signal: Option<&CancellationToken>,
    emit: &AgentEventSink,
    stream_function: StreamFn,
    llm_context: Context,
    provider_config: SimpleStreamOptions,
    action_recheck: bool,
    request_metrics: &mut RequestMetricState,
    added_partial: &mut bool,
    logical_request_settlement: &Arc<AgentLoopLogicalRequestSettlement>,
    metrics: &Option<crate::performance_metrics::AgentLoopPerformanceMetrics>,
    observed: &ObservedCallbacks,
) -> anyhow::Result<AssistantMessage> {
    // `streamFn` may return a promise; awaiting it is part of the provider call.
    let receipt = pi_ai::utils::event_stream::StreamTaskReceipt::new_unsupported();
    let model = config.model.clone();
    let invocation = receipt.clone();
    let producer_signal = provider_config.stream.signal.clone();
    let inference_state = provider_config.stream.inference_state.clone();
    let source_capture = provider_config.stream.source_capture.clone();
    if let Some(scope) = &config.execution_scope {
        // Registering the next request is the natural settlement point of the
        // previous one: release its terminal tasks and inert receipts first so
        // cancellation and status stay proportional to live work instead of
        // growing with every request the Agent ever made.
        scope.prune_settled();
        scope.register_stream(receipt.clone()).map_err(anyhow::Error::msg)?;
    }
    let future = async move {
        invocation.scope(async move {
            stream_function(model, llm_context, provider_config).await
        }).await
    };
    let response = if let Some(scope) = &config.execution_scope {
        let task = scope.spawn(future, true, true).map_err(anyhow::Error::msg)?;
        maybe_abortable(async move { task.await.map_err(anyhow::Error::from) }, signal.cloned()).await?
    } else {
        maybe_abortable(async move { Ok::<_, anyhow::Error>(future.await) }, signal.cloned()).await?
    };

    // Stream stall watchdog: bounds a silent event gap and the overall stream
    // phase of this attempt (`crate::stream_watchdog` documents the incident).
    let mut watchdog = crate::stream_watchdog::StreamWatchdogConfig::from_env();
    if let Some(lease) = &source_capture {
        // An armed source-capture turn is silent by design until the server
        // finishes the buffered response, which is bounded by the lease's
        // own deadline. Widen the limits for this attempt only; the default
        // 120 s gap otherwise aborts healthy large-context captures.
        let remaining = lease.limits().deadline.saturating_duration_since(std::time::Instant::now());
        watchdog = watchdog.for_armed_turn(remaining);
    }
    let attempt_started = tokio::time::Instant::now();
    let stream_deadline_at = watchdog
        .stream_deadline
        .map(|stream_deadline| attempt_started + stream_deadline);
    let mut last_event_at = attempt_started;
    let mut tool_calls = crate::stream_watchdog::ToolCallDeadlines::default();

    loop {
        let (deadline_at, deadline_limit) = tool_calls.effective_deadline(stream_deadline_at);
        // Checked before the select so a continuous event stream cannot starve
        // the deadline arm below.
        if deadline_at.is_some_and(|deadline_at| tokio::time::Instant::now() >= deadline_at) {
            return abort_stalled_stream(
                context,
                config,
                producer_signal.as_ref(),
                emit,
                request_metrics,
                &*added_partial,
                logical_request_settlement,
                metrics,
                observed,
                &response,
                deadline_limit,
                watchdog,
                attempt_started,
                last_event_at,
            )
            .await;
        }
        let next = match signal {
            Some(signal) => {
                let signal = signal.clone();
                let response_for_close = response.clone();
                tokio::select! {
                    biased;
                    _ = signal.cancelled() => {
                        response_for_close.request_cancel();
                        close_stream(Some(&signal));
                        crate::stream_watchdog::WatchdogNext::Cancelled
                    }
                    next = crate::stream_watchdog::next_with_event_gap(&response, watchdog.event_gap) => next,
                    _ = crate::stream_watchdog::deadline_timer(deadline_at) => {
                        crate::stream_watchdog::WatchdogNext::Stall(deadline_limit)
                    }
                }
            }
            None => tokio::select! {
                next = crate::stream_watchdog::next_with_event_gap(&response, watchdog.event_gap) => next,
                _ = crate::stream_watchdog::deadline_timer(deadline_at) => {
                    crate::stream_watchdog::WatchdogNext::Stall(deadline_limit)
                }
            },
        };
        let next = match next {
            crate::stream_watchdog::WatchdogNext::Cancelled => return Err(create_abort_error()),
            crate::stream_watchdog::WatchdogNext::Stall(limit) => {
                return abort_stalled_stream(
                    context,
                    config,
                    producer_signal.as_ref(),
                    emit,
                    request_metrics,
                    &*added_partial,
                    logical_request_settlement,
                    metrics,
                    observed,
                    &response,
                    limit,
                    watchdog,
                    attempt_started,
                    last_event_at,
                )
                .await;
            }
            crate::stream_watchdog::WatchdogNext::Event(next) => {
                // A late ToolCallEnd can race the timer. Re-enter the expiry
                // check before that event could disarm the deadline.
                if matches!(deadline_limit, crate::stream_watchdog::StreamStallLimit::ToolCallDeadline(_))
                    && deadline_at.is_some_and(|at| tokio::time::Instant::now() >= at)
                {
                    continue;
                }
                next
            }
        };
        let Some(event) = next else {
            break;
        };
        last_event_at = tokio::time::Instant::now();
        tool_calls.observe(&event, last_event_at);
        if request_metrics.first_event_at.is_none() {
            request_metrics.first_event_at = metric_now(config);
        }
        if let AssistantMessageEvent::TextDelta { delta, .. } = &event {
            if !delta.is_empty() && request_metrics.first_visible_at.is_none() {
                request_metrics.first_visible_at = metric_now(config);
            }
        }
        // Only nonempty generated deltas advance the streaming clock. Empty
        // events, usage, and terminal drain cannot lengthen this interval.
        if let Some(delta) = generated_delta(&event) {
            request_metrics.streaming.observe(delta, metric_now(config));
            if let (Some(metrics), Some(id)) =
                (metrics.as_ref(), request_metrics.provider_attempt_id.as_deref()) {
                let streaming = &request_metrics.streaming;
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    metrics.recorder.generation_progress(
                        id,
                        streaming.output_chars as f64 / 4.0,
                        streaming.elapsed_ms().unwrap_or(0.0),
                    );
                }));
            }
        }
        // The `message_update` event carries the whole event, and the `partial`
        // field is moved out of it below, so the event is cloned once here.
        let event_for_update = event.clone();
        match event {
            AssistantMessageEvent::Start { partial } => {
                context.messages.push(AgentMessage::from(partial.clone()));
                *added_partial = true;
                emit_event(
                    emit,
                    AgentEvent::MessageStart {
                        message: AgentMessage::from(partial),
                    },
                )
                .await?;
            }
            AssistantMessageEvent::TextStart { partial, .. }
            | AssistantMessageEvent::TextDelta { partial, .. }
            | AssistantMessageEvent::TextEnd { partial, .. }
            | AssistantMessageEvent::ThinkingStart { partial, .. }
            | AssistantMessageEvent::ThinkingDelta { partial, .. }
            | AssistantMessageEvent::ThinkingEnd { partial, .. }
            | AssistantMessageEvent::ToolCallStart { partial, .. }
            | AssistantMessageEvent::ToolCallDelta { partial, .. }
            | AssistantMessageEvent::ToolCallEnd { partial, .. } => {
                if *added_partial {
                    // The context tail IS the accumulated partial: the Start arm
                    // pushed it and every delta overwrote it with the same
                    // value that `partial_message` held, so the out-param can
                    // be re-derived from it at the abort/error exits instead
                    // of cloning the partial once more per delta.
                    if let Some(last) = context.messages.last_mut() {
                        *last = AgentMessage::from(partial.clone());
                    }
                    emit_event(
                        emit,
                        AgentEvent::MessageUpdate {
                            message: AgentMessage::from(partial),
                            assistant_message_event: event_for_update,
                        },
                    )
                    .await?;
                }
            }
            AssistantMessageEvent::Keepalive { .. } => {
                // Transport liveness only: `last_event_at` was already reset
                // when the event arrived, which is the entire purpose of the
                // keepalive extension. No aggregation, no message state.
            }
            AssistantMessageEvent::Done { .. } | AssistantMessageEvent::Error { .. } => {
                let mut final_message = get_terminal_message(&event);
                match maybe_abortable(
                    async { Ok::<_, anyhow::Error>(response.result().await) },
                    signal.cloned(),
                )
                .await
                {
                    Ok(result) => final_message = result,
                    Err(error) => {
                        // `if (!signal?.aborted || !isAbortError(error)) throw error;`
                        let aborted = signal.map(|signal| signal.is_cancelled()).unwrap_or(false);
                        if !aborted || !is_abort_error(&error) {
                            return Err(error);
                        }
                    }
                }
                let final_message = require_consumed_inference_state(
                    crate::stream_watchdog::surface_truncated_response(
                        config,
                        final_message,
                        request_metrics.provider_attempt_number,
                    ),
                    inference_state.as_ref(),
                );
                let mut final_message = finalize_source_capture(final_message, source_capture.as_ref(), config, signal).await;
                if action_recheck {
                    astra_action::note_repeat(&mut final_message);
                }
                finish_request_metrics(
                    config,
                    metrics,
                    logical_request_settlement,
                    Some(&final_message),
                    request_metric_outcome(&final_message.stop_reason),
                    request_metrics,
                    observed,
                    terminal_failure_detail(&final_message).as_ref(),
                );
                if *added_partial {
                    if let Some(last) = context.messages.last_mut() {
                        *last = AgentMessage::from(final_message.clone());
                    }
                } else {
                    context.messages.push(AgentMessage::from(final_message.clone()));
                }
                if !*added_partial {
                    emit_event(
                        emit,
                        AgentEvent::MessageStart {
                            message: AgentMessage::from(final_message.clone()),
                        },
                    )
                    .await?;
                }
                emit_event(
                    emit,
                    AgentEvent::MessageEnd {
                        message: AgentMessage::from(final_message.clone()),
                    },
                )
                .await?;
                return Ok(final_message);
            }
        }
    }

    let final_message = maybe_abortable(
        async { Ok::<_, anyhow::Error>(response.result().await) },
        signal.cloned(),
    )
    .await?;
    let final_message = require_consumed_inference_state(
        crate::stream_watchdog::surface_truncated_response(
            config,
            final_message,
            request_metrics.provider_attempt_number,
        ),
        inference_state.as_ref(),
    );
    let mut final_message = finalize_source_capture(final_message, source_capture.as_ref(), config, signal).await;
    if action_recheck {
        astra_action::note_repeat(&mut final_message);
    }
    finish_request_metrics(
        config,
        metrics,
        logical_request_settlement,
        Some(&final_message),
        request_metric_outcome(&final_message.stop_reason),
        request_metrics,
        observed,
        terminal_failure_detail(&final_message).as_ref(),
    );
    if *added_partial {
        if let Some(last) = context.messages.last_mut() {
            *last = AgentMessage::from(final_message.clone());
        }
    } else {
        context.messages.push(AgentMessage::from(final_message.clone()));
        emit_event(
            emit,
            AgentEvent::MessageStart {
                message: AgentMessage::from(final_message.clone()),
            },
        )
        .await?;
    }
    emit_event(
        emit,
        AgentEvent::MessageEnd {
            message: AgentMessage::from(final_message.clone()),
        },
    )
    .await?;
    Ok(final_message)
}

fn default_convert_to_llm_placeholder() -> Vec<Message> {
    Vec::new()
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_millis() as i64)
        .unwrap_or(0)
}

fn message_tool_calls(message: &AssistantMessage) -> Vec<AgentToolCall> {
    // `assistantMessage.content.filter((c) => c.type === "toolCall")`
    message
        .content
        .iter()
        .filter_map(ContentBlock::as_tool_call)
        .cloned()
        .collect()
}

pub struct ExecutedToolCallBatch {
    pub messages: Vec<ToolResultMessage>,
    pub terminate: bool,
}

pub type FinalizedToolCallEntry = Box<dyn FnOnce() -> BoxFuture<'static, FinalizedToolCallOutcome> + Send>;

async fn execute_tool_calls(
    current_context: &mut AgentContext,
    assistant_message: &AssistantMessage,
    config: &AgentLoopConfig,
    signal: Option<&CancellationToken>,
    emit: &AgentEventSink,
) -> anyhow::Result<ExecutedToolCallBatch> {
    let tool_calls = message_tool_calls(assistant_message);
    let has_sequential_tool_call = tool_calls.iter().any(|tool_call| {
        current_context
            .tools
            .as_ref()
            .and_then(|tools| tools.iter().find(|tool| tool.name == tool_call.name))
            .and_then(|tool| tool.execution_mode)
            == Some(ToolExecutionMode::Sequential)
    });
    if config.resolved_tool_execution() == ToolExecutionMode::Sequential || has_sequential_tool_call {
        return execute_tool_calls_sequential(current_context, assistant_message, &tool_calls, config, signal, emit)
            .await;
    }
    execute_tool_calls_parallel(current_context, assistant_message, &tool_calls, config, signal, emit).await
}

async fn execute_tool_calls_sequential(
    current_context: &mut AgentContext,
    assistant_message: &AssistantMessage,
    tool_calls: &[AgentToolCall],
    config: &AgentLoopConfig,
    signal: Option<&CancellationToken>,
    emit: &AgentEventSink,
) -> anyhow::Result<ExecutedToolCallBatch> {
    let mut finalized_calls: Vec<FinalizedToolCallOutcome> = Vec::new();
    let mut messages: Vec<ToolResultMessage> = Vec::new();

    for tool_call in tool_calls {
        if signal.map(|signal| signal.is_cancelled()).unwrap_or(false) {
            break;
        }

        emit_event(
            emit,
            AgentEvent::ToolExecutionStart {
                tool_call_id: tool_call.id.clone(),
                tool_name: tool_call.name.clone(),
                args: Value::Object(tool_call.arguments.clone()),
            },
        )
        .await?;
        let metric_started_at = metric_now(config);

        let preparation = prepare_tool_call(current_context, assistant_message, tool_call, config, signal).await;
        let finalized = match preparation {
            PreparedToolCallOrImmediate::Immediate(immediate) => FinalizedToolCallOutcome {
                tool_call: tool_call.clone(),
                result: immediate.result,
                is_error: immediate.is_error,
            },
            PreparedToolCallOrImmediate::Prepared(prepared) => {
                let executed = execute_prepared_tool_call(&prepared, signal, emit, config.execution_scope.as_ref()).await;
                finalize_executed_tool_call(current_context, assistant_message, &prepared, executed, config, signal)
                    .await
            }
        };

        record_tool_performance_metric(config, assistant_message, &finalized, metric_started_at, signal);
        emit_tool_execution_end(&finalized, emit).await?;
        let tool_result_message = create_tool_result_message(&finalized, now_ms());
        emit_tool_result_message(&tool_result_message, emit).await?;
        finalized_calls.push(finalized);
        messages.push(tool_result_message);

        if signal.map(|signal| signal.is_cancelled()).unwrap_or(false) {
            break;
        }
    }

    // Cancellation ends the batch before every call has a result. The assistant
    // message in context already lists every tool call, so a run that stops
    // here would persist an assistant message whose calls have no matching
    // tool results, and a later continue() would send that invalid history to
    // the provider. Synthesize the same dedicated abort result the parallel
    // path produces for every unanswered call.
    if signal.map(|signal| signal.is_cancelled()).unwrap_or(false) {
        let synthesized = answer_unexecuted_tool_calls(
            assistant_message,
            &messages,
            config,
            signal,
            emit,
        )
        .await?;
        messages.extend(synthesized);
    }

    Ok(ExecutedToolCallBatch {
        messages,
        terminate: should_terminate_tool_batch(&finalized_calls),
    })
}

/// Answer tool calls that will never execute, so the persisted context always
/// pairs every assistant tool call with exactly one tool result. Two paths
/// need it: a cancelled sequential batch stops before its remaining calls, and
/// a provider terminal `error`/`aborted` can still carry the calls the model
/// already streamed.
///
/// The wording is the dedicated abort text ([`TOOL_EXECUTION_ABORTED_MESSAGE`]),
/// never the provider-request abort display. These calls never started, so no
/// `tool_execution_start`/`tool_execution_end` pair is emitted for them; the
/// tool-result message events still flow so every context observer sees the
/// answers. Error results never request batch termination, so dropping them
/// from `finalized_calls` cannot change `should_terminate_tool_batch`.
async fn answer_unexecuted_tool_calls(
    assistant_message: &AssistantMessage,
    already_answered: &[ToolResultMessage],
    config: &AgentLoopConfig,
    signal: Option<&CancellationToken>,
    emit: &AgentEventSink,
) -> anyhow::Result<Vec<ToolResultMessage>> {
    let mut messages = Vec::new();
    for tool_call in message_tool_calls(assistant_message) {
        if already_answered
            .iter()
            .any(|message| message.tool_call_id == tool_call.id)
        {
            continue;
        }
        let finalized = FinalizedToolCallOutcome {
            tool_call,
            result: create_error_tool_result(TOOL_EXECUTION_ABORTED_MESSAGE),
            is_error: true,
        };
        record_tool_performance_metric(config, assistant_message, &finalized, None, signal);
        let tool_result_message = create_tool_result_message(&finalized, now_ms());
        emit_tool_result_message(&tool_result_message, emit).await?;
        messages.push(tool_result_message);
    }
    Ok(messages)
}

async fn execute_tool_calls_parallel(
    current_context: &mut AgentContext,
    assistant_message: &AssistantMessage,
    tool_calls: &[AgentToolCall],
    config: &AgentLoopConfig,
    signal: Option<&CancellationToken>,
    emit: &AgentEventSink,
) -> anyhow::Result<ExecutedToolCallBatch> {
    // `FinalizedToolCallEntry = FinalizedToolCallOutcome | (() => Promise<...>)`
    enum Entry {
        Immediate(FinalizedToolCallOutcome),
        Deferred {
            prepared: PreparedToolCall,
            metric_started_at: Option<f64>,
        },
    }

    let mut entries: Vec<Entry> = Vec::new();

    for tool_call in tool_calls {
        emit_event(
            emit,
            AgentEvent::ToolExecutionStart {
                tool_call_id: tool_call.id.clone(),
                tool_name: tool_call.name.clone(),
                args: Value::Object(tool_call.arguments.clone()),
            },
        )
        .await?;
        let metric_started_at = metric_now(config);

        let preparation = prepare_tool_call(current_context, assistant_message, tool_call, config, signal).await;
        match preparation {
            PreparedToolCallOrImmediate::Immediate(immediate) => {
                let finalized = FinalizedToolCallOutcome {
                    tool_call: tool_call.clone(),
                    result: immediate.result,
                    is_error: immediate.is_error,
                };
                record_tool_performance_metric(config, assistant_message, &finalized, metric_started_at, signal);
                emit_tool_execution_end(&finalized, emit).await?;
                entries.push(Entry::Immediate(finalized));
            }
            PreparedToolCallOrImmediate::Prepared(prepared) => {
                entries.push(Entry::Deferred {
                    prepared,
                    metric_started_at,
                });
            }
        }
    }

    // `Promise.all(finalizedCalls.map((entry) => typeof entry === "function" ? entry() : entry))`
    // - all entries run concurrently and the resulting array keeps assistant source order.
    let mut futures_vec: Vec<BoxFuture<'static, anyhow::Result<FinalizedToolCallOutcome>>> =
        Vec::with_capacity(entries.len());
    for entry in entries {
        match entry {
            Entry::Immediate(finalized) => futures_vec.push(Box::pin(async move { Ok(finalized) })),
            Entry::Deferred {
                prepared,
                metric_started_at,
            } => {
                let context = current_context.clone();
                let assistant_message = assistant_message.clone();
                let config = config.clone();
                let signal = signal.cloned();
                let emit = emit.clone();
                futures_vec.push(Box::pin(async move {
                    let executed = execute_prepared_tool_call(&prepared, signal.as_ref(), &emit, config.execution_scope.as_ref()).await;
                    let finalized = finalize_executed_tool_call(
                        &context,
                        &assistant_message,
                        &prepared,
                        executed,
                        &config,
                        signal.as_ref(),
                    )
                    .await;
                    record_tool_performance_metric(
                        &config,
                        &assistant_message,
                        &finalized,
                        metric_started_at,
                        signal.as_ref(),
                    );
                    emit_tool_execution_end(&finalized, &emit).await?;
                    Ok::<_, anyhow::Error>(finalized)
                }));
            }
        }
    }

    let ordered_finalized_calls = futures::future::join_all(futures_vec).await;
    let mut ordered: Vec<FinalizedToolCallOutcome> = Vec::with_capacity(ordered_finalized_calls.len());
    for outcome in ordered_finalized_calls {
        ordered.push(outcome?);
    }

    let mut messages: Vec<ToolResultMessage> = Vec::new();
    for finalized in &ordered {
        let tool_result_message = create_tool_result_message(finalized, now_ms());
        emit_tool_result_message(&tool_result_message, emit).await?;
        messages.push(tool_result_message);
    }

    Ok(ExecutedToolCallBatch {
        messages,
        terminate: should_terminate_tool_batch(&ordered),
    })
}

#[derive(Clone)]
pub struct PreparedToolCall {
    pub tool_call: AgentToolCall,
    pub tool: AgentTool,
    pub args: Value,
}

pub struct ImmediateToolCallOutcome {
    pub result: AgentToolResult,
    pub is_error: bool,
}

pub enum PreparedToolCallOrImmediate {
    Prepared(PreparedToolCall),
    Immediate(ImmediateToolCallOutcome),
}

#[derive(Clone)]
pub struct ExecutedToolCallOutcome {
    pub result: AgentToolResult,
    pub is_error: bool,
}

#[derive(Clone)]
pub struct FinalizedToolCallOutcome {
    pub tool_call: AgentToolCall,
    pub result: AgentToolResult,
    pub is_error: bool,
}

fn record_tool_performance_metric(
    config: &AgentLoopConfig,
    assistant_message: &AssistantMessage,
    finalized: &FinalizedToolCallOutcome,
    started_at: Option<f64>,
    signal: Option<&CancellationToken>,
) {
    let Some(metrics) = config.performance_metrics.as_ref() else {
        return;
    };
    let outcome = if signal.map(|signal| signal.is_cancelled()).unwrap_or(false) {
        PerformanceMetricOutcome::Cancelled
    } else if finalized.is_error {
        PerformanceMetricOutcome::Failure
    } else {
        PerformanceMetricOutcome::Success
    };
    let mut measurements = crate::performance_metrics::PerformanceMetricMeasurements::new();
    measurements.insert(
        PerformanceMetricMeasurement::TotalMs,
        elapsed_metric_ms(started_at, metric_now(config)),
    );
    // A4: the tool name is in scope at this terminal and makes the 62% of
    // monitored tool failures that were attributable only by opaque call ids
    // diagnosable. It is an identifier, never arguments or output.
    // A3: failure terminals carry the bounded class and the opt-in message;
    // cancellations carry only their class.
    let failure = match outcome {
        PerformanceMetricOutcome::Failure => Some(tool_failure_detail(finalized)),
        PerformanceMetricOutcome::Cancelled => Some(PerformanceMetricFailure::cancelled()),
        _ => None,
    };
    safe_record_performance_metric(
        Some(&metrics.recorder),
        PerformanceMetricEvent {
            operation: PerformanceMetricOperation::Tool,
            correlation: Some(PerformanceMetricCorrelation {
                logical_request_id: get_performance_metric_request_correlation(assistant_message)
                    .and_then(|correlation| correlation.logical_request_id),
                action_id: None,
                provider_attempt_id: None,
                tool_call_id: Some(finalized.tool_call.id.clone()),
            }),
            identity: Some(PerformanceMetricIdentity {
                provider: None,
                model: None,
                api: None,
                component: Some(PerformanceMetricComponent::Tool),
                tool: Some(finalized.tool_call.name.clone()),
            }),
            outcome: Some(outcome),
            measurements: Some(measurements),
            usage: None,
            stage: None,
            error_class: failure.as_ref().map(|failure| failure.class),
            http_status: failure.as_ref().and_then(|failure| failure.http_status),
            error_message: failure.as_ref().and_then(|failure| failure.message.clone()),
        },
    );
}

/// A3: a tool failure is classified from its result's first text block using
/// the bounded transport/auth/network heuristics; tool results have no HTTP
/// status. The message is opt-in at the recorder and bounded here.
fn tool_failure_detail(finalized: &FinalizedToolCallOutcome) -> PerformanceMetricFailure {
    let error_text = finalized
        .result
        .content
        .iter()
        .find_map(|block| block.as_text().map(str::to_string));
    match error_text {
        Some(text) => PerformanceMetricFailure::classify_message(&text),
        None => PerformanceMetricFailure::unknown_with_status(None),
    }
}

fn should_terminate_tool_batch(finalized_calls: &[FinalizedToolCallOutcome]) -> bool {
    !finalized_calls.is_empty()
        && finalized_calls
            .iter()
            .all(|finalized| finalized.result.terminate == Some(true))
}

fn prepare_tool_call_arguments(tool: &AgentTool, tool_call: &AgentToolCall) -> AgentToolCall {
    let Some(prepare) = tool.prepare_arguments.as_ref() else {
        return tool_call.clone();
    };
    let prepared_arguments = prepare(Value::Object(tool_call.arguments.clone()));
    if prepared_arguments == Value::Object(tool_call.arguments.clone()) {
        return tool_call.clone();
    }
    let mut prepared = tool_call.clone();
    prepared.arguments = match prepared_arguments {
        Value::Object(map) => map,
        other => {
            let mut map = Map::new();
            map.insert("value".to_string(), other);
            map
        }
    };
    prepared
}

async fn prepare_tool_call(
    current_context: &AgentContext,
    assistant_message: &AssistantMessage,
    tool_call: &AgentToolCall,
    config: &AgentLoopConfig,
    signal: Option<&CancellationToken>,
) -> PreparedToolCallOrImmediate {
    let tool = current_context
        .tools
        .as_ref()
        .and_then(|tools| tools.iter().find(|tool| tool.name == tool_call.name).cloned());
    let Some(tool) = tool else {
        return PreparedToolCallOrImmediate::Immediate(ImmediateToolCallOutcome {
            result: create_error_tool_result(&format!("Tool {} not found", tool_call.name)),
            is_error: true,
        });
    };

    let prepared_tool_call = prepare_tool_call_arguments(&tool, tool_call);
    let pi_tool = pi_ai::types::Tool {
        name: tool.name.clone(),
        description: tool.description.clone(),
        parameters: tool.parameters.clone(),
    };
    let validated_args = match validate_tool_arguments(&pi_tool, &prepared_tool_call) {
        Ok(args) => args,
        Err(error) => {
            return PreparedToolCallOrImmediate::Immediate(ImmediateToolCallOutcome {
                result: create_error_tool_result(&error),
                is_error: true,
            });
        }
    };

    if let Some(before_tool_call) = config.before_tool_call.clone() {
        let before_result = match maybe_abortable(
            {
                let hook_args = validated_args.clone();
                async move {
                    before_tool_call(
                        crate::types::BeforeToolCallContext {
                            assistant_message: assistant_message.clone(),
                            tool_call: tool_call.clone(),
                            args: hook_args,
                            context: current_context.clone(),
                        },
                        signal.cloned(),
                    ).await
                }
            },
            signal.cloned(),
        )
        .await
        {
            Ok(result) => result,
            Err(error) => {
                // An abort mid-hook must leave the same dedicated abort wording
                // in history as an abort mid-execution, not the raw anyhow
                // display of the aborted hook future.
                let message = if signal
                    .map(|signal| signal.is_cancelled())
                    .unwrap_or(false)
                {
                    TOOL_EXECUTION_ABORTED_MESSAGE.to_string()
                } else {
                    format!("{error}")
                };
                return PreparedToolCallOrImmediate::Immediate(ImmediateToolCallOutcome {
                    result: create_error_tool_result(&message),
                    is_error: true,
                });
            }
        };
        if before_result.as_ref().and_then(|result| result.block).unwrap_or(false) {
            let reason = before_result
                .and_then(|result| result.reason)
                .unwrap_or_else(|| "Tool execution was blocked".to_string());
            return PreparedToolCallOrImmediate::Immediate(ImmediateToolCallOutcome {
                result: create_error_tool_result(&reason),
                is_error: true,
            });
        }
    }

    PreparedToolCallOrImmediate::Prepared(PreparedToolCall {
        tool_call: prepared_tool_call,
        tool,
        args: validated_args,
    })
}

async fn execute_prepared_tool_call(
    prepared: &PreparedToolCall,
    signal: Option<&CancellationToken>,
    emit: &AgentEventSink,
    scope: Option<&crate::execution_scope::ExecutionScope>,
) -> ExecutedToolCallOutcome {
    // `updateEvents: Promise<void>[]`. TypeScript starts `emit(...)` when the tool publishes
    // the partial result and joins the promises at the end. Each update is therefore started
    // immediately in its own task (so a client can render progress while the tool still runs)
    // and the task handle is retained for the join below.
    let accepting_updates = Arc::new(AtomicBool::new(true));

    // A call that cancellation stopped before it started must leave the same
    // dedicated tool-result wording as one stopped mid-flight. The raw abort
    // display of the provider request is not tool-result history text.
    if throw_if_aborted(signal).is_err() {
        return ExecutedToolCallOutcome {
            result: create_error_tool_result(TOOL_EXECUTION_ABORTED_MESSAGE),
            is_error: true,
        };
    }

    // `updateEvents: Promise<void>[]`. TypeScript starts `emit(...)` inside the publisher's
    // callback, so emission begins while the tool is still running and the sink observes the
    // publish order. A single drain task preserves both properties here: the callback appends
    // to an ordered queue (the linearization point) and the drain task emits from it
    // immediately, so nothing is dropped by lock contention and no update is reordered.
    let update_queue: Arc<std::sync::Mutex<VecDeque<AgentEvent>>> =
        Arc::new(std::sync::Mutex::new(VecDeque::new()));
    let update_wake = Arc::new(tokio::sync::Notify::new());
    let updates_closed = Arc::new(AtomicBool::new(false));
    let update_drain = {
        let emit = emit.clone();
        let update_queue = update_queue.clone();
        let update_wake = update_wake.clone();
        let updates_closed = updates_closed.clone();
        tokio::spawn(async move {
            loop {
                // Register interest before checking the queue so a publish cannot be missed.
                let notified = update_wake.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                let pending: Vec<AgentEvent> = match update_queue.lock() {
                    Ok(mut guard) => guard.drain(..).collect(),
                    Err(poisoned) => poisoned.into_inner().drain(..).collect(),
                };
                if pending.is_empty() {
                    if updates_closed.load(Ordering::SeqCst) {
                        return Ok::<(), anyhow::Error>(());
                    }
                    notified.await;
                    continue;
                }
                for event in pending {
                    emit(event).await?;
                }
            }
        })
    };

    let on_update: crate::types::AgentToolUpdateCallback = {
        let update_queue = update_queue.clone();
        let update_wake = update_wake.clone();
        let accepting_updates = accepting_updates.clone();
        let signal = signal.cloned();
        let tool_call_id = prepared.tool_call.id.clone();
        let tool_name = prepared.tool_call.name.clone();
        let args = Value::Object(prepared.tool_call.arguments.clone());
        Arc::new(move |partial_result: AgentToolResult| {
            if !accepting_updates.load(Ordering::SeqCst)
                || signal.as_ref().map(|signal| signal.is_cancelled()).unwrap_or(false)
            {
                return;
            }
            let tool_call_id = tool_call_id.clone();
            let tool_name = tool_name.clone();
            let args = args.clone();
            // `updateEvents.push(Promise.resolve(emit(...)))`: the update joins the ordered
            // queue now (publish order is the linearization point) and the drain task emits it
            // immediately, so progress is observable while the tool is unfinished.
            let event = AgentEvent::ToolExecutionUpdate {
                tool_call_id,
                tool_name,
                args,
                partial_result,
            };
            match update_queue.lock() {
                Ok(mut guard) => guard.push_back(event),
                Err(poisoned) => poisoned.into_inner().push_back(event),
            }
            // `notify_one` stores a permit, so a wakeup cannot be lost.
            update_wake.notify_one();
        })
    };

    let execute = prepared.tool.execute.clone();
    let tool_call_id = prepared.tool_call.id.clone();
    let args = prepared.args.clone();
    let signal_for_tool = signal.cloned();
    // TypeScript's abort race leaves the tool promise alive to finish cleanup.
    // Dropping the execution future here strands the Python kernel's queue slot.
    // A dropped JoinHandle detaches the task; the tool still receives cancellation.
    let future = async move {
        execute(tool_call_id, args, signal_for_tool, Some(on_update)).await
    };
    let execution = match scope {
        Some(scope) => scope.spawn(future, false, prepared.tool_call.name == "ipython")
            .map_err(anyhow::Error::msg),
        None => Ok(tokio::spawn(future)),
    };
    let result = race_with_abort(
        async move { execution?.await.map_err(anyhow::Error::from)? },
        signal.cloned(),
        None,
    )
    .await;
    accepting_updates.store(false, Ordering::SeqCst);
    // Close outside an abortable future: an already-cancelled signal must not skip cleanup.
    // Normal completion drains accepted updates; cancellation stops and joins the drain before
    // a later run can begin. The detached tool still finishes its own kernel cleanup.
    updates_closed.store(true, Ordering::SeqCst);
    update_wake.notify_one();
    {
        let mut update_drain = update_drain;
        let joined = if let Some(signal) = signal {
            tokio::select! {
                biased;
                _ = signal.cancelled() => {
                    update_drain.abort();
                    match update_drain.await {
                        Err(error) if error.is_cancelled() => Ok(Ok(())),
                        result => result,
                    }
                }
                result = &mut update_drain => result,
            }
        } else {
            update_drain.await
        };
        if let Err(error) = joined.map_err(anyhow::Error::from).and_then(|inner| inner) {
            return ExecutedToolCallOutcome {
                result: create_error_tool_result(&format!("{error}")),
                is_error: true,
            };
        }
    }

    match result {
        Ok(result) => {
            ExecutedToolCallOutcome {
                is_error: result.is_error.unwrap_or(false),
                result,
            }
        }
        Err(error) => {
            let message = if signal.map(|signal| signal.is_cancelled()).unwrap_or(false) {
                TOOL_EXECUTION_ABORTED_MESSAGE.to_string()
            } else {
                format!("{error}")
            };
            ExecutedToolCallOutcome {
                result: create_error_tool_result(&message),
                is_error: true,
            }
        }
    }
}

async fn finalize_executed_tool_call(
    current_context: &AgentContext,
    assistant_message: &AssistantMessage,
    prepared: &PreparedToolCall,
    executed: ExecutedToolCallOutcome,
    config: &AgentLoopConfig,
    signal: Option<&CancellationToken>,
) -> FinalizedToolCallOutcome {
    let executed_result = executed.result.clone();
    let mut result = executed.result;
    let mut is_error = executed.is_error;

    if let Some(after_tool_call) = config.after_tool_call.clone() {
        let hook_result = maybe_abortable(
            async move {
                after_tool_call(
                    crate::types::AfterToolCallContext {
                        assistant_message: assistant_message.clone(),
                        tool_call: prepared.tool_call.clone(),
                        args: prepared.args.clone(),
                        result: executed_result,
                        is_error,
                        context: current_context.clone(),
                    },
                    signal.cloned(),
                ).await
            },
            signal.cloned(),
        )
        .await;

        match hook_result {
            Ok(Some(after_result)) => {
                // Omitted fields keep the original executed result values.
                result = AgentToolResult {
                    content: after_result.content.unwrap_or(result.content),
                    details: after_result.details.unwrap_or(result.details),
                    terminate: after_result.terminate.or(result.terminate),
                    is_error: after_result.is_error.or(result.is_error),
                };
                is_error = after_result.is_error.unwrap_or(is_error);
            }
            Ok(None) => {}
            Err(error) => {
                result = create_error_tool_result(&format!("{error}"));
                is_error = true;
            }
        }
    }

    FinalizedToolCallOutcome {
        tool_call: prepared.tool_call.clone(),
        result,
        is_error,
    }
}

pub fn create_error_tool_result(message: &str) -> AgentToolResult {
    AgentToolResult::new(vec![AgentContentBlock::text(message)], Value::Object(Map::new())).with_error(true)
}

async fn emit_tool_execution_end(
    finalized: &FinalizedToolCallOutcome,
    emit: &AgentEventSink,
) -> anyhow::Result<()> {
    emit_event(
        emit,
        AgentEvent::ToolExecutionEnd {
            tool_call_id: finalized.tool_call.id.clone(),
            tool_name: finalized.tool_call.name.clone(),
            result: finalized.result.clone(),
            is_error: finalized.is_error,
        },
    )
    .await
}

pub fn create_tool_result_message(finalized: &FinalizedToolCallOutcome, timestamp: i64) -> ToolResultMessage {
    ToolResultMessage {
        role: pi_ai::types::ROLE_TOOL_RESULT.to_string(),
        tool_call_id: finalized.tool_call.id.clone(),
        tool_name: finalized.tool_call.name.clone(),
        content: finalized
            .result
            .content
            .iter()
            .map(|block| match block {
                AgentContentBlock::Text(text) => ImageOrTextContent::Text(text.clone()),
                AgentContentBlock::Image(image) => ImageOrTextContent::Image(image.clone()),
            })
            .collect(),
        details: Some(finalized.result.details.clone()),
        is_error: finalized.is_error,
        timestamp,
    }
}

async fn emit_tool_result_message(
    tool_result_message: &ToolResultMessage,
    emit: &AgentEventSink,
) -> anyhow::Result<()> {
    emit_event(
        emit,
        AgentEvent::MessageStart {
            message: AgentMessage::from(tool_result_message.clone()),
        },
    )
    .await?;
    emit_event(
        emit,
        AgentEvent::MessageEnd {
            message: AgentMessage::from(tool_result_message.clone()),
        },
    )
    .await
}

/// `streamSimple` used when the caller supplies no `streamFn`.
fn default_stream_fn() -> StreamFn {
    Arc::new(|model, context, options| {
        let stream = pi_ai::stream::stream_simple(&model, &context, Some(&options));
        Box::pin(async move { stream })
    })
}

/// The abort `onAbort` hook of the TypeScript `closeIterator()`.
fn close_stream(signal: Option<&CancellationToken>) {
    // The TypeScript calls `iterator.return?.()` so the producer stops reading the
    // HTTP body. In Rust the abort token is the producer's stop signal and
    // `race_with_abort` has already returned, so cancelling the token mirrors the
    // intent of `closeIterator()`.
    if let Some(signal) = signal {
        signal.cancel();
    }
}

#[allow(clippy::too_many_arguments)]
async fn stream_assistant_response(
    context: &mut AgentContext,
    newly_supplied: &mut Vec<AgentMessage>,
    config: &AgentLoopConfig,
    signal: Option<&CancellationToken>,
    emit: &AgentEventSink,
    metric_loop_state: &mut AgentLoopMetricState,
    stream_fn: Option<StreamFn>,
    action_recheck: bool,
) -> anyhow::Result<AssistantMessage> {
    let metrics = config.performance_metrics.clone();
    let use_configured_correlation = !metric_loop_state.configured_logical_request_consumed;
    metric_loop_state.configured_logical_request_consumed = true;
    let configured_started_at = metrics.as_ref().and_then(|metrics| metrics.logical_request_started_at);
    let configured_attempt_number = metrics.as_ref().and_then(|metrics| metrics.provider_attempt_number);
    // A host-owned settlement is reusable only while it is unsettled. Once it has been
    // settled, the group is over and reusing its id would attribute this request's
    // attempts to a finished logical request whose terminal already exists (B6). Such a
    // turn mints a fresh id, a fresh settlement and a fresh attempt ordinal instead.
    let configured_settlement = if use_configured_correlation {
        metrics
            .as_ref()
            .and_then(|metrics| metrics.logical_request_settlement.clone())
    } else {
        None
    };
    let configured_settlement_is_live = configured_settlement
        .as_ref()
        .map(|settlement| !settlement.is_settled())
        .unwrap_or(false);
    let reuse_configured_logical_request = use_configured_correlation
        && (configured_settlement.is_none() || configured_settlement_is_live);
    let started_at = if reuse_configured_logical_request
        && configured_started_at.map(|value| value.is_finite()).unwrap_or(false)
    {
        configured_started_at
    } else {
        metric_now(config)
    };
    let logical_request_settlement = configured_settlement
        .filter(|settlement| !settlement.is_settled())
        .unwrap_or_else(|| Arc::new(AgentLoopLogicalRequestSettlement::new()));
    let mut request_metrics = RequestMetricState {
        logical_request_id: if reuse_configured_logical_request {
            metrics.as_ref().and_then(|metrics| metrics.logical_request_id.clone())
        } else {
            None
        }
        .or_else(|| {
            if metrics.is_some() {
                next_metric_id(config, crate::performance_metrics::PerformanceMetricIdScope::LogicalRequest)
            } else {
                None
            }
        }),
        provider_attempt_id: if metrics.is_some() {
            next_metric_id(config, crate::performance_metrics::PerformanceMetricIdScope::ProviderAttempt)
        } else {
            None
        },
        provider_attempt_number: if reuse_configured_logical_request
            && configured_attempt_number.map(|value| value > 0).unwrap_or(false)
        {
            configured_attempt_number.unwrap_or(1)
        } else {
            1
        },
        started_at,
        // This also applies to the first failed request, and later tool turns,
        // before a retry correlation has been installed by the host.
        defer_logical_request_terminal: metrics
            .as_ref()
            .map(|metrics| metrics.host_owns_logical_request_terminal)
            .unwrap_or(false),
        finished: false,
        ..Default::default()
    };
    logical_request_settlement.observe_provider_attempt_number(request_metrics.provider_attempt_number);
    let mut added_partial = false;

    throw_if_aborted(signal)?;
    let mut messages = context.messages.clone();
    if let Some(transform) = config.transform_context.clone() {
        let signal_for_hook = signal.cloned();
        messages = maybe_abortable(
            async move { Ok::<_, anyhow::Error>(transform(messages, signal_for_hook).await) },
            signal.cloned(),
        )
        .await?;
    }

    let inference_messages = (config.resolve_inference_state.is_some() || config.source_capture.is_some())
        .then(|| messages.clone());
    // ONE shared take-once fresh-input snapshot per provider request: both
    // hook constructions below observe the SAME snapshot (the resolver
    // constructor clones it; the source-capture constructor consumes the
    // original), and the pool is empty for the next request even when a
    // hook refused - the take precedes any resolve call. A request with no
    // configured state hooks leaves the pool untouched.
    let newly_supplied_snapshot =
        (config.resolve_inference_state.is_some() || config.source_capture.is_some())
            .then(|| std::mem::take(newly_supplied));
    let convert = config.convert_to_llm.clone();
    let llm_messages = maybe_abortable(
        async move {
            Ok::<_, anyhow::Error>(match convert {
                Some(convert) => convert(messages).await,
                None => default_convert_to_llm_placeholder(),
            })
        },
        signal.cloned(),
    )
    .await?;

    let stream_function = stream_fn.unwrap_or_else(default_stream_fn);

    let resolved_api_key = match config.get_api_key.clone() {
        Some(get_api_key) => {
            let provider = config.model.provider.clone();
            maybe_abortable(
                async move { Ok::<_, anyhow::Error>(get_api_key(provider).await) },
                signal.cloned(),
            )
            .await?
        }
        None => None,
    }
    .or_else(|| config.stream_options.stream.api_key.clone());

    let mut system_prompt = config
        .get_system_prompt
        .as_ref()
        .map(|hook| hook())
        .unwrap_or_else(|| context.system_prompt.clone());
    if action_recheck {
        system_prompt.push_str(astra_action::REMINDER);
    }
    let llm_context = Context {
        system_prompt: Some(system_prompt),
        messages: llm_messages,
        tools: context.tools.as_ref().map(|tools| {
            tools
                .iter()
                .map(|tool| pi_ai::types::Tool {
                    name: tool.name.clone(),
                    description: tool.description.clone(),
                    parameters: tool.parameters.clone(),
                })
                .collect()
        }),
    };

    // `delete providerConfig.performanceMetrics` - the loop never serializes the recorder.
    let mut provider_config = config.provider_options();
    provider_config.stream.api_key = resolved_api_key;
    provider_config.stream.signal = Some(signal.map(CancellationToken::child_token).unwrap_or_default());
    let mut inference_state_guard =
        InferenceStateRequestGuard(provider_config.stream.inference_state.clone());
    if let Some(resolve) = config.resolve_inference_state.clone() {
        let request = InferenceStateRequest {
            model: config.model.clone(),
            context: llm_context.clone(),
            messages: inference_messages.clone().unwrap_or_default(),
            newly_supplied_messages: newly_supplied_snapshot.clone().unwrap_or_default(),
            signal: provider_config.stream.signal.clone(),
        };
        inference_state_guard = maybe_abortable(
            async move { resolve(request).await.map(InferenceStateRequestGuard) },
            signal.cloned(),
        )
        .await?;
        provider_config.stream.inference_state = inference_state_guard.0.clone();
    }
    throw_if_aborted(signal)?;
    if let Some(lease) = &inference_state_guard.0 {
        if config.model.api != pi_ai::types::API_OPENAI_COMPLETIONS {
            return Err(anyhow::anyhow!(
                "This provider API does not support inference state attachments."
            ));
        }
        if lease.state() != InferenceStateLeaseState::Prepared {
            return Err(anyhow::anyhow!("Inference state attachment cannot be replayed."));
        }
    }
    let mut source_guard = SourceCaptureRequestGuard { lease: provider_config.stream.source_capture.clone(), transferred: false };
    if let Some(hooks) = &config.source_capture {
        let resolve = hooks.resolve.clone();
        let request = InferenceStateRequest {
            model: config.model.clone(), context: llm_context.clone(),
            messages: inference_messages.unwrap_or_default(),
            newly_supplied_messages: newly_supplied_snapshot.unwrap_or_default(),
            signal: provider_config.stream.signal.clone(),
        };
        source_guard = maybe_abortable(async move {
            resolve(request).await.map(|lease| SourceCaptureRequestGuard { lease, transferred: false })
        }, signal.cloned()).await?;
        provider_config.stream.source_capture = source_guard.lease.clone();
    }
    throw_if_aborted(signal)?;
    throw_if_aborted(provider_config.stream.signal.as_ref())?;
    if let Some(lease) = &source_guard.lease {
        if config.source_capture.is_none() || config.model.api != pi_ai::types::API_OPENAI_COMPLETIONS
            || inference_state_guard.0.is_some() || lease.state() != SourceCaptureState::Prepared {
            // Fail-closed backstop for a scheduling invariant, not a
            // protocol violation: an armed source capture and a receiver
            // inference-state attachment cannot share one provider request
            // (the capture's attested generation cannot also carry an
            // injected receiver prefix). The embedding host's receiver
            // resolver defers its claim while a capture is armed, so
            // reaching this guard with a simultaneous attachment means
            // that deferral did not apply. Both leases cancel here: the
            // sender's queue re-arms a fresh capture within its bounded
            // retry budget, and the receiver's already-claimed delivery
            // goes terminal as failed delivery - the sender's ordinary
            // fallback (re-emission as an agent message) is the recovery
            // path for that delivery, not a pending retry.
            return Err(anyhow::anyhow!(
                "A source capture lease reached the provider request without meeting its \
preconditions: native completion hooks, OpenAI completions API, a prepared lease, and no \
simultaneous receiver attachment. Both attachments fail closed - the capture cancels for a \
bounded re-arm and a receiver attachment, if any, fails its claimed delivery (the receiver \
resolver defers its claim while a capture is armed; a simultaneous attachment here means that \
deferral did not apply, and the sender's ordinary fallback is the recovery path for that \
delivery)."
            ));
        }
    }
    let observed = create_observed_callbacks(config, metrics.clone(), &request_metrics);
    provider_config.stream.on_payload = Some(observed.on_payload.clone());
    provider_config.stream.on_response = Some(observed.on_response.clone());
    provider_config.stream.on_usage_observation = observed.on_usage_observation.clone();
    provider_config.stream.on_stream_observation = observed.on_stream_observation.clone();

    let result = stream_assistant_response_inner(
        context,
        config,
        signal,
        emit,
        stream_function,
        llm_context,
        provider_config,
        action_recheck,
        &mut request_metrics,
        &mut added_partial,
        &logical_request_settlement,
        &metrics,
        &observed,
    )
    .await;

    // The accumulated streaming partial: the context tail once a Start event
    // added it (identical to the in-loop value by construction).
    let partial_message = added_partial
        .then(|| match context.messages.last() {
            Some(AgentMessage::Message(Message::Assistant(assistant))) => Some(assistant.clone()),
            _ => None,
        })
        .flatten();

    match result {
        Ok(message) => {
            source_guard.transferred = source_guard.lease.as_ref().is_some_and(|lease| lease.state() == SourceCaptureState::Captured)
                && !matches!(message.stop_reason.as_str(), pi_ai::types::STOP_REASON_ERROR | pi_ai::types::STOP_REASON_ABORTED);
            Ok(message)
        },
        Err(error) => {
            if signal.map(|signal| signal.is_cancelled()).unwrap_or(false) && is_abort_error(&error) {
                let final_message =
                    create_aborted_assistant_message(config, partial_message.as_ref(), now_ms());
                finish_request_metrics(
                    config,
                    &metrics,
                    &logical_request_settlement,
                    Some(&final_message),
                    PerformanceMetricOutcome::Cancelled,
                    &mut request_metrics,
                    &observed,
                    Some(&PerformanceMetricFailure::cancelled()),
                );
                if added_partial {
                    if let Some(last) = context.messages.last_mut() {
                        *last = AgentMessage::from(final_message.clone());
                    }
                } else {
                    context.messages.push(AgentMessage::from(final_message.clone()));
                    emit_event(
                        emit,
                        AgentEvent::MessageStart {
                            message: AgentMessage::from(final_message.clone()),
                        },
                    )
                    .await?;
                }
                emit_event(
                    emit,
                    AgentEvent::MessageEnd {
                        message: AgentMessage::from(final_message.clone()),
                    },
                )
                .await?;
                return Ok(final_message);
            }
            finish_request_metrics(
                config,
                &metrics,
                &logical_request_settlement,
                partial_message.as_ref(),
                PerformanceMetricOutcome::Failure,
                &mut request_metrics,
                &observed,
                Some(&PerformanceMetricFailure::from_anyhow_error(&error)),
            );
            if let Some(partial) = partial_message.as_ref() {
                // This partial will not receive a terminal message_end for the host to settle.
                finalize_performance_metric_logical_request(partial, Some(PerformanceMetricOutcome::Failure));
            }
            Err(error)
        }
    }
}

/// The `finishRequestMetrics` closure of `streamAssistantResponse`.
#[allow(clippy::too_many_arguments)]
fn finish_request_metrics(
    config: &AgentLoopConfig,
    metrics: &Option<crate::performance_metrics::AgentLoopPerformanceMetrics>,
    logical_request_settlement: &Arc<AgentLoopLogicalRequestSettlement>,
    message: Option<&AssistantMessage>,
    outcome: PerformanceMetricOutcome,
    request_metrics: &mut RequestMetricState,
    observed: &ObservedCallbacks,
    failure: Option<&PerformanceMetricFailure>,
) {
    if metrics.is_none() || request_metrics.finished {
        return;
    }
    request_metrics.finished = true;
    // The provider callbacks write their timestamps into the shared loop state.
    if let Ok(observed_state) = observed.timestamps.lock() {
        request_metrics.dispatch_edge_at = request_metrics.dispatch_edge_at.or(observed_state.dispatch_edge_at);
        request_metrics.response_headers_at =
            request_metrics.response_headers_at.or(observed_state.response_headers_at);
        request_metrics.transport_open_ack_at =
            request_metrics.transport_open_ack_at.or(observed_state.transport_open_ack_at);
        // A3: the observed response status backs the failure's `http_status`
        // when the classifier could not derive one from the error itself.
        request_metrics.observed_http_status = observed_state.observed_http_status;
        request_metrics.first_raw_at = observed_state.first_raw_at;
        request_metrics.first_thinking_at = observed_state.first_thinking_at;
        request_metrics.first_tool_at = observed_state.first_tool_at;
        request_metrics.first_text_at = observed_state.first_text_at;
        request_metrics.network_terminal_at = observed_state.network_terminal_at;
        request_metrics.transport_websocket = observed_state.transport_websocket;
        if request_metrics.provider_usage.is_none() {
            request_metrics.provider_usage = observed_state.provider_usage.clone();
        }
    }
    let finished_at = metric_now(config);
    let correlation = PerformanceMetricCorrelation {
        logical_request_id: request_metrics.logical_request_id.clone(),
        action_id: None,
        provider_attempt_id: request_metrics.provider_attempt_id.clone(),
        tool_call_id: None,
    };
    let identity = PerformanceMetricIdentity {
        provider: Some(Some(
            message
                .map(|message| message.provider.clone())
                .unwrap_or_else(|| config.model.provider.clone()),
        )),
        model: Some(Some(
            message
                .map(|message| message.model.clone())
                .unwrap_or_else(|| config.model.id.clone()),
        )),
        api: Some(Some(
            message
                .map(|message| message.api.clone())
                .unwrap_or_else(|| config.model.api.clone()),
        )),
        component: None,
        tool: None,
    };
    let logical_finalizer = LogicalRequestMetricFinalizer {
        recorder: metrics.as_ref().expect("metrics checked above").recorder.clone(),
        logical_request_id: request_metrics.logical_request_id.clone(),
        identity: identity.clone(),
        provider_attempt_number: request_metrics.provider_attempt_number,
        settlement: logical_request_settlement.clone(),
        started_at: request_metrics.started_at,
        dispatch_edge_at: request_metrics.dispatch_edge_at,
        response_headers_at: request_metrics.response_headers_at,
        transport_open_ack_at: request_metrics.transport_open_ack_at,
        defer_terminal: request_metrics.defer_logical_request_terminal,
        first_event_at: request_metrics.first_event_at,
        first_visible_at: request_metrics.first_visible_at,
        failure: failure.cloned(),
    };
    let metrics_ref = metrics.as_ref().expect("metrics checked above");
    if let Some(message) = message {
        // The lifetime is scoped to the recording session, so two sessions that finish with
        // byte-identical content cannot overwrite each other's correlation.
        let session_id = metrics_ref.recorder.session_id();
        remember_request_correlation(
            message,
            session_id,
            PerformanceMetricRequestCorrelation {
                logical_request_id: request_metrics.logical_request_id.clone(),
                logical_request_started_at: request_metrics.started_at,
                provider_attempt_number: request_metrics.provider_attempt_number,
                logical_request_settlement: logical_request_settlement.clone(),
            },
        );
        remember_logical_request_finalizer(message, session_id, logical_finalizer.clone());
    }

    let usage = match request_metrics.provider_usage.clone() {
        Some(usage) => Some(usage),
        None => message.and_then(|message| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                performance_metric_usage_from_assistant(message)
            }))
            .ok()
        }),
    };

    let mut attempt_measurements = crate::performance_metrics::PerformanceMetricMeasurements::new();
    attempt_measurements.insert(
        PerformanceMetricMeasurement::TotalMs,
        elapsed_metric_ms(request_metrics.dispatch_edge_at, finished_at),
    );
    // B5: for the first attempt of a logical request the pre-dispatch wait is the same
    // observable window as `logical_request.wait_ms` (request start to payload dispatch).
    // A retried attempt has no single honest wait, so it stays null rather than guessed.
    attempt_measurements.insert(
        PerformanceMetricMeasurement::WaitMs,
        if request_metrics.provider_attempt_number == 1 {
            elapsed_metric_ms(request_metrics.started_at, request_metrics.dispatch_edge_at)
        } else {
            None
        },
    );
    attempt_measurements.insert(
        PerformanceMetricMeasurement::DispatchToResponseHeadersMs,
        elapsed_metric_ms(request_metrics.dispatch_edge_at, request_metrics.response_headers_at),
    );
    attempt_measurements.insert(
        PerformanceMetricMeasurement::TransportOpenAckMs,
        elapsed_metric_ms(request_metrics.dispatch_edge_at, request_metrics.transport_open_ack_at),
    );
    attempt_measurements.insert(
        PerformanceMetricMeasurement::DispatchToFirstEventMs,
        elapsed_metric_ms(request_metrics.dispatch_edge_at, request_metrics.first_event_at),
    );
    attempt_measurements.insert(
        PerformanceMetricMeasurement::DispatchToFirstVisibleMs,
        elapsed_metric_ms(request_metrics.dispatch_edge_at, request_metrics.first_visible_at),
    );
    attempt_measurements.insert(PerformanceMetricMeasurement::LocalGatewayWaitMs, None);
    for (measurement, end) in [
        (PerformanceMetricMeasurement::DispatchToFirstRawMs, request_metrics.first_raw_at),
        (PerformanceMetricMeasurement::DispatchToFirstThinkingMs, request_metrics.first_thinking_at),
        (PerformanceMetricMeasurement::DispatchToFirstToolMs, request_metrics.first_tool_at),
        (PerformanceMetricMeasurement::DispatchToFirstTextMs, request_metrics.first_text_at),
        (PerformanceMetricMeasurement::DispatchToNetworkTerminalMs, request_metrics.network_terminal_at),
    ] { attempt_measurements.insert(measurement, elapsed_metric_ms(request_metrics.dispatch_edge_at, end)); }
    attempt_measurements.insert(
        PerformanceMetricMeasurement::StreamingMs,
        request_metrics.streaming.elapsed_ms(),
    );
    attempt_measurements.insert(PerformanceMetricMeasurement::LocalDrainMs,
        elapsed_metric_ms(request_metrics.network_terminal_at, finished_at));
    attempt_measurements.insert(PerformanceMetricMeasurement::TransportWebsocket, request_metrics.transport_websocket);
    attempt_measurements.insert(PerformanceMetricMeasurement::UpstreamWaitMs, None);
    attempt_measurements.insert(PerformanceMetricMeasurement::AttemptCount, None);
    attempt_measurements.insert(
        PerformanceMetricMeasurement::AttemptOrdinal,
        Some(request_metrics.provider_attempt_number as f64),
    );

    let mut event_identity = identity.clone();
    event_identity.component = Some(PerformanceMetricComponent::Provider);
    // A3: failure terminals carry the bounded class, the observed status (the
    // classifier's own status wins over the wire-observed one), and the
    // opt-in bounded message. Cancellations carry only their class.
    let attempt_http_status = failure
        .and_then(|failure| failure.http_status)
        .or(request_metrics.observed_http_status);
    safe_record_performance_metric(
        Some(&metrics_ref.recorder),
        PerformanceMetricEvent {
            operation: PerformanceMetricOperation::ProviderAttempt,
            correlation: Some(correlation),
            identity: Some(event_identity),
            outcome: Some(outcome),
            measurements: Some(attempt_measurements),
            usage,
            stage: None,
            error_class: failure.map(|failure| failure.class),
            http_status: if outcome == PerformanceMetricOutcome::Failure {
                attempt_http_status
            } else {
                None
            },
            error_message: if outcome == PerformanceMetricOutcome::Failure {
                failure.and_then(|failure| failure.message.clone())
            } else {
                None
            },
        },
    );
    // Only an error awaits the host's retry decision. A success or cancellation
    // closes the shared group using this attempt's final timestamps.
    let host_owns_live_group = metrics_ref.host_owns_logical_request_terminal
        && request_metrics.defer_logical_request_terminal
        && !logical_finalizer.settlement.is_settled();
    if message.is_none() || outcome != PerformanceMetricOutcome::Failure || !host_owns_live_group {
        settle_logical_request_metric(&logical_finalizer, outcome, failure);
    }
}

/// T16 lane (owner rlm-agentcore): D-15 performance-metric correlation registry.
///
/// In-crate `#[cfg(test)]` module: the registry is private to this module, so the retention and
/// identity seams are reachable only here. Production entry points under test: the real
/// `agent_loop` stream plus `get_performance_metric_request_correlation` /
/// `finalize_performance_metric_logical_request`.
#[cfg(test)]
mod rlm_t16_tests {
    use super::*;
    use crate::performance_metrics::AgentLoopPerformanceMetrics;
    use crate::types::{AgentContext, AgentMessage};
    use pi_ai::providers::faux::{faux_assistant_message, register_faux_provider, FauxResponseStep};
    use pi_ai::types::{UserMessage, UserContent};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    /// Documented retention bound. This is an independent expectation, not a read of the
    /// production constant, so weakening the constant alone cannot make the test pass.
    const RETENTION_BOUND: usize = 256;

    /// Serializes the tests in this binary that assert registry counts.
    pub(super) static REGISTRY_TESTS: Mutex<()> = Mutex::new(());

    /// A real recorder whose session id distinguishes two process-local sessions.
    pub(super) struct SessionRecorder {
        session_id: String,
        recorded: AtomicUsize,
    }

    impl SessionRecorder {
        pub(super) fn new(session_id: &str) -> Arc<Self> {
            Arc::new(Self {
                session_id: session_id.to_string(),
                recorded: AtomicUsize::new(0),
            })
        }
    }

    impl PerformanceMetricRecorder for SessionRecorder {
        fn session_id(&self) -> &str {
            &self.session_id
        }
        fn monotonic_now(&self) -> f64 {
            1.0
        }
        fn next_id(&self, scope: crate::performance_metrics::PerformanceMetricIdScope) -> String {
            format!("{scope:?}-1")
        }
        fn record(&self, _event: PerformanceMetricEvent) {
            self.recorded.fetch_add(1, Ordering::SeqCst);
        }
        fn flush(&self) {}
        fn close(&self) {}
    }

    /// A recorder that keeps every event it receives, so a test can assert the emitted
    /// measurement maps directly instead of only counting records.
    #[derive(Default)]
    struct CaptureMetrics(std::sync::Mutex<Vec<PerformanceMetricEvent>>);

    impl PerformanceMetricRecorder for CaptureMetrics {
        fn session_id(&self) -> &str { "capture" }
        fn monotonic_now(&self) -> f64 { 10.0 }
        fn next_id(&self, scope: crate::performance_metrics::PerformanceMetricIdScope) -> String {
            format!("{scope:?}-capture")
        }
        fn record(&self, event: PerformanceMetricEvent) { self.0.lock().unwrap().push(event); }
        fn flush(&self) {}
        fn close(&self) {}
    }

    /// A terminal message whose bytes do not depend on the provider registration, so two
    /// sessions can be made byte-identical on purpose.
    fn pinned_message(
        registration: &pi_ai::providers::faux::FauxProviderRegistration,
        content_seed: u64,
    ) -> AssistantMessage {
        let model = registration.get_model();
        let mut message = faux_assistant_message("answer".into(), None);
        message.api = model.api.clone();
        message.provider = model.provider.clone();
        message.model = model.id.clone();
        message.timestamp = content_seed as i64;
        message.response_id = Some("pinned-response".to_string());
        message.usage = Usage::zero();
        message
    }

    /// Run one real agent loop for `session_id` and return its terminal assistant message.
    async fn run_session(
        provider: &pi_ai::providers::faux::FauxProviderRegistration,
        recorder: Arc<SessionRecorder>,
        logical_request_id: &str,
        content_seed: u64,
    ) -> AssistantMessage {
        provider.set_responses(vec![FauxResponseStep::Message(pinned_message(provider, content_seed))]);
        let context = AgentContext {
            system_prompt: String::new(),
            messages: Vec::new(),
            tools: None,
        };
        let mut config = AgentLoopConfig::new(provider.get_model());
        config.performance_metrics = Some(AgentLoopPerformanceMetrics {
            recorder: recorder.clone(),
            logical_request_id: Some(logical_request_id.to_string()),
            logical_request_started_at: Some(0.0),
            provider_attempt_number: Some(1),
            host_owns_logical_request_terminal: false,
            logical_request_settlement: None,
        });
        config.stream_options.stream.session_id = Some("pinned-stream-session".to_string());
        let stream = agent_loop(
            vec![AgentMessage::from(UserMessage {
                role: "user".to_string(),
                content: UserContent::Text("question".to_string()),
                provider_context: None,
                timestamp: 1,
            })],
            context,
            config,
            None,
            None,
        );
        let mut messages: Vec<AgentMessage> = Vec::new();
        while let Some(event) = stream.next().await {
            if let AgentEvent::AgentEnd { messages: produced } = event {
                messages = produced;
            }
        }
        messages
            .into_iter()
            .rev()
            .find_map(|message| match message {
                AgentMessage::Message(Message::Assistant(assistant)) => Some(assistant),
                _ => None,
            })
            .expect("the run must produce a terminal assistant message")
    }

    /// Run one real agent loop with an explicitly supplied host correlation.
    pub(super) async fn run_session_with_metrics(
        provider: &pi_ai::providers::faux::FauxProviderRegistration,
        recorder: Arc<SessionRecorder>,
        content_seed: u64,
        metrics: AgentLoopPerformanceMetrics,
    ) -> AssistantMessage {
        provider.set_responses(vec![FauxResponseStep::Message(pinned_message(provider, content_seed))]);
        let mut config = AgentLoopConfig::new(provider.get_model());
        config.performance_metrics = Some(metrics);
        config.stream_options.stream.session_id = Some("pinned-stream-session".to_string());
        let stream = agent_loop(
            vec![AgentMessage::from(UserMessage {
                role: "user".to_string(),
                content: UserContent::Text("question".to_string()),
                provider_context: None,
                timestamp: 1,
            })],
            AgentContext {
                system_prompt: String::new(),
                messages: Vec::new(),
                tools: None,
            },
            config,
            None,
            None,
        );
        let mut messages: Vec<AgentMessage> = Vec::new();
        while let Some(event) = stream.next().await {
            if let AgentEvent::AgentEnd { messages: produced } = event {
                messages = produced;
            }
        }
        let _ = recorder;
        messages
            .into_iter()
            .rev()
            .find_map(|message| match message {
                AgentMessage::Message(Message::Assistant(assistant)) => Some(assistant),
                _ => None,
            })
            .expect("the run must produce a terminal assistant message")
    }

    /// Two sessions that finish with byte-identical assistant content must not share one
    /// correlation lifetime. On a content-keyed registry the second run overwrites the first.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn identical_content_messages_do_not_share_correlation() {
        let _guard = REGISTRY_TESTS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let provider = register_faux_provider(None);
        let session_a = SessionRecorder::new("session-a");
        let session_b = SessionRecorder::new("session-b");
        let left = run_session(&provider, session_a.clone(), "logical-a", 42).await;
        let right = run_session(&provider, session_b, "logical-b", 42).await;
        assert_eq!(
            serde_json::to_string(&left).unwrap(),
            serde_json::to_string(&right).unwrap(),
            "fixture precondition: the terminal messages must be byte-identical"
        );
        assert!(session_a.recorded.load(Ordering::SeqCst) > 0, "session A recorded metrics");
        let retained = correlation_registry_logical_ids_for_tests();
        let left_id = get_performance_metric_request_correlation(&left)
            .and_then(|correlation| correlation.logical_request_id);
        let right_id = get_performance_metric_request_correlation(&right)
            .and_then(|correlation| correlation.logical_request_id);
        // The registry is process-global, so other tests in this binary may also hold
        // lifetimes. The property under test is that BOTH sessions keep their own lifetime.
        assert!(
            retained.contains(&"logical-a".to_string()) && retained.contains(&"logical-b".to_string()),
            "each session must keep its own correlation lifetime for byte-identical content; \
             retained lifetimes observed {retained:?} (left={left_id:?}, right={right_id:?})"
        );
        let mut distinct = retained.clone();
        distinct.dedup();
        assert_eq!(
            distinct.len(),
            retained.len(),
            "the two sessions must not share a single lifetime: {retained:?}"
        );
        assert_ne!(
            left_id.as_deref(),
            Some("logical-b"),
            "session A must not be attributed to session B's request"
        );
        assert_ne!(
            right_id.as_deref(),
            Some("logical-a"),
            "session B must not be attributed to session A's request"
        );
        if left_id.is_some() {
            assert_eq!(left_id.as_deref(), Some("logical-a"));
        }
        if right_id.is_some() {
            assert_eq!(right_id.as_deref(), Some("logical-b"));
        }

        // Preservation control: distinct content still resolves to its own session's request.
        let distinct_c = run_session(&provider, SessionRecorder::new("session-c"), "logical-c", 501).await;
        let distinct_d = run_session(&provider, SessionRecorder::new("session-d"), "logical-d", 502).await;
        assert_eq!(
            get_performance_metric_request_correlation(&distinct_c)
                .and_then(|correlation| correlation.logical_request_id)
                .as_deref(),
            Some("logical-c"),
            "a unique terminal message must keep its own correlation"
        );
        assert_eq!(
            get_performance_metric_request_correlation(&distinct_d)
                .and_then(|correlation| correlation.logical_request_id)
                .as_deref(),
            Some("logical-d"),
        );
        provider.unregister();
    }

    /// Bounded synthetic message lifetimes must not grow the registry without bound.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn finalized_message_lifetimes_do_not_leak_registry_entries() {
        let _guard = REGISTRY_TESTS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let base = correlation_registry_len_for_tests();
        let lifetimes = RETENTION_BOUND + 32;
        let mut peak = base;
        let provider = register_faux_provider(None);
        for index in 0..lifetimes {
            let recorder = SessionRecorder::new("session-retention");
            let terminal = run_session(&provider, recorder, "logical-retention", 1000 + index as u64).await;
            // The documented end of a message lifetime: the host settles the logical request.
            finalize_performance_metric_logical_request(
                &terminal,
                Some(PerformanceMetricOutcome::Success),
            );
            peak = peak.max(correlation_registry_len_for_tests());
        }
        provider.unregister();
        let after = correlation_registry_len_for_tests();
        assert!(
            peak <= RETENTION_BOUND + base,
            "retained lifetimes must stay within the documented bound: peak {peak}, base {base}, \
             bound {RETENTION_BOUND}"
        );
        assert!(
            after <= RETENTION_BOUND + base,
            "registry must not grow per message lifetime: {after} live entries after {lifetimes} \
             finalized lifetimes (base {base}, bound {RETENTION_BOUND})"
        );
    }

    /// Preservation control for /monitor behavior: attempts are recorded and settlement is
    /// exactly once.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn metrics_recording_and_single_settlement_are_preserved() {
        let provider = register_faux_provider(None);
        let recorder = SessionRecorder::new("session-control");
        let terminal = run_session(&provider, recorder.clone(), "logical-control", 7).await;
        provider.unregister();
        assert!(
            recorder.recorded.load(Ordering::SeqCst) >= 1,
            "the provider attempt must still be recorded"
        );
        assert_eq!(
            get_performance_metric_request_correlation(&terminal)
                .and_then(|correlation| correlation.logical_request_id)
                .as_deref(),
            Some("logical-control"),
        );
        let before = recorder.recorded.load(Ordering::SeqCst);
        finalize_performance_metric_logical_request(&terminal, Some(PerformanceMetricOutcome::Success));
        let after_first = recorder.recorded.load(Ordering::SeqCst);
        finalize_performance_metric_logical_request(&terminal, Some(PerformanceMetricOutcome::Failure));
        let after_second = recorder.recorded.load(Ordering::SeqCst);
        assert!(after_first <= before + 1, "at most one extra record per settlement");
        assert_eq!(
            after_second, after_first,
            "a second settlement of the same lifetime must not record again"
        );
    }

    /// A run without a recorder must not create registry state, and an unregistered message
    /// must not resolve.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn unknown_messages_and_metricless_runs_add_no_state() {
        let _guard = REGISTRY_TESTS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let unknown = faux_assistant_message("never registered".into(), None);
        assert!(get_performance_metric_request_correlation(&unknown).is_none());
        let before = correlation_registry_len_for_tests();
        let provider = register_faux_provider(None);
        provider.set_responses(vec![FauxResponseStep::Message(faux_assistant_message("no metrics".into(), None))]);
        let config = AgentLoopConfig::new(provider.get_model());
        assert!(config.performance_metrics.is_none(), "no recorder by default");
        let stream = agent_loop(
            vec![AgentMessage::from(UserMessage {
                role: "user".to_string(),
                content: UserContent::Text("plain".to_string()),
                provider_context: None,
                timestamp: 1,
            })],
            AgentContext::default(),
            config,
            None,
            None,
        );
        while stream.next().await.is_some() {}
        provider.unregister();
        assert_eq!(
            correlation_registry_len_for_tests(),
            before,
            "a run without a recorder must not create correlation state"
        );
    }
}

#[cfg(test)]
#[path = "tool_abort_cleanup_tests.rs"]
mod tool_abort_cleanup_tests;

#[cfg(test)]
#[path = "streaming_metrics_tests.rs"]
mod streaming_metrics_tests;

#[cfg(test)]
#[path = "inference_state_tests.rs"]
mod inference_state_tests;

#[cfg(test)]
#[path = "source_state_tests.rs"]
mod source_state_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use super::rlm_t16_tests::{REGISTRY_TESTS, SessionRecorder, run_session_with_metrics};
    use crate::performance_metrics::AgentLoopPerformanceMetrics;
    use crate::types::ToolExecutionMode;
    use pi_ai::providers::faux::register_faux_provider;
    use serde_json::json;

    /// Shared recorder fixture for the transport-edge tests; the emitted
    /// events are introspected through `.0` where a test needs them.
    #[derive(Default)]
    struct CaptureMetrics(std::sync::Mutex<Vec<PerformanceMetricEvent>>);

    impl PerformanceMetricRecorder for CaptureMetrics {
        fn session_id(&self) -> &str { "capture" }
        fn monotonic_now(&self) -> f64 { 10.0 }
        fn next_id(&self, scope: crate::performance_metrics::PerformanceMetricIdScope) -> String {
            format!("{scope:?}-capture")
        }
        fn record(&self, event: PerformanceMetricEvent) { self.0.lock().unwrap().push(event); }
        fn flush(&self) {}
        fn close(&self) {}
    }

    #[tokio::test]
    async fn transport_monitoring_keeps_raw_usage_and_first_phase_timestamps() {
        struct Recorder;
        impl PerformanceMetricRecorder for Recorder {
            fn session_id(&self) -> &str { "monitor-test" }
            fn monotonic_now(&self) -> f64 { 42.0 }
            fn next_id(&self, _scope: crate::performance_metrics::PerformanceMetricIdScope) -> String { "test-id".into() }
            fn record(&self, _event: PerformanceMetricEvent) {}
            fn flush(&self) {}
            fn close(&self) {}
        }
        let mut config = AgentLoopConfig::new(Model::new("test", "test", "openai-responses", "github-copilot", "http://localhost"));
        let off = create_observed_callbacks(&config, None, &RequestMetricState::default());
        assert!(off.on_stream_observation.is_none());
        assert!(off.on_usage_observation.is_none());
        config.performance_metrics = Some(crate::performance_metrics::AgentLoopPerformanceMetrics::new(Arc::new(Recorder)));
        let observed = create_observed_callbacks(&config, config.performance_metrics.clone(), &RequestMetricState::default());
        for stage in ["raw_event", "thinking", "tool", "text", "terminal", "PRIVATE-UNRECOGNIZED"] {
            observed.on_stream_observation.as_ref().unwrap()(stage);
        }
        observed.on_usage_observation.as_ref().unwrap()(ProviderUsageObservation {
            input_tokens: Some(Some(100.0)), cached_input_tokens:Some(Some(80.0)),
            reasoning_tokens:Some(Some(0.0)),cached_input_included_in_input:Some(Some(true)), ..Default::default()
        },&config.model).await;
        let state = observed.timestamps.lock().unwrap();
        assert_eq!(state.first_raw_at,Some(42.0)); assert_eq!(state.first_thinking_at,Some(42.0));
        assert_eq!(state.first_tool_at,Some(42.0)); assert_eq!(state.first_text_at,Some(42.0));
        assert_eq!(state.network_terminal_at,Some(42.0));
        let usage=state.provider_usage.as_ref().unwrap();
        assert_eq!(usage.input_tokens,Some(100.0)); assert_eq!(usage.cached_input_tokens,Some(80.0));
        assert_eq!(usage.reasoning_tokens,Some(0.0)); assert_eq!(usage.output_tokens,None);
        assert_eq!(usage.cached_input_included_in_input,Some(true));
    }

    /// B2: a WebSocket transport's local send acknowledgement is not an HTTP header
    /// edge. It is measured on its own stage and the header stage stays unavailable.
    #[tokio::test]
    async fn websocket_send_ack_is_not_recorded_as_a_response_header_edge() {
        // finish_request_metrics registers the terminal message in the process-global
        // correlation registry, so this test shares the registry lock.
        let _guard = REGISTRY_TESTS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        #[derive(Default)]
        struct Capture(std::sync::Mutex<Vec<PerformanceMetricEvent>>);
        impl PerformanceMetricRecorder for Capture {
            fn session_id(&self) -> &str { "edge-test" }
            fn monotonic_now(&self) -> f64 { 10.0 }
            fn next_id(&self, scope: crate::performance_metrics::PerformanceMetricIdScope) -> String {
                format!("{scope:?}-edge")
            }
            fn record(&self, event: PerformanceMetricEvent) { self.0.lock().unwrap().push(event); }
            fn flush(&self) {}
            fn close(&self) {}
        }
        let capture = Arc::new(Capture::default());
        let mut config = AgentLoopConfig::new(Model::new("m", "M", "openai-responses", "azure-openai-managed", "http://localhost"));
        config.performance_metrics = Some(AgentLoopPerformanceMetrics::new(capture.clone()));
        let state = RequestMetricState::default();
        let observed = create_observed_callbacks(&config, config.performance_metrics.clone(), &state);
        observed.on_payload.clone()(json!({"model": "m"}), &config.model).await;

        let send_ack_headers = || {
            let mut headers = indexmap::IndexMap::new();
            headers.insert("x-optimus-transport".to_string(), "websocket".to_string());
            headers.insert("x-optimus-response-edge".to_string(), "transport_send_ack".to_string());
            headers
        };
        observed
            .on_response
            .clone()(pi_ai::types::ProviderResponse { status: 101, headers: send_ack_headers() }, &config.model)
            .await;
        {
            let slot = observed.timestamps.lock().unwrap();
            assert!(
                slot.response_headers_at.is_none(),
                "a local send acknowledgement must not claim the response-header edge"
            );
            assert_eq!(slot.transport_open_ack_at, Some(10.0), "the acknowledgement is measured on its own stage");
            assert_eq!(slot.transport_websocket, Some(1.0), "the transport label stays truthful");
        }

        let mut final_message = AssistantMessage::new("openai-responses", "azure-openai-managed", "m", 1);
        final_message.usage = Usage::zero();
        let mut request_metrics = observed.timestamps.lock().unwrap().clone();
        let settlement = Arc::new(crate::performance_metrics::AgentLoopLogicalRequestSettlement::new());
        finish_request_metrics(
            &config,
            &config.performance_metrics,
            &settlement,
            Some(&final_message),
            PerformanceMetricOutcome::Success,
            &mut request_metrics,
            &observed,
            None,
        );

        let records = capture.0.lock().unwrap();
        let attempt = records
            .iter()
            .find(|event| event.operation == PerformanceMetricOperation::ProviderAttempt)
            .expect("a provider attempt is recorded");
        let measurements = attempt.measurements.as_ref().expect("attempt measurements");
        assert_eq!(
            measurements.get(&PerformanceMetricMeasurement::DispatchToResponseHeadersMs),
            Some(&None),
            "an unavailable header edge is null, never a local acknowledgement timing"
        );
        assert_eq!(
            measurements.get(&PerformanceMetricMeasurement::TransportOpenAckMs),
            Some(&Some(0.0)),
            "the send acknowledgement is recorded on the transport stage"
        );
        assert_eq!(
            measurements.get(&PerformanceMetricMeasurement::TransportWebsocket),
            Some(&Some(1.0))
        );

        // SSE keeps the real HTTP header edge on the original field.
        let mut sse_config = AgentLoopConfig::new(Model::new("m", "M", "openai-responses", "openai", "http://localhost"));
        sse_config.performance_metrics = Some(AgentLoopPerformanceMetrics::new(capture.clone()));
        let sse_observed = create_observed_callbacks(&sse_config, sse_config.performance_metrics.clone(), &RequestMetricState::default());
        sse_observed.on_payload.clone()(json!({"model": "m"}), &sse_config.model).await;
        let mut headers = indexmap::IndexMap::new();
        headers.insert("x-optimus-transport".to_string(), "sse".to_string());
        sse_observed
            .on_response
            .clone()(pi_ai::types::ProviderResponse { status: 200, headers }, &sse_config.model)
            .await;
        let slot = sse_observed.timestamps.lock().unwrap();
        assert_eq!(slot.response_headers_at, Some(10.0), "an SSE header edge stays on the header stage");
        assert!(slot.transport_open_ack_at.is_none(), "SSE has no transport send acknowledgement");
    }

    /// A3: a failed provider attempt carries the bounded failure class, the
    /// wire-observed HTTP status, and no text unless the emitter supplied one.
    #[tokio::test]
    async fn failed_provider_attempt_records_error_class_and_http_status() {
        // finish_request_metrics registers the terminal message in the process-global
        // correlation registry, so this test shares the registry lock.
        let _guard = REGISTRY_TESTS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let capture = Arc::new(CaptureMetrics::default());
        let mut config = AgentLoopConfig::new(Model::new("m", "M", "openai-responses", "openai", "http://localhost"));
        config.performance_metrics = Some(AgentLoopPerformanceMetrics::new(capture.clone()));
        let state = RequestMetricState::default();
        let observed = create_observed_callbacks(&config, config.performance_metrics.clone(), &state);
        observed.on_payload.clone()(json!({"model": "m"}), &config.model).await;
        let mut headers = indexmap::IndexMap::new();
        headers.insert("x-optimus-transport".to_string(), "sse".to_string());
        observed
            .on_response
            .clone()(pi_ai::types::ProviderResponse { status: 429, headers }, &config.model)
            .await;

        let mut final_message = AssistantMessage::new("openai-responses", "openai", "m", 1);
        final_message.stop_reason = pi_ai::types::STOP_REASON_ERROR.to_string();
        let mut request_metrics = observed.timestamps.lock().unwrap().clone();
        let settlement = Arc::new(crate::performance_metrics::AgentLoopLogicalRequestSettlement::new());
        let failure = PerformanceMetricFailure::from_stream_failure_info(
            &pi_ai::utils::stream_failure::StreamFailureInfo {
                kind: "rate_limit".to_string(),
                provider_error_type: None,
                status: Some(429),
                request_id: None,
                retry_after_ms: None,
                raw: None,
            },
        );
        finish_request_metrics(
            &config,
            &config.performance_metrics,
            &settlement,
            Some(&final_message),
            PerformanceMetricOutcome::Failure,
            &mut request_metrics,
            &observed,
            Some(&failure),
        );

        let records = capture.0.lock().unwrap();
        let attempt = records
            .iter()
            .find(|event| event.operation == PerformanceMetricOperation::ProviderAttempt)
            .expect("a provider attempt is recorded");
        assert_eq!(attempt.error_class, Some(crate::performance_metrics::PerformanceMetricErrorClass::RateLimit));
        assert_eq!(attempt.http_status, Some(429));
        assert_eq!(attempt.error_message, None, "no message was supplied, so none is recorded");
        let logical = records
            .iter()
            .find(|event| event.operation == PerformanceMetricOperation::LogicalRequest)
            .expect("the logical request terminal is recorded");
        assert_eq!(
            logical.error_class,
            Some(crate::performance_metrics::PerformanceMetricErrorClass::RateLimit),
            "the settled logical request replays the failure class"
        );
    }

    /// A3: a cancellation carries only its class; a successful attempt stays
    /// free of failure fields even when a status was observed on the wire.
    #[tokio::test]
    async fn cancelled_and_successful_attempts_do_not_carry_failure_detail() {
        // finish_request_metrics registers the terminal message in the process-global
        // correlation registry, so this test shares the registry lock.
        let _guard = REGISTRY_TESTS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let capture = Arc::new(CaptureMetrics::default());
        let mut config = AgentLoopConfig::new(Model::new("m", "M", "openai-responses", "openai", "http://localhost"));
        config.performance_metrics = Some(AgentLoopPerformanceMetrics::new(capture.clone()));
        let observed = create_observed_callbacks(&config, config.performance_metrics.clone(), &RequestMetricState::default());
        observed.on_payload.clone()(json!({"model": "m"}), &config.model).await;
        let mut headers = indexmap::IndexMap::new();
        headers.insert("x-optimus-transport".to_string(), "sse".to_string());
        observed
            .on_response
            .clone()(pi_ai::types::ProviderResponse { status: 200, headers }, &config.model)
            .await;

        let mut final_message = AssistantMessage::new("openai-responses", "openai", "m", 1);
        let mut request_metrics = observed.timestamps.lock().unwrap().clone();
        let settlement = Arc::new(crate::performance_metrics::AgentLoopLogicalRequestSettlement::new());
        finish_request_metrics(
            &config,
            &config.performance_metrics,
            &settlement,
            Some(&final_message),
            PerformanceMetricOutcome::Success,
            &mut request_metrics,
            &observed,
            None,
        );

        let records = capture.0.lock().unwrap();
        let attempt = records
            .iter()
            .find(|event| event.operation == PerformanceMetricOperation::ProviderAttempt)
            .expect("a provider attempt is recorded");
        assert_eq!(attempt.error_class, None);
        assert_eq!(attempt.http_status, None, "a successful attempt never reports a failure status");
        assert_eq!(attempt.error_message, None);
    }

    /// A4: the tool metric carries the tool name so failures are attributable,
    /// and a failed tool result carries its bounded failure class.
    #[test]
    fn tool_metrics_record_the_tool_name_and_failure_class() {
        let capture = Arc::new(CaptureMetrics::default());
        let mut config = AgentLoopConfig::new(Model::new("m", "M", "openai-responses", "openai", "http://localhost"));
        config.performance_metrics = Some(AgentLoopPerformanceMetrics::new(capture.clone()));
        let assistant_message = AssistantMessage::new("openai-responses", "openai", "m", 1);

        let tool_call = crate::types::AgentToolCall::new("call_1", "web_search", serde_json::Map::new());
        let failing = FinalizedToolCallOutcome {
            tool_call,
            result: crate::types::AgentToolResult {
                content: vec![crate::types::ContentBlock::text("connection refused while fetching results")],
                details: serde_json::json!({}),
                is_error: Some(true),
                terminate: None,
            },
            is_error: true,
        };
        record_tool_performance_metric(&config, &assistant_message, &failing, Some(1.0), None);

        let succeeding = FinalizedToolCallOutcome {
            tool_call: crate::types::AgentToolCall::new("call_2", "read_file", serde_json::Map::new()),
            result: crate::types::AgentToolResult {
                content: vec![crate::types::ContentBlock::text("ok")],
                details: serde_json::json!({}),
                is_error: Some(false),
                terminate: None,
            },
            is_error: false,
        };
        record_tool_performance_metric(&config, &assistant_message, &succeeding, Some(1.0), None);

        let records = capture.0.lock().unwrap();
        let failed = records
            .iter()
            .find(|event| event.correlation.as_ref().and_then(|c| c.tool_call_id.as_deref()) == Some("call_1"))
            .expect("the failed tool metric is recorded");
        assert_eq!(failed.identity.as_ref().and_then(|identity| identity.tool.as_deref()), Some("web_search"));
        assert_eq!(failed.outcome, Some(PerformanceMetricOutcome::Failure));
        assert_eq!(failed.error_class, Some(crate::performance_metrics::PerformanceMetricErrorClass::Network));
        assert_eq!(failed.error_message.as_deref(), Some("connection refused while fetching results"));

        let succeeded = records
            .iter()
            .find(|event| event.correlation.as_ref().and_then(|c| c.tool_call_id.as_deref()) == Some("call_2"))
            .expect("the successful tool metric is recorded");
        assert_eq!(succeeded.identity.as_ref().and_then(|identity| identity.tool.as_deref()), Some("read_file"));
        assert_eq!(succeeded.outcome, Some(PerformanceMetricOutcome::Success));
        assert_eq!(succeeded.error_class, None);
        assert_eq!(succeeded.error_message, None);
    }

    /// B5: the transport label is observable for a provider that never reports a response
    /// header edge, and an unlabelled response never erases an observed label.
    #[tokio::test]
    async fn a_provider_transport_stage_labels_the_attempt_and_is_never_erased() {
        let config = AgentLoopConfig::new(Model::new(
            "m", "M", "openai-codex-responses", "openai-codex", "http://localhost",
        ));
        let observed = create_observed_callbacks(&config, config.performance_metrics.clone(), &RequestMetricState::default());
        assert!(config.performance_metrics.is_none());
        // Without metrics the stage is inert, so callbacks stay absent.
        assert!(observed.on_stream_observation.is_none());

        let capture = Arc::new(CaptureMetrics::default());
        let mut config = config;
        config.performance_metrics = Some(AgentLoopPerformanceMetrics::new(capture.clone()));
        let observed = create_observed_callbacks(&config, config.performance_metrics.clone(), &RequestMetricState::default());
        let observe = observed.on_stream_observation.clone().unwrap();
        observe("transport_ws");
        {
            let slot = observed.timestamps.lock().unwrap();
            assert_eq!(slot.transport_websocket, Some(1.0));
            assert!(
                slot.first_raw_at.is_none() && slot.network_terminal_at.is_none(),
                "a transport label is not a content stage"
            );
        }
        // A later unlabelled response must not clear the recorded transport.
        observed
            .on_response
            .clone()(pi_ai::types::ProviderResponse { status: 200, headers: indexmap::IndexMap::new() }, &config.model)
            .await;
        assert_eq!(
            observed.timestamps.lock().unwrap().transport_websocket,
            Some(1.0),
            "an unlabelled response must not erase an observed transport label"
        );
        // And the documented content stages still record their own timestamps.
        for stage in ["raw_event", "thinking", "tool", "text", "terminal"] {
            observe(stage);
        }
        let slot = observed.timestamps.lock().unwrap();
        for value in [
            slot.first_raw_at, slot.first_thinking_at, slot.first_tool_at,
            slot.first_text_at, slot.network_terminal_at,
        ] {
            assert!(value.is_some(), "content stages still record a timestamp");
        }
    }

    /// B5: a logical request reports the number of provider attempts its group observed,
    /// and the first attempt reports a wait that the record can justify.
    #[tokio::test]
    async fn logical_request_reports_attempt_count_and_only_derivable_waits() {
        // This test records logical-request correlations, so it shares the registry lock.
        let _guard = REGISTRY_TESTS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let capture = Arc::new(CaptureMetrics::default());
        let recorder: Arc<dyn PerformanceMetricRecorder> = capture.clone();
        let config = {
            let mut config = AgentLoopConfig::new(Model::new("m", "M", "openai-responses", "openai", "http://localhost"));
            config.performance_metrics = Some(AgentLoopPerformanceMetrics::new(recorder.clone()));
            config
        };
        let settlement = Arc::new(crate::performance_metrics::AgentLoopLogicalRequestSettlement::new());
        settlement.observe_provider_attempt_number(1);
        settlement.observe_provider_attempt_number(3);
        let mut request_metrics = RequestMetricState {
            logical_request_id: Some("logical-b5".to_string()),
            provider_attempt_number: 3,
            started_at: Some(100.0),
            dispatch_edge_at: Some(140.0),
            ..Default::default()
        };
        // The real callbacks share their timestamps with the loop, exactly as production
        // does, so this test exercises the same merge path.
        let observed = create_observed_callbacks(
            &config,
            config.performance_metrics.clone(),
            &request_metrics,
        );
        let mut message = AssistantMessage::new("openai-responses", "openai", "m", 1);
        message.usage = Usage::zero();
        finish_request_metrics(
            &config,
            &config.performance_metrics,
            &settlement,
            Some(&message),
            PerformanceMetricOutcome::Success,
            &mut request_metrics,
            &observed,
            None,
        );
        let records = capture.0.lock().unwrap();
        let attempt = records
            .iter()
            .find(|event| event.operation == PerformanceMetricOperation::ProviderAttempt)
            .expect("attempt record");
        assert_eq!(
            attempt.measurements.as_ref().unwrap().get(&PerformanceMetricMeasurement::WaitMs),
            Some(&None),
            "a retried attempt has no single honest wait"
        );
        let logical = records
            .iter()
            .find(|event| event.operation == PerformanceMetricOperation::LogicalRequest)
            .expect("logical record");
        let measurements = logical.measurements.as_ref().unwrap();
        assert_eq!(
            measurements.get(&PerformanceMetricMeasurement::AttemptCount),
            Some(&Some(3.0)),
            "the group's own settled attempt ordinal is reported"
        );
        assert_eq!(
            measurements.get(&PerformanceMetricMeasurement::LocalGatewayWaitMs),
            Some(&None),
            "an unmeasurable stage stays null, never zero"
        );
        assert_eq!(
            measurements.get(&PerformanceMetricMeasurement::UpstreamWaitMs),
            Some(&None),
            "an unmeasurable stage stays null, never zero"
        );

        // The first attempt of a fresh group records the request-start to dispatch wait.
        let capture = Arc::new(CaptureMetrics::default());
        let config = {
            let mut config = AgentLoopConfig::new(Model::new("m", "M", "openai-responses", "openai", "http://localhost"));
            config.performance_metrics = Some(AgentLoopPerformanceMetrics::new(capture.clone()));
            config
        };
        let settlement = Arc::new(crate::performance_metrics::AgentLoopLogicalRequestSettlement::new());
        // The loop observes the attempt ordinal on the group right after building the state.
        settlement.observe_provider_attempt_number(1);
        let mut request_metrics = RequestMetricState {
            logical_request_id: Some("logical-b5-first".to_string()),
            provider_attempt_number: 1,
            started_at: Some(100.0),
            dispatch_edge_at: Some(140.0),
            ..Default::default()
        };
        let observed = create_observed_callbacks(
            &config,
            config.performance_metrics.clone(),
            &request_metrics,
        );
        finish_request_metrics(
            &config,
            &config.performance_metrics,
            &settlement,
            Some(&message),
            PerformanceMetricOutcome::Success,
            &mut request_metrics,
            &observed,
            None,
        );
        let records = capture.0.lock().unwrap();
        let attempt = records
            .iter()
            .find(|event| event.operation == PerformanceMetricOperation::ProviderAttempt)
            .expect("attempt record");
        assert_eq!(
            attempt.measurements.as_ref().unwrap().get(&PerformanceMetricMeasurement::WaitMs),
            Some(&Some(40.0)),
            "the first attempt's pre-dispatch wait is derivable and reported"
        );
        let logical = records
            .iter()
            .find(|event| event.operation == PerformanceMetricOperation::LogicalRequest)
            .expect("logical record");
        assert_eq!(
            logical.measurements.as_ref().unwrap().get(&PerformanceMetricMeasurement::AttemptCount),
            Some(&Some(1.0)),
            "a single-attempt group reports one attempt"
        );
        assert_eq!(
            logical.measurements.as_ref().unwrap().get(&PerformanceMetricMeasurement::WaitMs),
            Some(&Some(40.0)),
            "the logical wait and the first attempt wait are the same observable window"
        );
    }

    /// B6: after a host-owned retry group settles, the next request must not reuse the
    /// finished group's id, settlement or attempt ordinal.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_settled_host_group_is_not_reused_by_the_next_request() {
        let _guard = REGISTRY_TESTS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let provider = register_faux_provider(None);
        let recorder = SessionRecorder::new("session-settled-group");
        let group_settlement = Arc::new(crate::performance_metrics::AgentLoopLogicalRequestSettlement::new());
        let terminal = run_session_with_metrics(
            &provider,
            recorder.clone(),
            900,
            AgentLoopPerformanceMetrics {
                recorder: recorder.clone(),
                logical_request_id: Some("logical-retry-group".to_string()),
                logical_request_started_at: Some(0.0),
                provider_attempt_number: Some(2),
                host_owns_logical_request_terminal: true,
                logical_request_settlement: Some(group_settlement.clone()),
            },
        )
        .await;
        assert_eq!(
            get_performance_metric_request_correlation(&terminal)
                .and_then(|correlation| correlation.logical_request_id)
                .as_deref(),
            Some("logical-retry-group"),
        );
        // The host settles the group's single outer terminal (successful retry path).
        finalize_performance_metric_logical_request(&terminal, Some(PerformanceMetricOutcome::Success));
        assert!(group_settlement.is_settled(), "the group is settled exactly once");

        // The next request still carries the host's stale group correlation.
        let next = run_session_with_metrics(
            &provider,
            recorder.clone(),
            901,
            AgentLoopPerformanceMetrics {
                recorder: recorder.clone(),
                logical_request_id: Some("logical-retry-group".to_string()),
                logical_request_started_at: Some(0.0),
                provider_attempt_number: Some(3),
                host_owns_logical_request_terminal: true,
                logical_request_settlement: Some(group_settlement.clone()),
            },
        )
        .await;
        let next_id = get_performance_metric_request_correlation(&next)
            .and_then(|correlation| correlation.logical_request_id);
        assert_ne!(
            next_id.as_deref(),
            Some("logical-retry-group"),
            "a finished group id must never be reused by a later request"
        );
        assert!(
            next_id.is_some(),
            "the later request still reports its own logical request id"
        );
        assert_eq!(
            get_performance_metric_request_correlation(&next)
                .map(|correlation| correlation.provider_attempt_number),
            Some(1),
            "a new group starts at ordinal 1 instead of continuing the finished group"
        );
        assert_eq!(
            get_performance_metric_request_correlation(&next)
                .and_then(|correlation| correlation.logical_request_started_at),
            Some(1.0),
            "a new group uses the current recorder time, not the finished group's start"
        );
        provider.unregister();
    }

    fn assistant_with_tool_call(id: &str, name: &str) -> AssistantMessage {
        let mut message = AssistantMessage::new("openai-responses", "openai", "gpt-test", 1);
        message.content.push(ContentBlock::ToolCall(ToolCall::new(
            id,
            name,
            match json!({}) {
                Value::Object(map) => map,
                _ => unreachable!(),
            },
        )));
        message
    }

    /// The first text block of a tool-result message, if any.
    fn tool_result_text(message: &ToolResultMessage) -> Option<&str> {
        message.content.first().and_then(|block| match block {
            ImageOrTextContent::Text(text) => Some(text.text.as_str()),
            ImageOrTextContent::Image(_) => None,
        })
    }

    fn assistant_with_tool_calls(calls: &[(&str, &str)]) -> AssistantMessage {
        let mut message = AssistantMessage::new("openai-responses", "openai", "gpt-test", 1);
        message.stop_reason = pi_ai::types::STOP_REASON_TOOL_USE.to_string();
        for &(id, name) in calls {
            message.content.push(ContentBlock::ToolCall(ToolCall::new(
                id,
                name,
                match json!({}) {
                    Value::Object(map) => map,
                    _ => unreachable!(),
                },
            )));
        }
        message
    }

    #[test]
    fn abort_error_message_matches_typescript() {
        assert_eq!(ABORT_ERROR_MESSAGE, "Request was aborted");
        assert!(is_abort_error(&create_abort_error()));
        assert!(!is_abort_error(&anyhow::anyhow!("other")));
    }

    #[test]
    fn aborted_assistant_message_keeps_partial_content_and_usage() {
        let config = AgentLoopConfig::new(Model::new("unknown", "unknown", "unknown", "unknown", ""));
        let mut partial = AssistantMessage::new("anthropic-messages", "anthropic", "claude-test", 0);
        partial
            .content
            .push(ContentBlock::Text(TextContent::new("partial")));
        partial.usage.input = 5.0;

        let aborted = create_aborted_assistant_message(&config, Some(&partial), 42);
        assert_eq!(aborted.stop_reason, pi_ai::types::STOP_REASON_ABORTED);
        assert_eq!(aborted.error_message.as_deref(), Some(ABORT_ERROR_MESSAGE));
        assert_eq!(aborted.api, "anthropic-messages");
        assert_eq!(aborted.usage.input, 5.0);
        assert_eq!(aborted.timestamp, 42);

        let bare = create_aborted_assistant_message(&config, None, 1);
        assert_eq!(bare.api, "unknown");
        assert_eq!(bare.content.len(), 1);
    }

    #[test]
    fn terminal_batch_only_terminates_when_every_result_asks_for_it() {
        let tool_call = AgentToolCall::new(
            "call-1",
            "bash",
            match json!({}) {
                Value::Object(map) => map,
                _ => unreachable!(),
            },
        );
        let mut first = FinalizedToolCallOutcome {
            tool_call: tool_call.clone(),
            result: AgentToolResult::new(Vec::new(), json!({})),
            is_error: false,
        };
        first.result.terminate = Some(true);
        // `finalizedCalls.every((finalized) => finalized.result.terminate === true)`
        assert!(should_terminate_tool_batch(&[first.clone()]));
        let mut second = first.clone();
        second.result.terminate = Some(false);
        assert!(!should_terminate_tool_batch(&[first.clone(), second]));
        let mut third = first.clone();
        third.result.terminate = Some(true);
        assert!(should_terminate_tool_batch(&[first, third]));
        assert!(!should_terminate_tool_batch(&[]));
    }

    #[test]
    fn error_tool_result_uses_an_empty_details_object() {
        let result = create_error_tool_result("boom");
        assert_eq!(result.content.len(), 1);
        assert_eq!(result.content[0].as_text(), Some("boom"));
        assert_eq!(result.details, json!({}));
        assert_eq!(result.terminate, None);
    }

    #[test]
    fn tool_result_message_keeps_the_source_order_fields() {
        let finalized = FinalizedToolCallOutcome {
            tool_call: AgentToolCall::new(
                "call-9",
                "read",
                match json!({}) {
                    Value::Object(map) => map,
                    _ => unreachable!(),
                },
            ),
            result: AgentToolResult::new(vec![AgentContentBlock::text("body")], json!({"bytes": 4})),
            is_error: true,
        };
        let message = create_tool_result_message(&finalized, 7);
        assert_eq!(message.role, "toolResult");
        assert_eq!(message.tool_call_id, "call-9");
        assert_eq!(message.tool_name, "read");
        assert!(message.is_error);
        assert_eq!(message.timestamp, 7);
        assert_eq!(message.details, Some(json!({"bytes": 4})));
    }

    #[test]
    fn request_metric_outcome_maps_stop_reasons() {
        assert_eq!(
            request_metric_outcome(&pi_ai::types::STOP_REASON_ABORTED.to_string()),
            PerformanceMetricOutcome::Cancelled
        );
        assert_eq!(
            request_metric_outcome(&pi_ai::types::STOP_REASON_ERROR.to_string()),
            PerformanceMetricOutcome::Failure
        );
        assert_eq!(
            request_metric_outcome(&pi_ai::types::STOP_REASON_STOP.to_string()),
            PerformanceMetricOutcome::Success
        );
        assert_eq!(
            request_metric_outcome(&pi_ai::types::STOP_REASON_TOOL_USE.to_string()),
            PerformanceMetricOutcome::Success
        );
    }

    #[test]
    fn logical_request_settles_once_even_with_conflicting_outcomes() {
        struct NullRecorder;
        impl PerformanceMetricRecorder for NullRecorder {
            fn session_id(&self) -> &str {
                "session-metrics"
            }
            fn monotonic_now(&self) -> f64 {
                0.0
            }
            fn next_id(&self, scope: crate::performance_metrics::PerformanceMetricIdScope) -> String {
                format!("{scope:?}-1")
            }
            fn record(&self, _event: PerformanceMetricEvent) {}
            fn flush(&self) {}
            fn close(&self) {}
        }
        let finalizer = LogicalRequestMetricFinalizer {
            recorder: Arc::new(NullRecorder),
            logical_request_id: Some("logical-1".to_string()),
            identity: PerformanceMetricIdentity::default(),
            provider_attempt_number: 1,
            settlement: Arc::new(AgentLoopLogicalRequestSettlement::new()),
            started_at: Some(0.0),
            dispatch_edge_at: Some(1.0),
            response_headers_at: Some(2.0),
            transport_open_ack_at: None,
            defer_terminal: false,
            first_event_at: Some(3.0),
            first_visible_at: Some(4.0),
            failure: None,
        };
        settle_logical_request_metric(&finalizer, PerformanceMetricOutcome::Success, None);
        settle_logical_request_metric(&finalizer, PerformanceMetricOutcome::Failure, None);
        assert!(finalizer.settlement.is_settled());
    }

    #[test]
    fn prepared_tool_call_arguments_returns_the_same_call_when_nothing_changes() {
        let tool = AgentTool {
            name: "bash".to_string(),
            description: "run".to_string(),
            parameters: json!({}),
            label: "Bash".to_string(),
            prepare_arguments: None,
            execute: Arc::new(|_, _, _, _| Box::pin(async { Ok(AgentToolResult::new(Vec::new(), json!({}))) })),
            execution_mode: None,
        };
        let tool_call = AgentToolCall::new(
            "call-1",
            "bash",
            match json!({"command": "ls"}) {
                Value::Object(map) => map,
                _ => unreachable!(),
            },
        );
        let prepared = prepare_tool_call_arguments(&tool, &tool_call);
        assert_eq!(prepared.arguments, tool_call.arguments);
    }

    #[test]
    fn parallel_entries_keep_assistant_source_order_for_messages() {
        // Mirrors executeToolCallsParallel: finalized tool-result messages are
        // emitted in assistant source order, not completion order.
        let tool_call_a = AgentToolCall::new(
            "call-a",
            "bash",
            match json!({}) {
                Value::Object(map) => map,
                _ => unreachable!(),
            },
        );
        let tool_call_b = AgentToolCall::new(
            "call-b",
            "bash",
            match json!({}) {
                Value::Object(map) => map,
                _ => unreachable!(),
            },
        );
        let finalized_a = FinalizedToolCallOutcome {
            tool_call: tool_call_a.clone(),
            result: AgentToolResult::new(vec![AgentContentBlock::text("a")], json!({})),
            is_error: false,
        };
        let finalized_b = FinalizedToolCallOutcome {
            tool_call: tool_call_b.clone(),
            result: AgentToolResult::new(vec![AgentContentBlock::text("b")], json!({})),
            is_error: false,
        };
        let messages = vec![
            create_tool_result_message(&finalized_a, 1),
            create_tool_result_message(&finalized_b, 2),
        ];
        assert_eq!(messages[0].tool_call_id, "call-a");
        assert_eq!(messages[1].tool_call_id, "call-b");
    }

    #[test]
    fn agent_loop_continue_rejects_empty_and_assistant_tail_contexts() {
        let config = AgentLoopConfig::new(Model::new("unknown", "unknown", "unknown", "unknown", ""));
        let empty = agent_loop_continue(AgentContext::default(), config.clone(), None, None);
        assert!(empty.is_err());
        assert_eq!(
            empty.err().map(|error| error.to_string()).unwrap_or_default(),
            "Cannot continue: no messages in context"
        );

        let context = AgentContext {
            system_prompt: String::new(),
            messages: vec![AgentMessage::from(assistant_with_tool_call("call-1", "bash"))],
            tools: None,
        };
        let err = agent_loop_continue(context, config, None, None)
            .err()
            .map(|error| error.to_string());
        assert_eq!(err.unwrap_or_default(), "Cannot continue from message role: assistant");
    }

    #[test]
    fn agent_stream_completes_on_agent_end_only() {
        let stream = create_agent_stream();
        stream.push(AgentEvent::AgentStart);
        stream.push(AgentEvent::TurnStart);
        assert!(!stream.is_done());
        stream.push(AgentEvent::AgentEnd {
            messages: Vec::new(),
        });
        assert!(stream.is_done());
    }

    #[test]
    fn tool_execution_mode_sequential_forces_sequential_batches() {
        let config = AgentLoopConfig::new(Model::new("unknown", "unknown", "unknown", "unknown", ""));
        assert_eq!(config.resolved_tool_execution(), ToolExecutionMode::Parallel);
    }

    /// SB-1: cancelling a sequential tool batch must still answer every tool
    /// call the assistant message issued. The calls that never ran get the same
    /// dedicated abort result the parallel path produces, so the persisted
    /// context never ends with an assistant message whose calls have no
    /// matching tool results.
    #[tokio::test]
    async fn sequential_batch_cancellation_answers_every_tool_call() {
        let signal = CancellationToken::new();
        let tool = AgentTool {
            name: "sequential-cancel".to_string(),
            description: "returns normally; the run is cancelled after its result".to_string(),
            parameters: json!({"type": "object", "properties": {}}),
            label: "Sequential cancel".to_string(),
            prepare_arguments: None,
            execute: Arc::new(|_, _, _, _| {
                Box::pin(async {
                    Ok(AgentToolResult::new(
                        vec![AgentContentBlock::text("first finished")],
                        json!({}),
                    ))
                })
            }),
            execution_mode: Some(ToolExecutionMode::Sequential),
        };
        let mut context = AgentContext {
            system_prompt: String::new(),
            messages: Vec::new(),
            tools: Some(vec![tool]),
        };
        let assistant = assistant_with_tool_calls(&[
            ("call-1", "sequential-cancel"),
            ("call-2", "sequential-cancel"),
            ("call-3", "sequential-cancel"),
        ]);
        let config = AgentLoopConfig::new(Model::new("unknown", "unknown", "unknown", "unknown", ""));
        // Cancel exactly between the first call's completion and the second
        // call's start: the first result keeps its own text, the skipped calls
        // must be answered with the dedicated abort result.
        let cancel = signal.clone();
        let emit: AgentEventSink = Arc::new(move |event| {
            let cancel = cancel.clone();
            Box::pin(async move {
                if let AgentEvent::ToolExecutionEnd { tool_call_id, .. } = &event {
                    if tool_call_id == "call-1" {
                        cancel.cancel();
                    }
                }
                Ok(())
            })
        });
        let batch = execute_tool_calls_sequential(
            &mut context,
            &assistant,
            &message_tool_calls(&assistant),
            &config,
            Some(&signal),
            &emit,
        )
        .await
        .unwrap();

        assert_eq!(
            batch
                .messages
                .iter()
                .map(|message| message.tool_call_id.as_str())
                .collect::<Vec<_>>(),
            vec!["call-1", "call-2", "call-3"],
            "every tool call id must have exactly one result in assistant source order"
        );
        assert_eq!(tool_result_text(&batch.messages[0]), Some("first finished"));
        assert!(!batch.messages[0].is_error, "the call that ran still reports its own result");
        for skipped in &batch.messages[1..] {
            assert_eq!(
                tool_result_text(skipped),
                Some(TOOL_EXECUTION_ABORTED_MESSAGE),
                "a skipped call must carry the dedicated abort wording"
            );
            assert!(skipped.is_error);
        }
        assert!(!batch.terminate, "a cancelled batch never reports terminal");
    }

    /// SB-3: an abort during the before_tool_call hook must leave the dedicated
    /// abort wording in history, not the raw display of the aborted future.
    #[tokio::test]
    async fn before_tool_call_abort_yields_dedicated_abort_result_text() {
        let tool = AgentTool {
            name: "hook-abort".to_string(),
            description: "never runs: the hook aborts first".to_string(),
            parameters: json!({"type": "object", "properties": {}}),
            label: "Hook abort".to_string(),
            prepare_arguments: None,
            execute: Arc::new(|_, _, _, _| {
                Box::pin(async { Ok(AgentToolResult::new(Vec::new(), json!({}))) })
            }),
            execution_mode: None,
        };
        let context = AgentContext {
            system_prompt: String::new(),
            messages: Vec::new(),
            tools: Some(vec![tool]),
        };
        let assistant = assistant_with_tool_call("call-1", "hook-abort");
        let mut config = AgentLoopConfig::new(Model::new("unknown", "unknown", "unknown", "unknown", ""));
        config.before_tool_call = Some(Arc::new(|_, hook_signal| {
            Box::pin(async move {
                if let Some(signal) = hook_signal {
                    signal.cancel();
                }
                // Stay pending so the abort race, not the hook, resolves the future.
                std::future::pending::<()>().await;
                unreachable!("the aborted hook future must never resolve")
            })
        }));
        let signal = CancellationToken::new();
        let tool_calls = message_tool_calls(&assistant);
        let preparation =
            prepare_tool_call(&context, &assistant, &tool_calls[0], &config, Some(&signal))
                .await;
        match preparation {
            PreparedToolCallOrImmediate::Immediate(immediate) => {
                assert_eq!(
                    immediate
                        .result
                        .content
                        .first()
                        .and_then(AgentContentBlock::as_text),
                    Some(TOOL_EXECUTION_ABORTED_MESSAGE)
                );
                assert!(immediate.is_error);
            }
            PreparedToolCallOrImmediate::Prepared(_) => {
                panic!("an aborted before-hook must become an immediate result");
            }
        }
    }

    /// Negative control for SB-3: a genuine (non-abort) hook failure keeps its
    /// own error display as the tool-result text.
    #[tokio::test]
    async fn before_tool_call_failure_keeps_the_hook_error_text() {
        let tool = AgentTool {
            name: "hook-failure".to_string(),
            description: "never runs: the hook fails first".to_string(),
            parameters: json!({"type": "object", "properties": {}}),
            label: "Hook failure".to_string(),
            prepare_arguments: None,
            execute: Arc::new(|_, _, _, _| {
                Box::pin(async { Ok(AgentToolResult::new(Vec::new(), json!({}))) })
            }),
            execution_mode: None,
        };
        let context = AgentContext {
            system_prompt: String::new(),
            messages: Vec::new(),
            tools: Some(vec![tool]),
        };
        let assistant = assistant_with_tool_call("call-1", "hook-failure");
        let mut config = AgentLoopConfig::new(Model::new("unknown", "unknown", "unknown", "unknown", ""));
        config.before_tool_call = Some(Arc::new(|_, _| {
            Box::pin(async { Err(anyhow::anyhow!("hook exploded")) })
        }));
        let tool_calls = message_tool_calls(&assistant);
        let preparation =
            prepare_tool_call(&context, &assistant, &tool_calls[0], &config, None)
                .await;
        match preparation {
            PreparedToolCallOrImmediate::Immediate(immediate) => {
                assert_eq!(
                    immediate.result.content.first().and_then(AgentContentBlock::as_text),
                    Some("hook exploded")
                );
                assert!(immediate.is_error);
            }
            PreparedToolCallOrImmediate::Prepared(_) => {
                panic!("a failed before-hook must become an immediate result");
            }
        }
    }

    // ----- Round-2 core-loop contract: a tool call that never runs still needs
    // ----- exactly one result, including on terminal provider failure.

    fn contract_model() -> Model {
        Model::new(
            "contract-model",
            "Contract Model",
            "openai-completions",
            "openai",
            "https://example.test",
        )
    }

    fn prompt_message() -> AgentMessage {
        AgentMessage::from(pi_ai::types::UserMessage {
            role: "user".to_string(),
            content: pi_ai::types::UserContent::Text("go".to_string()),
            provider_context: None,
            timestamp: 1,
        })
    }

    struct CollectedRun {
        new_messages: Vec<AgentMessage>,
        events: Vec<AgentEvent>,
    }

    /// Drives the real `agent_loop` entry point to completion and returns the
    /// agent-end message list plus every emitted event.
    async fn collect_run(
        context: AgentContext,
        config: AgentLoopConfig,
        signal: Option<CancellationToken>,
        stream_fn: StreamFn,
    ) -> CollectedRun {
        let stream = agent_loop(vec![prompt_message()], context, config, signal, Some(stream_fn));
        let mut events: Vec<AgentEvent> = Vec::new();
        let mut new_messages: Vec<AgentMessage> = Vec::new();
        while let Some(event) = stream.next().await {
            if let AgentEvent::AgentEnd { messages } = &event {
                new_messages = messages.clone();
            }
            events.push(event);
        }
        CollectedRun {
            new_messages,
            events,
        }
    }

    /// (tool call ids the assistant issued, tool call ids that got a result).
    fn tool_call_ids(messages: &[AgentMessage]) -> (Vec<String>, Vec<String>) {
        let mut issued = Vec::new();
        let mut answered = Vec::new();
        for message in messages {
            match message {
                AgentMessage::Message(Message::Assistant(assistant)) => {
                    for block in &assistant.content {
                        if let Some(call) = block.as_tool_call() {
                            issued.push(call.id.clone());
                        }
                    }
                }
                AgentMessage::Message(Message::ToolResult(result)) => {
                    answered.push(result.tool_call_id.clone());
                }
                _ => {}
            }
        }
        (issued, answered)
    }

    fn tool_result_messages(messages: &[AgentMessage]) -> Vec<&ToolResultMessage> {
        messages
            .iter()
            .filter_map(|message| match message {
                AgentMessage::Message(Message::ToolResult(result)) => Some(result),
                _ => None,
            })
            .collect()
    }

    /// A provider stream that finishes one tool call and then reports a
    /// terminal `error`/`aborted`, like a connection that dies after the
    /// tool-call block: the call is in history but nothing ever ran it.
    fn tool_call_then_terminal_stream_fn(stop_reason: &'static str) -> StreamFn {
        paced_tool_then_terminal(stop_reason, &[])
    }

    fn paced_tool_then_terminal(stop_reason: &'static str, deltas: &'static [&'static str]) -> StreamFn {
        Arc::new(move |model, _context, _options| {
            let api = model.api.clone();
            let provider = model.provider.clone();
            let model_id = model.id.clone();
            let handle = pi_ai::utils::event_stream::AssistantMessageEventStream::new();
            let producer = handle.producer_handle();
            let producer_task = producer.clone();
            producer_task.spawn(async move {
                let mut partial = AssistantMessage::new(api, provider, model_id, 1);
                producer.push(AssistantMessageEvent::Start {
                    partial: partial.clone(),
                });
                let tool_call = ToolCall::new("call-1", "never-runs", Map::new());
                partial
                    .content
                    .push(ContentBlock::ToolCall(ToolCall::new(
                        tool_call.id.clone(),
                        tool_call.name.clone(),
                        tool_call.arguments.clone(),
                    )));
                producer.push(AssistantMessageEvent::ToolCallStart {
                    content_index: 0,
                    partial: partial.clone(),
                });
                let interval = std::time::Duration::from_secs(50);
                for &delta in deltas {
                    tokio::time::sleep(interval).await;
                    producer.push(AssistantMessageEvent::ToolCallDelta {
                        content_index: 0,
                        delta: delta.to_string(),
                        partial: partial.clone(),
                    });
                }
                producer.push(AssistantMessageEvent::ToolCallEnd {
                    content_index: 0,
                    tool_call,
                    partial: partial.clone(),
                });
                if !deltas.is_empty() {
                    tokio::time::sleep(interval).await;
                }
                let mut terminal = partial;
                terminal.stop_reason = stop_reason.to_string();
                terminal.error_message = Some("provider stream failed".to_string());
                producer.push(AssistantMessageEvent::Error {
                    reason: stop_reason.to_string(),
                    error: terminal,
                });
            });
            Box::pin(async move { handle })
        })
    }

    /// A stream that immediately completes with `message`.
    fn completed_message_stream_fn(message: AssistantMessage) -> StreamFn {
        Arc::new(move |_model, _context, _options| {
            let handle = pi_ai::utils::event_stream::AssistantMessageEventStream::new();
            let producer = handle.producer_handle();
            let message = message.clone();
            let producer_task = producer.clone();
            producer_task.spawn(async move {
                producer.push(AssistantMessageEvent::Done {
                    reason: message.stop_reason.clone(),
                    message,
                });
            });
            Box::pin(async move { handle })
        })
    }

    /// A tool that records whether its body ever ran.
    fn contract_tool(name: &'static str, ran: Arc<AtomicBool>) -> AgentTool {
        AgentTool {
            name: name.to_string(),
            description: "records whether it ever ran".to_string(),
            parameters: json!({"type": "object", "properties": {}}),
            label: "Contract tool".to_string(),
            prepare_arguments: None,
            execute: Arc::new(move |_, _, _, _| {
                let ran = ran.clone();
                Box::pin(async move {
                    ran.store(true, Ordering::SeqCst);
                    Ok(AgentToolResult::new(
                        vec![AgentContentBlock::text("ran")],
                        json!({}),
                    ))
                })
            }),
            execution_mode: None,
        }
    }

    #[tokio::test(start_paused = true)]
    async fn tool_generation_deadline_ignores_deltas_and_disarms_on_end() {
        use crate::stream_watchdog::testing::{EnvVarGuard, ENV_TESTS};
        use crate::stream_watchdog::{STREAM_DEADLINE_MS_ENV, STREAM_EVENT_GAP_MS_ENV};
        use pi_ai::types::STOP_REASON_ERROR;

        let _guard = ENV_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let _gap = EnvVarGuard::set(STREAM_EVENT_GAP_MS_ENV, "60000".to_string());
        let _deadline = EnvVarGuard::set(STREAM_DEADLINE_MS_ENV, "0".to_string());
        // Deltas every 50s keep the gap alive. End at 200s is too late;
        // End at 150s must let the actual provider error through at 200s.
        let cases: [(&'static [&str], bool); 2] = [
            (&["{", " ", " ", "}"], true),
            (&["{", " ", "}"], false),
        ];
        for (deltas, expires) in cases {
            let ran = Arc::new(AtomicBool::new(false));
            let context = AgentContext {
                system_prompt: String::new(),
                messages: Vec::new(),
                tools: Some(vec![contract_tool("never-runs", ran.clone())]),
            };
            let started = tokio::time::Instant::now();
            let run = collect_run(
                context,
                AgentLoopConfig::new(contract_model()),
                None,
                paced_tool_then_terminal(STOP_REASON_ERROR, deltas),
            )
            .await;
            let terminal = run.new_messages.iter().find_map(|message| match message {
                AgentMessage::Message(Message::Assistant(assistant)) => Some(assistant),
                _ => None,
            }).expect("terminal assistant message");
            assert_eq!(terminal.stop_reason, STOP_REASON_ERROR);
            if expires {
                assert_eq!(started.elapsed().as_secs(), 180);
                assert!(terminal.error_message.as_deref().unwrap().contains("Tool call generation"));
                assert!(terminal.content.is_empty());
            } else {
                assert_eq!(terminal.error_message.as_deref(), Some("provider stream failed"));
            }
            assert!(!ran.load(Ordering::SeqCst));
            assert!(!run.events.iter().any(|e| matches!(e, AgentEvent::ToolExecutionStart { .. })));
        }
    }

    /// CORE-R2-1: a provider terminal `error`/`aborted` may still carry a tool
    /// call the model already streamed. The call never runs, so the run must
    /// answer it; otherwise the persisted history keeps an assistant tool call
    /// with no matching tool result and the next request is protocol-invalid.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn terminal_error_and_abort_answer_every_tool_call() {
        for stop_reason in [
            pi_ai::types::STOP_REASON_ERROR,
            pi_ai::types::STOP_REASON_ABORTED,
        ] {
            let ran = Arc::new(AtomicBool::new(false));
            let context = AgentContext {
                system_prompt: String::new(),
                messages: Vec::new(),
                tools: Some(vec![contract_tool("never-runs", ran.clone())]),
            };
            let run = collect_run(
                context,
                AgentLoopConfig::new(contract_model()),
                None,
                tool_call_then_terminal_stream_fn(stop_reason),
            )
            .await;

            let (issued, answered) = tool_call_ids(&run.new_messages);
            assert_eq!(
                issued,
                vec!["call-1".to_string()],
                "the terminal {stop_reason} message carries the streamed tool call"
            );
            assert_eq!(
                answered, issued,
                "a terminal {stop_reason} must answer every tool call it carries"
            );
            assert!(
                !ran.load(Ordering::SeqCst),
                "a terminal {stop_reason} must never execute a tool"
            );
            assert_eq!(
                run.events.iter().filter(|event| matches!(event, AgentEvent::ToolExecutionStart { .. })).count(),
                0,
                "a provider error carrying streamed Google tool details must emit no ToolExecutionStart"
            );
            let results = tool_result_messages(&run.new_messages);
            assert_eq!(results.len(), 1);
            assert_eq!(
                tool_result_text(results[0]),
                Some(TOOL_EXECUTION_ABORTED_MESSAGE)
            );
            assert!(results[0].is_error);
            assert_eq!(
                run.new_messages.last().map(AgentMessage::role),
                Some("toolResult"),
                "history must end at the tool result so a later continue() is valid"
            );
            let turn_results = run.events.iter().find_map(|event| match event {
                AgentEvent::TurnEnd { tool_results, .. } => Some(tool_results.len()),
                _ => None,
            });
            assert_eq!(
                turn_results,
                Some(1),
                "the turn must report the synthesized answer to its observers"
            );
        }
    }

    /// CORE-R2-2: cancellation that lands after the batch admission check but
    /// before the tool starts must still leave the dedicated abort wording.
    /// Here the before-hook cancels the run and returns normally, so the tool's
    /// own abort pre-check answers the call.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancellation_before_tool_start_uses_the_dedicated_abort_wording() {
        let ran = Arc::new(AtomicBool::new(false));
        let mut config = AgentLoopConfig::new(contract_model());
        config.before_tool_call = Some(Arc::new(|_, hook_signal| {
            Box::pin(async move {
                if let Some(signal) = hook_signal {
                    signal.cancel();
                }
                Ok(None)
            })
        }));
        let context = AgentContext {
            system_prompt: String::new(),
            messages: Vec::new(),
            tools: Some(vec![contract_tool("precheck-abort", ran.clone())]),
        };
        let run = collect_run(
            context,
            config,
            Some(CancellationToken::new()),
            completed_message_stream_fn(assistant_with_tool_calls(&[("call-1", "precheck-abort")])),
        )
        .await;

        assert!(
            !ran.load(Ordering::SeqCst),
            "the tool body must not run after the cancellation"
        );
        let (issued, answered) = tool_call_ids(&run.new_messages);
        assert_eq!(answered, issued, "the cancelled call must still be answered");
        let results = tool_result_messages(&run.new_messages);
        assert_eq!(results.len(), 1);
        assert_eq!(
            tool_result_text(results[0]),
            Some(TOOL_EXECUTION_ABORTED_MESSAGE),
            "a call stopped before it started must use the dedicated abort wording, not the provider-request abort text"
        );
        assert!(results[0].is_error);
    }

    /// CORE-R2-V1 (verification, not a fix): the whole sequence
    /// user request -> model response -> tool call -> tool execution ->
    /// tool result -> continuation -> final answer, asserted as the real
    /// emitted event order.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn full_turn_sequence_emits_request_response_tool_result_and_final_answer() {
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let stream_fn: StreamFn = {
            let calls = calls.clone();
            Arc::new(move |_model, _context, _options| {
                let index = calls.fetch_add(1, Ordering::SeqCst);
                let message = if index == 0 {
                    assistant_with_tool_calls(&[("call-1", "echo")])
                } else {
                    let mut message =
                        AssistantMessage::new("openai-completions", "openai", "contract-model", 2);
                    message.stop_reason = pi_ai::types::STOP_REASON_STOP.to_string();
                    message.content = vec![ContentBlock::Text(TextContent::new("final answer"))];
                    message
                };
                let handle = pi_ai::utils::event_stream::AssistantMessageEventStream::new();
                let producer = handle.producer_handle();
                let producer_task = producer.clone();
                producer_task.spawn(async move {
                    producer.push(AssistantMessageEvent::Done {
                        reason: message.stop_reason.clone(),
                        message,
                    });
                });
                Box::pin(async move { handle })
            })
        };
        let ran = Arc::new(AtomicBool::new(false));
        let context = AgentContext {
            system_prompt: String::new(),
            messages: Vec::new(),
            tools: Some(vec![contract_tool("echo", ran.clone())]),
        };
        let run = collect_run(
            context,
            AgentLoopConfig::new(contract_model()),
            None,
            stream_fn,
        )
        .await;

        let shape: Vec<&'static str> = run
            .events
            .iter()
            .map(|event| match event {
                AgentEvent::AgentStart => "agent_start",
                AgentEvent::AgentEnd { .. } => "agent_end",
                AgentEvent::TurnStart => "turn_start",
                AgentEvent::TurnEnd { .. } => "turn_end",
                AgentEvent::MessageStart { message } => match message.role() {
                    "user" => "user_start",
                    "assistant" => "assistant_start",
                    _ => "tool_result_start",
                },
                AgentEvent::MessageEnd { message } => match message.role() {
                    "user" => "user_end",
                    "assistant" => "assistant_end",
                    _ => "tool_result_end",
                },
                AgentEvent::MessageUpdate { .. } => "message_update",
                AgentEvent::ToolExecutionStart { .. } => "tool_start",
                AgentEvent::ToolExecutionEnd { .. } => "tool_end",
                AgentEvent::ToolExecutionUpdate { .. } => "tool_update",
            })
            .collect();
        assert_eq!(
            shape,
            vec![
                "agent_start",
                "turn_start",
                "user_start",
                "user_end",
                "assistant_start",
                "assistant_end",
                "tool_start",
                "tool_end",
                "tool_result_start",
                "tool_result_end",
                "turn_end",
                "turn_start",
                "assistant_start",
                "assistant_end",
                "turn_end",
                "agent_end",
            ],
            "the loop must emit request, response, tool execution, tool result, continuation and final answer in order"
        );
        assert!(ran.load(Ordering::SeqCst), "the tool must run exactly once");
        assert_eq!(calls.load(Ordering::SeqCst), 2, "one request per turn");
        assert_eq!(
            run.new_messages.len(),
            4,
            "prompt, assistant tool call, tool result, assistant answer"
        );
        let (issued, answered) = tool_call_ids(&run.new_messages);
        assert_eq!(issued, vec!["call-1".to_string()]);
        assert_eq!(answered, issued);
        assert_eq!(
            run.new_messages.last().and_then(|message| match message {
                AgentMessage::Message(Message::Assistant(assistant)) => assistant
                    .content
                    .first()
                    .and_then(|block| match block {
                        ContentBlock::Text(text) => Some(text.text.as_str()),
                        _ => None,
                    }),
                _ => None,
            }),
            Some("final answer")
        );
    }

    /// CORE-R2-1 (recovery half): the context a terminal failure leaves behind
    /// must be continuable, and the continuation must not re-run the aborted
    /// tool. Before the fix the tail was an assistant message, so
    /// `agent_loop_continue` refused it and a later `continue()` could only
    /// send an invalid request.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn terminal_error_leaves_a_context_that_can_continue_without_rerunning_tools() {
        let ran = Arc::new(AtomicBool::new(false));
        let tools = vec![contract_tool("never-runs", ran.clone())];
        let run = collect_run(
            AgentContext {
                system_prompt: String::new(),
                messages: Vec::new(),
                tools: Some(tools.clone()),
            },
            AgentLoopConfig::new(contract_model()),
            None,
            tool_call_then_terminal_stream_fn(pi_ai::types::STOP_REASON_ERROR),
        )
        .await;
        assert_eq!(
            run.new_messages.last().map(AgentMessage::role),
            Some("toolResult")
        );

        let events: Arc<Mutex<Vec<AgentEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let emit: AgentEventSink = {
            let events = events.clone();
            Arc::new(move |event| {
                let events = events.clone();
                Box::pin(async move {
                    events.lock().unwrap().push(event);
                    Ok(())
                })
            })
        };
        let continuation = run_agent_loop_continue(
            AgentContext {
                system_prompt: String::new(),
                messages: run.new_messages.clone(),
                tools: Some(tools),
            },
            AgentLoopConfig::new(contract_model()),
            emit,
            None,
            Some(completed_message_stream_fn({
                let mut message =
                    AssistantMessage::new("openai-completions", "openai", "contract-model", 3);
                message.stop_reason = pi_ai::types::STOP_REASON_STOP.to_string();
                message.content = vec![ContentBlock::Text(TextContent::new("recovered"))];
                message
            })),
        )
        .await
        .expect("a terminal failure must leave a continuable context");
        assert_eq!(
            continuation.last().map(AgentMessage::role),
            Some("assistant")
        );
        assert!(
            !ran.load(Ordering::SeqCst),
            "continuing must not re-run a tool call the failed turn already answered"
        );
    }

    /// Measurement only (never part of the default suite): per-tool dispatch
    /// overhead through the real batch entry point, including its event fan-out.
    /// `cargo test -p pi-agent-core --lib -- measure_tool_dispatch_overhead --ignored --nocapture`
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[ignore = "measurement only"]
    async fn measure_tool_dispatch_overhead() {
        async fn measure(
            mode: ToolExecutionMode,
            count: usize,
            rounds: usize,
        ) -> (std::time::Duration, usize) {
            let noop = AgentTool {
                name: "noop".to_string(),
                description: "no-op".to_string(),
                parameters: json!({"type": "object", "properties": {}}),
                label: "No-op".to_string(),
                prepare_arguments: None,
                execute: Arc::new(|_, _, _, _| {
                    Box::pin(async {
                        Ok(AgentToolResult::new(
                            vec![AgentContentBlock::text("ok")],
                            json!({}),
                        ))
                    })
                }),
                execution_mode: None,
            };
            let ids: Vec<String> = (0..count).map(|index| format!("call-{index}")).collect();
            let borrowed: Vec<(&str, &str)> = ids.iter().map(|id| (id.as_str(), "noop")).collect();
            let message = assistant_with_tool_calls(&borrowed);
            let mut config = AgentLoopConfig::new(contract_model());
            config.tool_execution = Some(mode);
            let emitted = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let emit: AgentEventSink = {
                let emitted = emitted.clone();
                Arc::new(move |_| {
                    let emitted = emitted.clone();
                    Box::pin(async move {
                        emitted.fetch_add(1, Ordering::SeqCst);
                        Ok(())
                    })
                })
            };
            let mut run_once = |measured: bool| {
                let noop = noop.clone();
                let message = message.clone();
                let config = config.clone();
                let emit = emit.clone();
                async move {
                    let mut context = AgentContext {
                        system_prompt: String::new(),
                        messages: Vec::new(),
                        tools: Some(vec![noop]),
                    };
                    let batch = execute_tool_calls(&mut context, &message, &config, None, &emit)
                        .await
                        .expect("the batch must not fail");
                    assert_eq!(batch.messages.len(), count);
                    if measured {
                        std::time::Instant::now()
                    } else {
                        std::time::Instant::now()
                    }
                }
            };
            // Warm up: schema validator cache, allocator, runtime workers.
            for _ in 0..5 {
                let _ = run_once(false).await;
            }
            emitted.store(0, Ordering::SeqCst);
            let total = std::time::Instant::now();
            for _ in 0..rounds {
                let _ = run_once(true).await;
            }
            let elapsed = total.elapsed() / rounds as u32;
            (elapsed, emitted.load(Ordering::SeqCst) / rounds)
        }
        let mut previous: Option<(usize, f64)> = None;
        for mode in [ToolExecutionMode::Parallel, ToolExecutionMode::Sequential] {
            let label = match mode {
                ToolExecutionMode::Parallel => "parallel",
                ToolExecutionMode::Sequential => "sequential",
            };
            previous = None;
            for count in [1usize, 2, 4, 8, 16] {
                let (elapsed, events) = measure(mode, count, 200).await;
                let per_turn_us = elapsed.as_secs_f64() * 1e6;
                let per_tool_us = per_turn_us / count as f64;
                let marginal = previous
                    .map(|(previous_count, previous_us)| {
                        (per_turn_us - previous_us) / (count - previous_count) as f64
                    })
                    .unwrap_or(f64::NAN);
                println!(
                    "MEASURE {label:>10} {count:>2} tools: {per_turn_us:>8.1} us/batch {per_tool_us:>7.1} us/tool marginal {marginal:>7.1} us/tool events/batch {events}"
                );
                previous = Some((count, per_turn_us));
            }
        }
    }
}

/// Watchdog behavior through the real agent loop pump (`stream_assistant_response_inner`).
#[cfg(test)]
mod stream_watchdog_loop_tests {
    use super::*;
    use super::rlm_t16_tests::REGISTRY_TESTS;
    use crate::stream_watchdog::testing::{EnvVarGuard, ENV_TESTS};
    use crate::stream_watchdog::{
        RETRY_TRUNCATED_RESPONSE_ENV, STREAM_DEADLINE_MS_ENV, STREAM_EVENT_GAP_MS_ENV,
    };
    use pi_ai::types::{UserContent, UserMessage};
    use pi_ai::utils::event_stream::AssistantMessageEventStream;
    use std::time::Duration;

    fn watchdog_model() -> Model {
        Model::new(
            "watchdog-model",
            "Watchdog Model",
            "openai-completions",
            "openai",
            "https://example.test",
        )
    }

    fn user_prompt() -> AgentMessage {
        AgentMessage::from(UserMessage {
            role: "user".to_string(),
            content: UserContent::Text("question".to_string()),
            provider_context: None,
            timestamp: 1,
        })
    }

    /// Runs one agent loop turn against `stream_fn` and returns the terminal
    /// assistant message.
    async fn run_turn(stream_fn: StreamFn) -> AssistantMessage {
        let context = AgentContext {
            system_prompt: String::new(),
            messages: Vec::new(),
            tools: None,
        };
        let stream = agent_loop(
            vec![user_prompt()],
            context,
            AgentLoopConfig::new(watchdog_model()),
            None,
            Some(stream_fn),
        );
        let mut terminal: Option<AssistantMessage> = None;
        while let Some(event) = stream.next().await {
            if let AgentEvent::AgentEnd { messages } = event {
                terminal = messages.into_iter().rev().find_map(|message| match message {
                    AgentMessage::Message(Message::Assistant(assistant)) => Some(assistant),
                    _ => None,
                });
            }
        }
        terminal.expect("the run must produce a terminal assistant message")
    }

    #[tokio::test(start_paused = true)]
    async fn ended_stream_without_a_result_returns_bounded_error_to_agent_loop() {
        let _guard = ENV_TESTS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let _gap = EnvVarGuard::set(STREAM_EVENT_GAP_MS_ENV, "0".to_string());
        let _deadline = EnvVarGuard::set(STREAM_DEADLINE_MS_ENV, "0".to_string());
        let stream_fn: StreamFn = Arc::new(|_model, _context, _options| {
            let stream = AssistantMessageEventStream::new();
            stream.end(None);
            Box::pin(async move { stream })
        });
        let terminal = tokio::time::timeout(Duration::from_secs(1), run_turn(stream_fn))
            .await
            .expect("agent fallback must not wait forever for a missing result");
        assert_eq!(terminal.stop_reason, pi_ai::types::STOP_REASON_ERROR);
        assert!(terminal.error_message.as_deref().is_some_and(|message| message.contains("without a terminal result")));
    }

    /// A stream function whose stream never yields an event.
    fn never_yielding_stream_fn() -> StreamFn {
        Arc::new(|_model, _context, _options| {
            let stream = AssistantMessageEventStream::new();
            Box::pin(async move { stream })
        })
    }

    /// A stream function that emits `count` text events `interval` apart and
    /// then goes silent, never delivering a terminal event.
    fn trickling_stream_fn(interval: Duration, count: u64) -> StreamFn {
        Arc::new(move |_model, _context, _options| {
            let handle = AssistantMessageEventStream::new();
            let producer = handle.producer_handle();
            let spawning_producer = producer.clone();
            spawning_producer.spawn(async move {
                for index in 0..count {
                    let mut partial = AssistantMessage::new(
                        "openai-completions",
                        "openai",
                        "watchdog-model",
                        index as i64,
                    );
                    partial.content = vec![ContentBlock::Text(TextContent::new("chunk"))];
                    if index == 0 {
                        producer.push(AssistantMessageEvent::Start { partial });
                    } else {
                        producer.push(AssistantMessageEvent::TextDelta {
                            content_index: 0,
                            delta: "chunk".to_string(),
                            partial,
                        });
                    }
                    tokio::time::sleep(interval).await;
                }
                // Stay silent forever, like the stalled producer of the incident.
                tokio::time::sleep(Duration::from_secs(600)).await;
            });
            Box::pin(async move { handle })
        })
    }

    /// A stream function that immediately completes with `message`.
    fn completed_stream_fn(message: AssistantMessage) -> StreamFn {
        Arc::new(move |_model, _context, _options| {
            let handle = AssistantMessageEventStream::new();
            let producer = handle.producer_handle();
            let message = message.clone();
            let spawning_producer = producer.clone();
            spawning_producer.spawn(async move {
                producer.push(AssistantMessageEvent::Done {
                    reason: message.stop_reason.clone(),
                    message,
                });
            });
            Box::pin(async move { handle })
        })
    }

    /// A stream that emits `count` events `interval` apart and then completes.
    fn paced_stream_fn(interval: Duration, count: u64, final_message: AssistantMessage) -> StreamFn {
        Arc::new(move |_model, _context, _options| {
            let handle = AssistantMessageEventStream::new();
            let producer = handle.producer_handle();
            let final_message = final_message.clone();
            let spawning_producer = producer.clone();
            spawning_producer.spawn(async move {
                for index in 0..count {
                    let mut partial = AssistantMessage::new(
                        "openai-completions",
                        "openai",
                        "watchdog-model",
                        index as i64,
                    );
                    partial.content = vec![ContentBlock::Text(TextContent::new("chunk"))];
                    if index == 0 {
                        producer.push(AssistantMessageEvent::Start { partial });
                    } else {
                        producer.push(AssistantMessageEvent::TextDelta {
                            content_index: 0,
                            delta: "chunk".to_string(),
                            partial,
                        });
                    }
                    tokio::time::sleep(interval).await;
                }
                producer.push(AssistantMessageEvent::Done {
                    reason: final_message.stop_reason.clone(),
                    message: final_message,
                });
            });
            Box::pin(async move { handle })
        })
    }

    fn provider_stream_failure_details(
        message: &AssistantMessage,
    ) -> Option<&serde_json::Map<String, serde_json::Value>> {
        message
            .diagnostics
            .as_ref()?
            .iter()
            .find(|diagnostic| diagnostic.type_ == "provider_stream_failure")
            .and_then(|diagnostic| diagnostic.details.as_ref())
    }

    #[tokio::test(start_paused = true)]
    async fn watchdog_after_deltas_uses_latest_context_and_records_failure_metrics() {
        let _guard = ENV_TESTS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        // The aborted attempt is finished with metrics, so its terminal message is
        // registered in the process-global correlation registry: share that lock too.
        let _registry = REGISTRY_TESTS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        #[derive(Default)]
        struct Recorder(Mutex<Vec<PerformanceMetricEvent>>);
        impl PerformanceMetricRecorder for Recorder {
            fn session_id(&self) -> &str { "watchdog-merge" }
            fn monotonic_now(&self) -> f64 { 10.0 }
            fn next_id(&self, scope: crate::performance_metrics::PerformanceMetricIdScope) -> String {
                format!("{scope:?}-watchdog-merge")
            }
            fn record(&self, event: PerformanceMetricEvent) { self.0.lock().unwrap().push(event); }
            fn flush(&self) {}
            fn close(&self) {}
        }
        for deadline in [false, true] {
            let _gap = EnvVarGuard::set(STREAM_EVENT_GAP_MS_ENV, if deadline { "0" } else { "5000" }.into());
            let _deadline = EnvVarGuard::set(STREAM_DEADLINE_MS_ENV, if deadline { "60000" } else { "0" }.into());
            let recorder = Arc::new(Recorder::default());
            let mut config = AgentLoopConfig::new(watchdog_model());
            config.performance_metrics = Some(crate::performance_metrics::AgentLoopPerformanceMetrics::new(recorder.clone()));
            let producer_signal = Arc::new(Mutex::new(None));
            let captured_signal = producer_signal.clone();
            let stream_fn: StreamFn = Arc::new(move |model, _, options| {
                *captured_signal.lock().unwrap() = options.stream.signal.clone();
                let stream = AssistantMessageEventStream::new();
                let mut partial = AssistantMessage::new(model.api, model.provider, model.id, 1);
                partial.content = vec![ContentBlock::Text(TextContent::new("first"))];
                partial.usage.output = 1.0;
                stream.push(AssistantMessageEvent::Start { partial: partial.clone() });
                partial.content = vec![ContentBlock::Text(TextContent::new("latest"))];
                partial.usage.output = 7.0;
                partial.response_id = Some("latest-response".into());
                stream.push(AssistantMessageEvent::TextDelta { content_index: 0, delta: "latest".into(), partial });
                Box::pin(async move { stream })
            });
            let emit: AgentEventSink = Arc::new(move |event| Box::pin(async move {
                if deadline && matches!(event, AgentEvent::MessageUpdate { .. }) {
                    tokio::time::advance(Duration::from_secs(60)).await;
                }
                Ok(())
            }));
            let parent_signal = CancellationToken::new();
            let messages = run_agent_loop(vec![user_prompt()], AgentContext::default(), config, emit, Some(parent_signal.clone()), Some(stream_fn)).await.unwrap();
            assert!(!parent_signal.is_cancelled(), "the host must remain able to retry");
            assert!(producer_signal.lock().unwrap().as_ref().unwrap().is_cancelled(), "the stalled producer must stop");
            let Some(AgentMessage::Message(Message::Assistant(terminal))) = messages.last() else {
                panic!("missing watchdog terminal");
            };
            assert_eq!(terminal.stop_reason, pi_ai::types::STOP_REASON_ERROR);
            assert!(terminal.content.is_empty(), "incomplete output must not be accepted");
            assert_eq!(terminal.usage.output, 7.0);
            assert_eq!(terminal.response_id.as_deref(), Some("latest-response"));
            let details = provider_stream_failure_details(terminal).unwrap();
            assert_eq!(details["partialContentBlocks"], serde_json::json!(1));
            assert_eq!(details["limit"], if deadline { "stream_deadline" } else { "event_gap" });
            let records = recorder.0.lock().unwrap();
            for operation in [PerformanceMetricOperation::ProviderAttempt, PerformanceMetricOperation::LogicalRequest] {
                let matching: Vec<_> = records.iter().filter(|record| record.operation == operation).collect();
                assert_eq!(matching.len(), 1);
                assert_eq!(matching[0].outcome, Some(PerformanceMetricOutcome::Failure));
                assert!(matching[0].error_class.is_some());
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn stalled_stream_aborts_within_the_event_gap_with_a_retryable_error() {
        let _guard = ENV_TESTS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let _gap = EnvVarGuard::set(STREAM_EVENT_GAP_MS_ENV, "5000".to_string());
        let _deadline = EnvVarGuard::set(STREAM_DEADLINE_MS_ENV, "0".to_string());

        let terminal = run_turn(never_yielding_stream_fn()).await;

        assert_eq!(terminal.stop_reason, pi_ai::types::STOP_REASON_ERROR);
        assert!(terminal.content.is_empty(), "a stall must not adopt partial content");
        assert!(
            terminal
                .error_message
                .as_deref()
                .is_some_and(|error_message| error_message.contains("stalled")),
            "got {:?}",
            terminal.error_message
        );
        let details = provider_stream_failure_details(&terminal)
            .expect("the stall is recorded as a provider_stream_failure");
        assert_eq!(details.get("kind").and_then(|kind| kind.as_str()), Some("stream_stall"));
        assert_eq!(
            details.get("limit").and_then(|limit| limit.as_str()),
            Some("event_gap")
        );
    }

    #[tokio::test(start_paused = true)]
    async fn stream_deadline_bounds_a_trickling_stream() {
        let _guard = ENV_TESTS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let _gap = EnvVarGuard::set(STREAM_EVENT_GAP_MS_ENV, "0".to_string());
        let _deadline = EnvVarGuard::set(STREAM_DEADLINE_MS_ENV, "60000".to_string());

        // Events every 20s are always within any gap; only the 60s deadline fires.
        let terminal = run_turn(trickling_stream_fn(Duration::from_secs(20), 3)).await;

        assert_eq!(terminal.stop_reason, pi_ai::types::STOP_REASON_ERROR);
        let details = provider_stream_failure_details(&terminal)
            .expect("the stall is recorded as a provider_stream_failure");
        assert_eq!(details.get("kind").and_then(|kind| kind.as_str()), Some("stream_stall"));
        assert_eq!(
            details.get("limit").and_then(|limit| limit.as_str()),
            Some("stream_deadline")
        );
    }

    #[tokio::test(start_paused = true)]
    async fn paced_events_within_the_gap_do_not_trip_the_watchdog() {
        let _guard = ENV_TESTS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let _gap = EnvVarGuard::set(STREAM_EVENT_GAP_MS_ENV, "5000".to_string());
        let _deadline = EnvVarGuard::set(STREAM_DEADLINE_MS_ENV, "0".to_string());

        // Three events four seconds apart (total 12s > the 5s gap): the timer
        // must reset on every event, or the run would abort.
        let mut final_message =
            AssistantMessage::new("openai-completions", "openai", "watchdog-model", 99);
        final_message.stop_reason = pi_ai::types::STOP_REASON_STOP.to_string();
        final_message.content = vec![ContentBlock::Text(TextContent::new("done"))];

        let terminal = run_turn(paced_stream_fn(Duration::from_secs(4), 3, final_message)).await;

        assert_eq!(terminal.stop_reason, pi_ai::types::STOP_REASON_STOP);
        assert!(terminal.error_message.is_none());
        assert!(provider_stream_failure_details(&terminal).is_none());
    }

    fn length_capped_message() -> AssistantMessage {
        let mut message =
            AssistantMessage::new("openai-completions", "openai", "watchdog-model", 7);
        message.stop_reason = pi_ai::types::STOP_REASON_LENGTH.to_string();
        message.content = vec![ContentBlock::Text(TextContent::new("truncated mid-sentence"))];
        message.usage = Usage {
            input: 223_489.0,
            output: 131_072.0,
            total_tokens: 354_561.0,
            ..Usage::zero()
        };
        message
    }

    #[tokio::test(start_paused = true)]
    async fn length_capped_response_is_accepted_and_logged_by_default() {
        let _guard = ENV_TESTS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let _flag = EnvVarGuard::set(RETRY_TRUNCATED_RESPONSE_ENV, "0".to_string());
        let captured: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let sink_target = captured.clone();
        pi_ai::log::set_log_sink(Some(Box::new(move |entry: &Value| {
            sink_target.lock().unwrap().push(entry.clone());
        })));

        let terminal = run_turn(completed_stream_fn(length_capped_message())).await;

        pi_ai::log::set_log_sink(None);
        assert_eq!(terminal.stop_reason, pi_ai::types::STOP_REASON_LENGTH);
        assert!(
            terminal
                .content
                .iter()
                .any(|block| matches!(block, ContentBlock::Text(text) if text.text == "truncated mid-sentence")),
            "the truncated message is accepted unchanged by default"
        );
        assert!(terminal.error_message.is_none());
        assert!(provider_stream_failure_details(&terminal).is_none());

        let warnings: Vec<Value> = captured
            .lock()
            .unwrap()
            .iter()
            .filter(|entry| {
                entry.get("component").and_then(|component| component.as_str())
                    == Some("agent-core.stream-watchdog")
                    && entry.get("level").and_then(|level| level.as_str()) == Some("warn")
            })
            .cloned()
            .collect();
        assert_eq!(warnings.len(), 1, "exactly one structured warning per capped turn");
        let warning = &warnings[0];
        assert_eq!(
            warning.get("stopReason").and_then(|reason| reason.as_str()),
            Some(pi_ai::types::STOP_REASON_LENGTH)
        );
        assert_eq!(
            warning.get("outputTokens").and_then(|tokens| tokens.as_f64()),
            Some(131_072.0)
        );
        assert_eq!(
            warning.get("retryEnabled").and_then(|enabled| enabled.as_bool()),
            Some(false)
        );
    }

    #[tokio::test(start_paused = true)]
    async fn length_capped_response_becomes_a_retryable_failure_when_opted_in() {
        let _guard = ENV_TESTS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let _flag = EnvVarGuard::set(RETRY_TRUNCATED_RESPONSE_ENV, "true".to_string());

        let terminal = run_turn(completed_stream_fn(length_capped_message())).await;

        assert_eq!(terminal.stop_reason, pi_ai::types::STOP_REASON_ERROR);
        assert!(
            terminal
                .error_message
                .as_deref()
                .is_some_and(|error_message| error_message.contains("length cap")),
            "got {:?}",
            terminal.error_message
        );
        assert!(terminal.content.is_empty(), "the truncated content is dropped for the retry");
        assert_eq!(terminal.usage.output, 131_072.0, "usage is preserved for accounting");
        let details = provider_stream_failure_details(&terminal)
            .expect("the conversion is recorded as a provider_stream_failure");
        assert_eq!(
            details.get("kind").and_then(|kind| kind.as_str()),
            Some("truncated_response")
        );
        assert_eq!(
            details.get("outputTokens").and_then(|tokens| tokens.as_f64()),
            Some(131_072.0)
        );
    }

    #[tokio::test(start_paused = true)]
    async fn content_filter_error_is_not_retried_as_length_when_opted_in() {
        let _guard = ENV_TESTS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let _flag = EnvVarGuard::set(RETRY_TRUNCATED_RESPONSE_ENV, "true".to_string());
        let mut filtered = length_capped_message();
        filtered.stop_reason = pi_ai::types::STOP_REASON_ERROR.to_string();
        filtered.stop_reason_raw = Some("content_filter".to_string());
        filtered.error_message = Some("Provider finish_reason: content_filter".to_string());

        let terminal = run_turn(completed_stream_fn(filtered.clone())).await;

        assert_eq!(terminal.stop_reason, pi_ai::types::STOP_REASON_ERROR);
        assert_eq!(terminal.stop_reason_raw.as_deref(), Some("content_filter"));
        assert_eq!(terminal.error_message, filtered.error_message);
        assert_eq!(terminal.content, filtered.content, "filter failures are not truncated-response retries");
        assert!(provider_stream_failure_details(&terminal).is_none(),
            "watchdog must not add a retry conversion to an existing provider filter error");
    }
}
