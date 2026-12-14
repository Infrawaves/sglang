// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

mod forward;
mod openai;
mod preparation;
mod reorg;

pub(super) use preparation::enforce_minimax_m31_thinking;

use crate::buckets_reorg::BucketResolver;
use crate::config::{SessionAffinityMode, DEFAULT_MIN_LOAD_CHOICES};
use crate::discovery::{ModelId, WorkerId, WorkerMode};
use crate::policies::registry::{PdPoolResolver, PdResolveError};
use crate::policies::selection::{
    select_decode_peer, select_prefill_worker, DecodeSelectionInputs, PrefillSelectionInputs,
};
use crate::policies::{Policy, PrefixLookupResult};
use crate::policies_reorg::admission::{Decision, EngineMetrics, RequestAdmissionContext};
use crate::proxy::grpc::{EngineRpc, GrpcResponse, TypedRpc};
use crate::server::app_context::{AppContext, ChatRouting};
use crate::server::error::ApiError;
use crate::server::metrics::{PolicySelectionFailureReason, RequestLogContext};
use crate::state::load_monitor::engine_reported_load::EngineReportedLoadSnapshot;
use crate::workers::{HeavyGateRejection, Worker};
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, Response};
use bytes::Bytes;
use forward::{forward_request, forward_request_grpc, RequestDurationGuard, SelectedWorkers};
use preparation::{
    forwarded_prompt_ids, parse_embedding_request, parse_request_fields, PreparedRequest,
    CHAT_PATH, CLASSIFY_PATH, COMPLETIONS_PATH, EMBEDDINGS_PATH, GENERATE_PATH, RERANK_PATH,
    RESPONSES_PATH,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use std::time::Instant;

const X_SGL_TTFT_SLO_MS: HeaderName = HeaderName::from_static("x-sgl-ttft-slo-ms");
const X_SGL_TPS_SLO: HeaderName = HeaderName::from_static("x-sgl-tps-slo");

/// Maximum buffered request body, including base64 multimodal inputs.
/// Enforced by the `DefaultBodyLimit` layers in app.rs, which return 413; chat
/// and Responses use `--max-chat-body-bytes`, whose default this is.
pub const MAX_CHAT_BODY_BYTES: usize = crate::config::default_max_chat_body_bytes();

/// An inference route. HTTP and gRPC calls prepare and select for it alike.
#[derive(Clone, Copy)]
pub enum Endpoint {
    Chat,
    Completions,
    /// OpenAI Responses; HTTP only, forwarded as sent.
    Responses,
    Generate,
    Embeddings,
    Classify,
    Rerank,
}

/// Validate, select workers, and forward a chat-completions request.
pub async fn chat_completions(
    State(ctx): State<Arc<AppContext>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response<Body>, ApiError> {
    serve_http(ctx, Endpoint::Chat, headers, body).await
}

/// OpenAI `/v1/completions`, forwarded to the engine's with the same request and response.
pub async fn completions(
    State(ctx): State<Arc<AppContext>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response<Body>, ApiError> {
    serve_http(ctx, Endpoint::Completions, headers, body).await
}

/// OpenAI Responses, forwarded to the engine's `/v1/responses` as sent.
///
/// The chat encoder cannot render Responses input, so these route on load and
/// the body-size token estimate instead of tokenized prompts.
pub async fn responses(
    State(ctx): State<Arc<AppContext>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response<Body>, ApiError> {
    serve_http(ctx, Endpoint::Responses, headers, body).await
}

/// SGLang's native `/generate`: same request and response schema as the engine.
/// The body names no model, so it goes to the one this router serves.
pub async fn generate(
    State(ctx): State<Arc<AppContext>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response<Body>, ApiError> {
    serve_http(ctx, Endpoint::Generate, headers, body).await
}

/// OpenAI `/v1/embeddings`, forwarded to the engine's with the same request and response.
pub async fn embeddings(
    State(ctx): State<Arc<AppContext>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response<Body>, ApiError> {
    serve_http(ctx, Endpoint::Embeddings, headers, body).await
}

/// SGLang's `/v1/classify`, which takes the same `input` as embeddings.
pub async fn classify(
    State(ctx): State<Arc<AppContext>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response<Body>, ApiError> {
    serve_http(ctx, Endpoint::Classify, headers, body).await
}

/// SGLang's `/v1/rerank`, forwarded as sent to the model this router serves.
pub async fn rerank(
    State(ctx): State<Arc<AppContext>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response<Body>, ApiError> {
    serve_http(ctx, Endpoint::Rerank, headers, body).await
}

async fn serve_http(
    ctx: Arc<AppContext>,
    endpoint: Endpoint,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response<Body>, ApiError> {
    let start = Instant::now();
    let (request, routing) = prepare(&ctx, endpoint, &headers, body, false).await?;
    routing.dispatch(&ctx, request, headers, start).await
}

/// A gRPC call whose request is `endpoint`'s HTTP body, sent to the engine as `rpc`.
/// The log context is `None` when the call failed before dispatch.
pub async fn route_grpc<R: EngineRpc>(
    ctx: &AppContext,
    endpoint: Endpoint,
    rpc: R,
    headers: HeaderMap,
    body: Bytes,
) -> (
    Result<GrpcResponse<R::Reply>, ApiError>,
    Option<RequestLogContext>,
) {
    let start = Instant::now();
    match prepare(ctx, endpoint, &headers, body, true).await {
        Ok((mut request, routing)) => {
            forward_request_grpc(rpc, ctx, &mut request, &routing, headers, start).await
        }
        Err(error) => (Err(error), None),
    }
}

/// [`route_grpc`] for a typed request, prepared from its fields as `endpoint` prepares a body.
pub async fn route_typed<R: TypedRpc>(
    ctx: &AppContext,
    endpoint: Endpoint,
    request: R,
    headers: HeaderMap,
) -> (
    Result<GrpcResponse<R::Reply>, ApiError>,
    Option<RequestLogContext>,
) {
    let start = Instant::now();
    let prepared = async {
        let model = ModelId(ctx.config.model.id.clone());
        let routing = ModelRouting::lookup(ctx, &model)?;
        let path = endpoint.path();
        if path != GENERATE_PATH {
            require_plain_workers(ctx, &model, path)?;
        }
        let prepared = PreparedRequest::typed(ctx, path, model, &request.view())?;
        Ok::<_, ApiError>((prepared, routing))
    };
    match prepared.await {
        Ok((mut prepared, routing)) => {
            forward_request_grpc(request, ctx, &mut prepared, &routing, headers, start).await
        }
        Err(error) => (Err(error), None),
    }
}

/// `text` as the ids `endpoint` would forward in its place over HTTP; `None`
/// when it keeps the text, as under `--disable-input-ids-forwarding`.
pub fn prompt_ids(ctx: &AppContext, endpoint: Endpoint, text: &str) -> Option<Vec<i32>> {
    let model = ModelId(ctx.config.model.id.clone());
    let ids = forwarded_prompt_ids(ctx, &model, endpoint.path(), text)?;
    ids.into_iter().map(|id| i32::try_from(id).ok()).collect()
}

impl Endpoint {
    fn path(self) -> &'static str {
        match self {
            Endpoint::Chat => CHAT_PATH,
            Endpoint::Completions => COMPLETIONS_PATH,
            Endpoint::Responses => RESPONSES_PATH,
            Endpoint::Generate => GENERATE_PATH,
            Endpoint::Embeddings => EMBEDDINGS_PATH,
            Endpoint::Classify => CLASSIFY_PATH,
            Endpoint::Rerank => RERANK_PATH,
        }
    }
}

/// Validate the body and resolve its routing policy, as `endpoint` does over HTTP.
async fn prepare<'a>(
    ctx: &'a AppContext,
    endpoint: Endpoint,
    headers: &HeaderMap,
    body: Bytes,
    grpc: bool,
) -> Result<(PreparedRequest, ModelRouting<'a>), ApiError> {
    let served_model = || ModelId(ctx.config.model.id.clone());
    let (routing, request) = match endpoint {
        Endpoint::Chat | Endpoint::Completions | Endpoint::Responses => {
            let path = endpoint.path();
            let mut fields = parse_request_fields(&body, path)?;
            let model = match fields.model.take() {
                Some(model) => ModelId(model),
                // `model` is optional in the Responses API; use the served model.
                None if matches!(endpoint, Endpoint::Responses) => served_model(),
                None => return Err(ApiError::BadRequest("missing `model` field".into())),
            };
            let (model, body) = canonicalize_model_alias(ctx, model, body)?;
            let (model, routing) = ModelRouting::lookup_openai(ctx, model)?;
            let needs_tokens = routing.needs_request_tokens(ctx);
            let needs_token_count = routing.needs_token_count(ctx);
            let request = if grpc && matches!(endpoint, Endpoint::Completions) {
                PreparedRequest::completion(ctx, model, fields, body, needs_tokens)?
            } else if grpc {
                PreparedRequest::openai_grpc(ctx, path, model, fields, headers, body, needs_tokens)?
            } else {
                PreparedRequest::openai(
                    ctx,
                    path,
                    model,
                    fields,
                    headers,
                    body,
                    needs_tokens,
                    needs_token_count,
                )?
            };
            (routing, request)
        }
        Endpoint::Generate => {
            let model = served_model();
            let routing = ModelRouting::lookup(ctx, &model)?;
            (routing, PreparedRequest::generate(ctx, model, body)?)
        }
        Endpoint::Embeddings | Endpoint::Classify => {
            let path = endpoint.path();
            let (model, mut value) = parse_embedding_request(&body)?;
            let (model, body) = canonicalize_model_alias(ctx, model, body)?;
            value["model"] = model.0.clone().into();
            let (model, routing) = ModelRouting::lookup_openai(ctx, model)?;
            require_plain_workers(ctx, &model, path)?;
            let request = PreparedRequest::embeddings(ctx, path, model, body, value)?;
            (routing, request)
        }
        Endpoint::Rerank => {
            let model = served_model();
            let routing = ModelRouting::lookup(ctx, &model)?;
            require_plain_workers(ctx, &model, RERANK_PATH)?;
            (routing, PreparedRequest::rerank(model, body)?)
        }
    };
    Ok((request, routing))
}

/// Resolve aliases before either lowering or forwarding. The engine only knows
/// its served name, so an unchanged URI alias would be parsed as a LoRA request.
fn canonicalize_model_alias(
    ctx: &AppContext,
    model: ModelId,
    body: Bytes,
) -> Result<(ModelId, Bytes), ApiError> {
    let Some(canonical) = ctx.config.model.canonical_alias(&model.0) else {
        return Ok((model, body));
    };
    // Keep every other JSON value verbatim, including numbers outside f64's
    // range, for the engine to validate rather than rounding or rejecting them.
    let mut fields: BTreeMap<String, &serde_json::value::RawValue> = serde_json::from_slice(&body)
        .map_err(|_| ApiError::BadRequest("invalid request: body must be a JSON object".into()))?;
    let encoded = serde_json::value::to_raw_value(&canonical)
        .map_err(|error| ApiError::Internal(error.into()))?;
    fields.insert("model".into(), &encoded);
    let body = serde_json::to_vec(&fields)
        .map_err(|error| ApiError::Internal(error.into()))?
        .into();
    Ok((ModelId(canonical), body))
}

/// Prefill and decode engines serve generation only.
fn require_plain_workers(ctx: &AppContext, model: &ModelId, path: &str) -> Result<(), ApiError> {
    let registered = ctx.registry.workers_for(model);
    if registered.iter().any(|w| w.mode() != WorkerMode::Plain) {
        return Err(ApiError::BadRequest(format!(
            "{path} is not served by prefill-decode workers"
        )));
    }
    Ok(())
}

/// A model's routing state, resolved before the request is prepared.
enum ModelRouting<'a> {
    Legacy(Arc<dyn Policy>),
    Reorg(&'a BucketResolver),
}

impl<'a> ModelRouting<'a> {
    fn lookup(ctx: &'a AppContext, model: &ModelId) -> Result<Self, ApiError> {
        let routing = match &ctx.chat_routing {
            ChatRouting::Legacy => ctx.policies.get(model).map(Self::Legacy),
            ChatRouting::Reorg(resolvers) => resolvers.get(model).map(Self::Reorg),
        };
        routing.ok_or_else(|| ApiError::ModelNotFound(model.0.clone()))
    }

    /// Like `lookup`, but `base:adapter` (SGLang's LoRA syntax) resolves to
    /// `base`; the body still names the adapter for the engine. Aliases have
    /// already been canonicalized in both the routing model and the body.
    fn lookup_openai(ctx: &'a AppContext, model: ModelId) -> Result<(ModelId, Self), ApiError> {
        let split = model
            .0
            .strip_prefix(&ctx.config.model.id)
            .and_then(|suffix| suffix.strip_prefix(':'))
            .map(|adapter| (ctx.config.model.id.as_str(), adapter))
            .or_else(|| model.0.split_once(':'));
        match (Self::lookup(ctx, &model), split) {
            (Err(error), Some((base, _))) => {
                let base = ModelId(base.trim().to_owned());
                let routing = Self::lookup(ctx, &base).map_err(|_| error)?;
                Ok((base, routing))
            }
            (routing, _) => Ok((model, routing?)),
        }
    }

    fn needs_request_tokens(&self, ctx: &AppContext) -> bool {
        match self {
            Self::Legacy(policy) => policy.needs_request_tokens() || ctx.config.model.dp_aware,
            // The same predicate gates `--no-tokenizer` at startup,
            // so a load-only bucket skips the body parse.
            Self::Reorg(resolver) => resolver.needs_request_tokens(),
        }
    }

    /// Whether routing weighs requests by a prompt-length estimate or multimodal part count.
    fn needs_token_count(&self, ctx: &AppContext) -> bool {
        let limits = &ctx.config.model.reorg_admission;
        if limits.has_heavy_gate() || limits.has_prefill_queue_admission() {
            return true;
        }
        match self {
            Self::Legacy(policy) => policy.needs_token_count(),
            Self::Reorg(_) => false,
        }
    }

    /// Select workers for `request` and forward it to them. An attempt that
    /// fails before any response reaches the client is retried, after a
    /// backoff, on workers it has not tried, up to `--retry-max-attempts`.
    async fn dispatch(
        &self,
        ctx: &AppContext,
        mut request: PreparedRequest,
        headers: HeaderMap,
        start: Instant,
    ) -> Result<Response<Body>, ApiError> {
        let mut excluded = Vec::new();
        let mut failed = None;
        let mut duration = None;
        for attempt in 0..ctx.config.proxy.max_attempts.get() {
            if attempt > 0 {
                // A retry never starts past the request's stale deadline, so the
                // backoff is capped by what remains of it. Backing off before
                // selecting lets the pick see fresh breaker and load state.
                let deadline = ctx.router_inflight_load.stale_request_timeout();
                let Some(remaining) = deadline.checked_sub(start.elapsed()) else {
                    break;
                };
                tokio::time::sleep(ctx.config.proxy.backoff(attempt).min(remaining)).await;
                if start.elapsed() >= deadline {
                    break;
                }
            }
            let workers = match self
                .select_workers(ctx, &request, &headers, &excluded)
                .await
            {
                Ok(workers) => workers,
                // Every eligible worker already failed this request: report the last failure.
                Err(error) => return failed.ok_or(error),
            };
            if failed.is_some() {
                ctx.metrics.record_retry(&request.model.0);
            }
            let duration = duration
                .get_or_insert_with(|| RequestDurationGuard::new(ctx, &request.model, start));
            let attempt =
                forward_request(ctx, &mut request, workers, headers.clone(), start, duration)
                    .await?;
            if attempt.retry_excluding.is_empty() {
                return Ok(attempt.response);
            }
            excluded.extend(attempt.retry_excluding);
            failed = Some(attempt.response);
        }
        Ok(failed.expect("at least one attempt"))
    }

    /// Pick a plain worker, or a prefill worker followed by a decode peer in PD mode,
    /// never one in `excluded`.
    async fn select_workers(
        &self,
        ctx: &AppContext,
        request: &PreparedRequest,
        headers: &HeaderMap,
        excluded: &[WorkerId],
    ) -> Result<SelectedWorkers, ApiError> {
        match self {
            Self::Legacy(policy) => {
                // Find healthy workers: the prefill pool in PD mode, otherwise the plain pool.
                let resolver = PdPoolResolver::new(Arc::clone(&ctx.registry)).excluding(excluded);
                let candidates = resolver
                    .prefill_candidates(&request.model)
                    .map_err(|error| pool_error(error, &request.model))?;
                select_workers(
                    ctx,
                    request,
                    headers,
                    policy.as_ref(),
                    &candidates,
                    &resolver,
                )
                .await
            }
            Self::Reorg(resolver) => {
                reorg::select_workers(ctx, resolver, request, headers, excluded).await
            }
        }
    }
}

fn pool_error(error: PdResolveError, model: &ModelId) -> ApiError {
    let model = model.0.clone();
    match error {
        PdResolveError::NoHealthyWorkers => ApiError::NoHealthyWorkers { model },
        PdResolveError::NoPrefillWorkersAvailable => ApiError::NoPrefillWorkersAvailable { model },
        PdResolveError::NoDecodeWorkersAvailable => ApiError::NoDecodeWorkersAvailable { model },
    }
}

async fn select_workers(
    ctx: &AppContext,
    request: &PreparedRequest,
    headers: &HeaderMap,
    policy: &dyn Policy,
    candidates: &[Arc<Worker>],
    resolver: &PdPoolResolver,
) -> Result<SelectedWorkers, ApiError> {
    // Find cached prompt prefixes and capture engine load info.
    let routing_context = RoutingContext {
        prefix_matches: lookup_prefix_matches(ctx, request).await?,
        load_snapshot: capture_load_snapshot(ctx, policy, candidates),
        ..RoutingContext::from_headers(ctx, headers)?
    };

    let limits = &ctx.config.model.reorg_admission;
    let mut candidates = prefills_with_decode(ctx, request, candidates, resolver, &routing_context);
    let prefix_stats = prefix_match_stats(ctx, routing_context.prefix_matches.as_ref());
    let mut heavy_active_by_id: HashMap<WorkerId, bool> = HashMap::with_capacity(candidates.len());

    if limits.has_prefill_queue_admission() || limits.has_heavy_gate() {
        let mut admitted = Vec::with_capacity(candidates.len());
        let mut reasons = BTreeSet::new();
        for worker in candidates {
            let stats = prefix_stats
                .get(worker.url.as_str())
                .copied()
                .unwrap_or_default();
            let is_heavy = request.is_heavy_with_cached_tokens(
                limits,
                stats.cached_tokens,
                stats.strong_cache_hit,
            );
            let metrics = routing_context
                .load_snapshot
                .as_ref()
                .map(|snapshot| EngineMetrics::observe(&worker, snapshot));
            let heavy_active = is_heavy
                && metrics.as_ref().map_or(
                    limits.heavy_req_min_queue_ms.is_none(),
                    |m| limits.heavy_gate_active_on(m),
                );
            if heavy_active && ctx.heavy_gate.pool_saturated() {
                reasons.insert("heavy_req_pool_limit".to_owned());
                continue;
            }
            if let Some(metrics) = metrics.as_ref() {
                let req_ctx = RequestAdmissionContext {
                    is_warm_cache_hit: stats.is_warm,
                    is_heavy,
                };
                match limits.check_overload(metrics, req_ctx) {
                    Decision::Allow => {
                        heavy_active_by_id.insert(worker.id.clone(), heavy_active);
                        admitted.push(worker);
                    }
                    Decision::Reject(reason) => {
                        reasons.insert(reason);
                    }
                }
            } else if heavy_active && ctx.heavy_gate.worker_saturated(&worker) {
                reasons.insert("heavy_req_worker_limit".to_owned());
            } else {
                heavy_active_by_id.insert(worker.id.clone(), heavy_active);
                admitted.push(worker);
            }
        }
        if admitted.is_empty() {
            let reason = if reasons.is_empty() {
                "pool_overloaded".to_owned()
            } else {
                reasons.into_iter().collect::<Vec<_>>().join(",")
            };
            tracing::debug!(
                model = %request.model,
                %reason,
                "legacy selection rejected by prefill overload admission",
            );
            return Err(ApiError::PoolOverloaded {
                model: request.model.0.clone(),
                reason,
                retry_after_secs: Some(limits.effective_overload_retry_after_secs()),
                upstream_status: None,
            });
        }
        candidates = admitted;
    }

    // Atomically acquire the variance-wall heavy slot BEFORE recording the prefix
    // route or returning to dispatch. If a concurrent request fills the chosen
    // worker's per-worker slot in the CAS race, exclude that worker and fall back
    // to another admissible prefill candidate instead of returning 429 immediately.
    let (prefill, heavy_guard) = loop {
        let prefill = pick_prefill_worker(ctx, request, policy, &candidates, &routing_context)?;
        if heavy_active_by_id.get(&prefill.id).copied().unwrap_or(false) {
            match ctx.heavy_gate.try_acquire(&prefill) {
                Ok(guard) => break (prefill, guard),
                Err(HeavyGateRejection::WorkerLimit) => {
                    candidates.retain(|w| w.id != prefill.id);
                    if candidates.is_empty() {
                        return Err(ApiError::PoolOverloaded {
                            model: request.model.0.clone(),
                            reason: HeavyGateRejection::WorkerLimit.as_str().into(),
                            retry_after_secs: Some(limits.effective_overload_retry_after_secs()),
                            upstream_status: None,
                        });
                    }
                    continue;
                }
                Err(HeavyGateRejection::PoolLimit) => {
                    return Err(ApiError::PoolOverloaded {
                        model: request.model.0.clone(),
                        reason: HeavyGateRejection::PoolLimit.as_str().into(),
                        retry_after_secs: Some(limits.effective_overload_retry_after_secs()),
                        upstream_status: None,
                    });
                }
            }
        }
        break (prefill, None);
    };

    let decode = pick_decode_worker(ctx, request, &prefill, resolver, &routing_context, true)?;
    record_prefill_route(ctx, routing_context.prefix_matches.as_ref(), &prefill.url);
    Ok(SelectedWorkers {
        prefill,
        decode,
        track_dispatch_timestamps: policy.needs_dispatch_timestamps()
            || limits.has_prefill_queue_admission(),
        heavy_guard,
    })
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct PrefixMatchStats {
    pub(super) is_warm: bool,
    pub(super) strong_cache_hit: bool,
    pub(super) cached_tokens: u64,
}

/// Minimum prefix overlap to treat a request as a warm cache hit for spillover
/// bypass: avoids letting a 1-block shared system prompt bypass spillover on a
/// long cold request.
pub(super) fn is_warm_prefix_match(matched_blocks: usize, query_blocks: usize) -> bool {
    if query_blocks == 0 || matched_blocks == 0 {
        return false;
    }
    if query_blocks < 4 {
        matched_blocks >= query_blocks
    } else {
        matched_blocks >= 4 && matched_blocks.saturating_mul(4) >= query_blocks
    }
}

pub(super) fn prefix_match_stats<'a>(
    ctx: &AppContext,
    signal: Option<&'a PrefixLookupResult>,
) -> HashMap<&'a str, PrefixMatchStats> {
    let Some(PrefixLookupResult {
        outcome: sgl_kv_indexer::PrefixOutcome::Matched { matches, .. },
        query_blocks,
        ..
    }) = signal.filter(|signal| signal.query_blocks > 0)
    else {
        return HashMap::new();
    };
    let block_size = ctx.block_size_oracle.get().unwrap_or(0) as u64;
    matches
        .iter()
        .map(|entry| {
            let matched = entry.matched_prefix_blocks as usize;
            (
                entry.address.as_str(),
                PrefixMatchStats {
                    is_warm: is_warm_prefix_match(matched, *query_blocks),
                    strong_cache_hit: matched.saturating_mul(2) >= *query_blocks,
                    cached_tokens: (matched as u64).saturating_mul(block_size),
                },
            )
        })
        .collect()
}

/// Credit the chosen prefill with the prompt's prefix until KV events confirm
/// it. Called only once the whole selection succeeded, so a request that is
/// never dispatched credits nobody.
fn record_prefill_route(ctx: &AppContext, signal: Option<&PrefixLookupResult>, prefill_url: &str) {
    if let (Some(provider), Some(signal)) = (&ctx.radix_tree_prefix_provider, signal) {
        provider.record_route(signal, prefill_url);
    }
}

/// Keep prefills whose version group has a decode that fits this request, so a
/// full group falls back to another. Decode selection has no side effects, while
/// a discarded prefill pick would already have bound affinity.
fn prefills_with_decode(
    ctx: &AppContext,
    request: &PreparedRequest,
    candidates: &[Arc<Worker>],
    resolver: &PdPoolResolver,
    routing: &RoutingContext<'_>,
) -> Vec<Arc<Worker>> {
    let first = candidates.first().map(|p| p.version_group());
    if candidates.iter().all(|p| Some(p.version_group()) == first) {
        return candidates.to_vec();
    }
    // Try strict admission across groups before relaxing capacity in any group.
    for allow_capacity_fallback in [false, true] {
        let mut fits = HashMap::new();
        let kept: Vec<_> = candidates
            .iter()
            .filter(|p| {
                *fits.entry(p.version_group()).or_insert_with(|| {
                    pick_decode_worker(ctx, request, p, resolver, routing, allow_capacity_fallback)
                        .is_ok()
                })
            })
            .cloned()
            .collect();
        if !kept.is_empty() {
            return kept;
        }
    }
    // With no group fitting, keep them all so the pick reports the real error.
    candidates.to_vec()
}

fn capture_load_snapshot(
    ctx: &AppContext,
    policy: &dyn Policy,
    candidates: &[Arc<Worker>],
) -> Option<EngineReportedLoadSnapshot> {
    let needed = policy.needs_load_snapshot()
        || ctx.config.model.reorg_admission.has_overload_admission()
        || candidates
            .iter()
            .any(|worker| worker.mode() == WorkerMode::Prefill);
    needed.then(|| ctx.engine_reported_load.capture_snapshot(Instant::now()))
}

struct RoutingContext<'a> {
    prefix_matches: Option<PrefixLookupResult>,
    load_snapshot: Option<EngineReportedLoadSnapshot>,
    ttft_slo_ms: Option<u64>,
    tps_slo: Option<f64>,
    routing_key: Option<&'a str>,
    session_id: Option<&'a str>,
}

impl<'a> RoutingContext<'a> {
    /// Header-derived selection inputs; prefix and load fields start empty.
    fn from_headers(ctx: &AppContext, headers: &'a HeaderMap) -> Result<Self, ApiError> {
        // Buckets group workers by token limits and service targets; disabled means one pool per role.
        let (ttft_slo_ms, tps_slo) = if ctx.bucket_selector.is_enabled() {
            (
                parse_optional_positive_u64_header(headers, &X_SGL_TTFT_SLO_MS, "TTFT SLO")?,
                parse_optional_positive_f64_header(headers, &X_SGL_TPS_SLO, "TPS SLO")?,
            )
        } else {
            (None, None)
        };
        let routing_key = ctx
            .config
            .model
            .sticky
            .as_ref()
            .and_then(|config| nonempty_header(headers, &config.header_name));
        let session_id = ctx
            .config
            .model
            .affinity
            .as_ref()
            .and_then(|config| nonempty_header(headers, &config.session_id_header));
        Ok(Self {
            prefix_matches: None,
            load_snapshot: None,
            ttft_slo_ms,
            tps_slo,
            routing_key,
            session_id,
        })
    }
}

fn nonempty_header<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .filter(|value| !value.is_empty())
}

fn pick_prefill_worker(
    ctx: &AppContext,
    request: &PreparedRequest,
    policy: &dyn Policy,
    candidates: &[Arc<Worker>],
    routing: &RoutingContext<'_>,
) -> Result<Arc<Worker>, ApiError> {
    let affinity = ctx.config.model.affinity.as_ref();
    select_prefill_worker(&PrefillSelectionInputs {
        policy,
        policy_kind: ctx.config.model.policy,
        bucket_selector: ctx.bucket_selector.as_ref(),
        metrics: ctx.metrics.as_ref(),
        model_id: &request.model,
        body: Some(&request.body),
        routing_key: routing.routing_key,
        session_id: routing.session_id,
        request_input_tokens: request.input_token_count as u64,
        request_sequence_tokens: request.sequence_token_count as u64,
        request_tokens: request.tokens.as_ref().map(|tokens| tokens.ids.as_slice()),
        cache_namespace: &request.cache_namespace,
        external_prefix: routing.prefix_matches.as_ref(),
        load_snapshot: routing.load_snapshot.as_ref(),
        workers: candidates,
        ttft_slo_ms: routing.ttft_slo_ms,
        tps_slo: routing.tps_slo,
        session_affinity_mode: affinity
            .map(|config| config.session_affinity_mode)
            .unwrap_or(SessionAffinityMode::Bucket),
        worker_queue_limit: affinity.and_then(|config| config.worker_queue_limit),
        saturation_queue_floor: affinity.and_then(|config| config.saturation_queue_floor),
        min_load_choices: affinity
            .map(|config| config.min_load_choices)
            .unwrap_or(DEFAULT_MIN_LOAD_CHOICES),
        route_by_uncached_tokens: affinity.is_some_and(|config| config.route_by_uncached_tokens),
    })
    .map_err(|reason| policy_selection_failed(ctx, &request.model.0, reason))
}

fn pick_decode_worker(
    ctx: &AppContext,
    request: &PreparedRequest,
    prefill: &Worker,
    resolver: &PdPoolResolver,
    routing: &RoutingContext<'_>,
    allow_capacity_fallback: bool,
) -> Result<Option<Arc<Worker>>, ApiError> {
    if prefill.mode() != WorkerMode::Prefill {
        return Ok(None);
    }
    // Only a decode worker in the prefill's version group can receive its KV.
    let mut candidates = resolver
        .decode_peers(&request.model, prefill)
        .map_err(|error| pool_error(error, &request.model))?;
    let limits = &ctx.config.model.reorg_admission;
    if limits.max_decode_kv_usage.is_some() {
        if let Some(snapshot) = routing.load_snapshot.as_ref() {
            let mut reasons = BTreeSet::new();
            candidates.retain(|worker| {
                match limits.check_overload(
                    &EngineMetrics::observe(worker, snapshot),
                    RequestAdmissionContext::default(),
                ) {
                    Decision::Allow => true,
                    Decision::Reject(reason) => {
                        reasons.insert(reason);
                        false
                    }
                }
            });
            if candidates.is_empty() {
                let reason = if reasons.is_empty() {
                    "decode_kv_usage".to_owned()
                } else {
                    reasons.into_iter().collect::<Vec<_>>().join(",")
                };
                tracing::debug!(
                    model = %request.model,
                    %reason,
                    "legacy selection rejected by decode KV overload interlock",
                );
                return Err(ApiError::PoolOverloaded {
                    model: request.model.0.clone(),
                    reason,
                    retry_after_secs: Some(limits.effective_overload_retry_after_secs()),
                    upstream_status: None,
                });
            }
        }
    }
    let decode = select_decode_peer(&DecodeSelectionInputs {
        decode_policy_kind: ctx.config.model.decode_policy,
        allow_capacity_fallback,
        bucket_selector: ctx.bucket_selector.as_ref(),
        model_id: &request.model,
        prefill_url: &prefill.url,
        decode_workers: &candidates,
        request_input_tokens: request.input_token_count as u64,
        request_sequence_tokens: request.sequence_token_count as u64,
        requested_max_output_tokens: request.output_tokens,
        expected_peak_sequence_tokens: request.expected_peak_sequence_tokens,
        ttft_slo_ms: routing.ttft_slo_ms,
        tps_slo: routing.tps_slo,
        load_snapshot: routing.load_snapshot.as_ref(),
    })
    .ok_or_else(|| ApiError::NoDecodeWorkersAvailable {
        model: request.model.0.clone(),
    })?;
    Ok(Some(decode))
}

/// Ask which workers already hold a KV prefix for this prompt; not a worker pick.
async fn lookup_prefix_matches(
    ctx: &AppContext,
    request: &PreparedRequest,
) -> Result<Option<PrefixLookupResult>, ApiError> {
    let namespace = &request.cache_namespace;
    let tokens = request.tokens.as_ref();
    let remote = ctx
        .prefix_index
        .as_ref()
        .zip(tokens)
        .and_then(|(index, tokens)| {
            let hashes = ctx.block_size_oracle.block_hashes(&tokens.ids, namespace)?;
            Some((index, hashes))
        });
    let signal = match remote {
        // Remote indexer: match the prompt's block hashes against the KV index.
        Some((index, hashes)) => {
            let query_blocks = hashes.len();
            let outcome = if hashes.is_empty() {
                sgl_kv_indexer::PrefixOutcome::Empty
            } else {
                resolve_prefix_query(index.match_prefix(hashes).await, &request.model.0)?
            };
            Some(PrefixLookupResult {
                outcome,
                query_blocks,
                pending_winners: Vec::new(),
                block_hashes: None,
            })
        }
        // Without usable indexer inputs, try the in-process radix tree.
        None => ctx
            .radix_tree_prefix_provider
            .as_ref()
            .zip(tokens)
            .and_then(|(provider, tokens)| provider.match_request_tokens(&tokens.ids, namespace)),
    };
    Ok(signal)
}

fn policy_selection_failed(
    ctx: &AppContext,
    model: &str,
    reason: PolicySelectionFailureReason,
) -> ApiError {
    ctx.metrics
        .record_policy_selection_failure(ctx.config.model.policy, reason);
    tracing::warn!(
        policy = %ctx.config.model.policy,
        reason = reason.as_str(),
        model,
        "prefill policy selection failed"
    );
    ApiError::PolicySelectionFailed {
        model: model.to_owned(),
    }
}

fn resolve_prefix_query(
    result: Result<sgl_kv_indexer::PrefixOutcome, sgl_kv_indexer::PrefixIndexError>,
    model: &str,
) -> Result<sgl_kv_indexer::PrefixOutcome, ApiError> {
    use sgl_kv_indexer::PrefixIndexError;
    match result {
        Ok(outcome) => Ok(outcome),
        Err(
            error @ (PrefixIndexError::Overloaded
            | PrefixIndexError::Timeout
            | PrefixIndexError::Unreachable),
        ) => {
            tracing::warn!(%model, error = %error, "KV Indexer unavailable; falling back to min-load routing");
            Ok(sgl_kv_indexer::PrefixOutcome::Empty)
        }
        Err(error @ PrefixIndexError::QueryTooLarge) => {
            tracing::warn!(%model, error = %error, "prompt exceeds the KV Indexer query size limit; falling back to min-load routing");
            Ok(sgl_kv_indexer::PrefixOutcome::Empty)
        }
        Err(error) => {
            tracing::warn!(%model, error = %error, "KV Indexer rejected the query");
            Err(ApiError::PolicySelectionFailed {
                model: model.to_string(),
            })
        }
    }
}

fn parse_optional_positive_u64_header(
    headers: &HeaderMap,
    name: &HeaderName,
    label: &str,
) -> Result<Option<u64>, ApiError> {
    let Some(value) = headers.get(name) else {
        return Ok(None);
    };
    let raw = value
        .to_str()
        .map_err(|_| ApiError::BadRequest(format!("{label} header must be ASCII")))?;
    let parsed = raw
        .parse::<u64>()
        .map_err(|_| ApiError::BadRequest(format!("{label} header must be a positive integer")))?;
    if parsed == 0 {
        return Err(ApiError::BadRequest(format!(
            "{label} header must be a positive integer"
        )));
    }
    Ok(Some(parsed))
}

fn parse_optional_positive_f64_header(
    headers: &HeaderMap,
    name: &HeaderName,
    label: &str,
) -> Result<Option<f64>, ApiError> {
    let Some(value) = headers.get(name) else {
        return Ok(None);
    };
    let raw = value
        .to_str()
        .map_err(|_| ApiError::BadRequest(format!("{label} header must be ASCII")))?;
    let parsed = raw
        .parse::<f64>()
        .map_err(|_| ApiError::BadRequest(format!("{label} header must be a positive number")))?;
    if !parsed.is_finite() || parsed <= 0.0 {
        return Err(ApiError::BadRequest(format!(
            "{label} header must be a finite positive number"
        )));
    }
    Ok(Some(parsed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aliases_match_whole_names_and_the_longest_lora_prefix() {
        let mut ctx = AppContext::stub();
        ctx.config.model.id = "s3://bucket/served".into();
        ctx.config.model.aliases = vec![
            "s3".into(),
            "short".into(),
            "s3://bucket/model".into(),
            "s3://bucket/model:version".into(),
        ];
        for (input, expected) in [
            ("s3://bucket/served", None),
            ("s3://bucket/served:adapter", None),
            ("short", Some("s3://bucket/served")),
            ("short:adapter", Some("s3://bucket/served:adapter")),
            ("s3://bucket/model", Some("s3://bucket/served")),
            ("s3://bucket/model:version", Some("s3://bucket/served")),
            (
                "s3://bucket/model:version:adapter",
                Some("s3://bucket/served:adapter"),
            ),
            ("unknown:adapter", None),
        ] {
            assert_eq!(
                ctx.config.model.canonical_alias(input).as_deref(),
                expected,
                "{input}"
            );
        }
        ctx.policies =
            Arc::new(crate::policies::factory::build_registry_with_defaults(&ctx.config).unwrap());
        let (base, _) =
            ModelRouting::lookup_openai(&ctx, ModelId("s3://bucket/served:adapter".into()))
                .unwrap_or_else(|_| panic!("the full served URI must resolve before its adapter"));
        assert_eq!(base.0, ctx.config.model.id);
    }

    #[test]
    fn alias_rewrite_preserves_other_json_values() {
        let mut ctx = AppContext::stub();
        ctx.config.model.aliases = vec!["s3://bucket/model".into()];
        let body = Bytes::from_static(
            br#"{"model":"s3://bucket/model","temperature":1e400,"extra":{"n":18446744073709551617,"text":"s3://bucket/model"}}"#,
        );
        let (model, body) =
            canonicalize_model_alias(&ctx, ModelId("s3://bucket/model".into()), body).unwrap();
        assert_eq!(model.0, "stub-model");
        let fields: BTreeMap<String, &serde_json::value::RawValue> =
            serde_json::from_slice(&body).unwrap();
        assert_eq!(fields["model"].get(), r#""stub-model""#);
        assert_eq!(fields["temperature"].get(), "1e400");
        assert_eq!(
            fields["extra"].get(),
            r#"{"n":18446744073709551617,"text":"s3://bucket/model"}"#
        );
        let original = Bytes::from_static(br#"{ "model": "stub-model", "temperature": 1e400 }"#);
        let (_, unchanged) =
            canonicalize_model_alias(&ctx, ModelId("stub-model".into()), original.clone()).unwrap();
        assert_eq!(unchanged, original);
    }

    #[test]
    fn unavailable_indexer_degrades_to_empty_prefix_signal() {
        for error in [
            sgl_kv_indexer::PrefixIndexError::Overloaded,
            sgl_kv_indexer::PrefixIndexError::Timeout,
            sgl_kv_indexer::PrefixIndexError::Unreachable,
            sgl_kv_indexer::PrefixIndexError::QueryTooLarge,
        ] {
            assert_eq!(
                resolve_prefix_query(Err(error.clone()), "tiny").unwrap(),
                sgl_kv_indexer::PrefixOutcome::Empty,
                "{error} should degrade"
            );
        }
    }

    #[test]
    fn rejected_indexer_query_still_fails_selection() {
        assert!(matches!(
            resolve_prefix_query(
                Err(sgl_kv_indexer::PrefixIndexError::Rejected(
                    sgl_kv_indexer::RpcCode::InvalidArgument
                )),
                "tiny"
            ),
            Err(ApiError::PolicySelectionFailed { .. })
        ));
    }

    #[test]
    fn warm_prefix_match_rejects_trivial_single_block_overlap() {
        // 1 shared system-prompt block out of 1000 blocks is NOT a warm cache hit.
        assert!(!is_warm_prefix_match(1, 1000));
        assert!(!is_warm_prefix_match(3, 12));
        // >= 4 blocks AND >= 25% of query blocks counts as warm.
        assert!(is_warm_prefix_match(4, 16));
        assert!(is_warm_prefix_match(250, 1000));
        assert!(!is_warm_prefix_match(249, 1000));
        // Short prompts (< 4 blocks) require a full match.
        assert!(!is_warm_prefix_match(1, 3));
        assert!(is_warm_prefix_match(3, 3));
        assert!(!is_warm_prefix_match(0, 0));
    }
}
