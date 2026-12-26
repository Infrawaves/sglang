// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use super::{forward, preparation::PreparedRequest, reorg, ModelRouting};
use crate::discovery::WorkerMode;
use crate::server::{app_context::AppContext, error::ApiError};
use crate::state::{
    kv_events::PrefixLookupResult,
    work_pull::{Assignment, OfferExpiry},
};
use axum::{
    body::Body,
    http::{HeaderMap, Response},
};
use futures::StreamExt;
use sgl_kv_indexer::PrefixOutcome;
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::{Duration, Instant},
};
use tokio_util::sync::CancellationToken;

/// How often an unclaimed request checks whether its worker fleet changed.
const FLEET_RECHECK: Duration = Duration::from_secs(1);
/// Changes and recoveries inside the fingerprint TTL can cancel out.
const FLEET_REFRESH: Duration = Duration::from_secs(5);
/// Heartbeats prove liveness, not that a worker can fit this prompt.
const NO_CLAIMANT_TIMEOUT: Duration = Duration::from_secs(30);
/// Cool down a claimant whose P/D pair failed admission for about one
/// agent retry interval. Other groups can still serve the request.
const ADMISSION_BACKOFF: Duration = Duration::from_millis(250);
/// Room left in the offer body for the rid, bootstrap fields and sampling
/// defaults dispatch adds after this check. Arbitrary but generous.
const OFFER_BODY_HEADROOM: usize = 64 * 1024;

/// Every worker of the model, prefill and decode, with what eligibility reads
/// from it: whether it admits traffic, its version group and DP ranks. A
/// prefill is eligible only with a compatible decode peer, so a decode coming
/// back must refresh the set as much as a prefill being replaced.
/// Hashed and shared per model for `FLEET_RECHECK` (`PullQueue::fleet_generation`),
/// so queued requests compare one number instead of each rebuilding the fleet.
fn worker_fleet(ctx: &AppContext, request: &PreparedRequest) -> u64 {
    ctx.pull_queue
        .fleet_generation(&request.model.0, FLEET_RECHECK, || {
            // A static worker can restart with the same ID and URL but an empty KV cache.
            let active_agents = ctx.pull_queue.active_worker_epochs();
            let mut fleet: Vec<_> = ctx
                .registry
                .workers_for(&request.model)
                .into_iter()
                .map(|w| {
                    // Everything bucket membership reads off a worker: a
                    // prefill still inside its bootstrap-port grace is skipped
                    // and becomes eligible later with no registry change.
                    (
                        w.id.0.clone(),
                        w.url.trim_end_matches('/').to_owned(),
                        w.mode() as u8,
                        w.breaker.would_allow(),
                        w.awaiting_bootstrap_port(),
                        w.version_group().map(str::to_owned),
                        w.dp_ranks(),
                        w.services(),
                        active_agents.get(w.url.trim_end_matches('/')),
                    )
                })
                .collect();
            fleet.sort();
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            std::hash::Hash::hash(&fleet, &mut hasher);
            std::hash::Hasher::finish(&hasher)
        })
}

/// Pair by version once per bucket. Decode admission still runs only at claim time.
fn eligible_prefills(
    ctx: &AppContext,
    buckets: &[&crate::buckets_reorg::Bucket],
    model: &crate::discovery::ModelId,
) -> HashSet<String> {
    let active = ctx.pull_queue.active_workers();
    buckets
        .iter()
        .flat_map(|bucket| bucket.ready_prefills(&ctx.registry, model))
        .filter(|p| p.dp_ranks() == 1 && active.contains(p.url.trim_end_matches('/')))
        .map(|p| p.url.trim_end_matches('/').to_owned())
        .collect()
}

/// Cached prefix positions for each eligible prefill worker, from the router's
/// local KV-event tree, keyed by the URL the queue matches workers on. Empty
/// without a local tree: the remote KV indexer is not queried on this path.
fn prefix_hits(
    ctx: &AppContext,
    request: &PreparedRequest,
    eligible: &HashSet<String>,
    max_prefix_len: usize,
) -> HashMap<String, usize> {
    let mut hits = HashMap::new();
    if ctx.config.proxy.pull.affinity_max_wait_ms == 0 || max_prefix_len == 0 {
        return hits;
    }
    let (Some(provider), Some(prompt)) = (
        ctx.radix_tree_prefix_provider.as_ref(),
        request.tokens.as_ref(),
    ) else {
        return hits;
    };
    let Some(PrefixLookupResult {
        outcome: PrefixOutcome::Matched { matches, .. },
        query_blocks,
        ..
    }) = provider
        .match_confirmed_request_tokens(&prompt.ids[..max_prefix_len], &request.cache_namespace)
    else {
        return hits;
    };
    if query_blocks == 0 {
        return hits;
    }
    for entry in matches {
        let url = entry.address.trim_end_matches('/');
        if !eligible.contains(url) {
            continue;
        }
        let blocks = (entry.matched_prefix_blocks as usize).min(query_blocks);
        let hit = hits.entry(url.to_owned()).or_insert(0);
        *hit = (*hit).max(provider.matched_positions(blocks));
    }
    hits
}

/// What pull did with one request.
pub(super) enum Pulled {
    Served(Response<Body>),
    /// Dispatch through push using the normal forwarding rules.
    Push(Box<PreparedRequest>, HeaderMap),
}

pub(super) async fn dispatch(
    ctx: &AppContext,
    routing: &ModelRouting<'_>,
    mut request: PreparedRequest,
    headers: HeaderMap,
    start: Instant,
) -> Result<Pulled, ApiError> {
    ctx.pull_queue.check_open()?;
    let ModelRouting::Reorg(resolver) = routing else {
        return Err(ApiError::BadRequest(
            "pull requires HTTP reorg PD routing".into(),
        ));
    };
    if let Some(reason) = unservable(&request)? {
        if ctx.config.proxy.pull.push_fallback {
            request.forward_fallback_ids(ctx)?;
        }
        return fall_back(ctx, request, headers, reason);
    }
    // A byte estimate can prevent a valid prompt from ever fitting a P's token
    // grant (especially for non-ASCII text). Preparation already tokenizes text
    // when a model tokenizer is available, even with ID forwarding disabled.
    let tokens = request
        .tokens
        .as_ref()
        .expect("unservable() requires prompt tokens")
        .ids
        .len();
    if tokens == 0 {
        return Err(ApiError::BadRequest(
            "pull requires a nonempty prompt".into(),
        ));
    }
    // Bytes is reference counted: the snapshot copies no payload.
    let client_body = request.body.clone();
    // Accepted above as one sample; the prefill intake must read it the same way.
    request.drop_null_sample_count()?;
    request.forward_prompt_ids()?;
    // Replacing text with JSON ids can grow the body past what an offer may
    // carry; decide here rather than after the request was queued and claimed.
    if request.body.len() + OFFER_BODY_HEADROOM > crate::state::work_pull::MAX_OFFER_BODY_BYTES {
        // Push gets the request as the client sent it, not pull's rewrite.
        request.restore_body(client_body);
        return fall_back(
            ctx,
            request,
            headers,
            "pull request exceeds 15 MiB once its prompt is token ids",
        );
    }
    // Queue quota counts only the rewritten body. Release the fallback snapshot now.
    drop(client_body);
    serve(ctx, resolver, request, headers, start, tokens)
        .await
        .map(Pulled::Served)
}

/// Hands `request` back to push under `--pull-push-fallback`, or refuses it
/// with `reason`.
fn fall_back(
    ctx: &AppContext,
    request: PreparedRequest,
    headers: HeaderMap,
    reason: &'static str,
) -> Result<Pulled, ApiError> {
    if !ctx.config.proxy.pull.push_fallback {
        return Err(ApiError::BadRequest(reason.into()));
    }
    ctx.pull_queue.record_push_fallback();
    tracing::debug!(
        reason,
        "pull cannot serve this request; dispatching it through push"
    );
    Ok(Pulled::Push(Box::new(request), headers))
}

/// Why pull cannot serve `request`, or `None` when it can. Push can serve
/// every request that fails these checks, which is what the fallback relies on.
fn unservable(request: &PreparedRequest) -> Result<Option<&'static str>, ApiError> {
    if request.body.len() > crate::state::work_pull::MAX_OFFER_BODY_BYTES {
        return Ok(Some("pull request exceeds 15 MiB"));
    }
    let value: serde_json::Value =
        serde_json::from_slice(&request.body).map_err(|e| ApiError::BadRequest(e.to_string()))?;
    if request.path != "/generate"
        || request.fans_out
        || request.cache_namespace.lora_name.is_some()
        || [
            "image_data",
            "audio_data",
            "video_data",
            "input_embeds",
            "session_id",
            "session_params",
            "lora_path",
            "lora_id",
            "positional_embed_overrides",
        ]
        .iter()
        .any(|key| value.get(*key).is_some_and(|v| !v.is_null()))
        || value.get("sampling_params").is_some_and(|params| {
            !params.is_null()
                && (!params.is_object()
                    || params
                        .get("n")
                        .is_some_and(|n| !n.is_null() && n.as_u64() != Some(1))
                    || params
                        .get("beam_width")
                        .is_some_and(|width| !width.is_null() && width.as_u64() != Some(1)))
        })
    {
        return Ok(Some(
            "pull supports one text /generate prompt, n=1, without sessions, adapters, positional overrides or beam search",
        ));
    }
    let ids = value.get("input_ids").and_then(|v| v.as_array());
    if !(value.get("text").is_some_and(|v| v.is_string())
        || ids.is_some_and(|ids| ids.iter().all(|v| v.is_u64())))
    {
        return Ok(Some(
            "pull requires scalar text or a single input_ids array",
        ));
    }
    if request.tokens.is_none() || (value["text"].is_string() && !request.deferred_text_ids) {
        return Ok(Some(
            "pull requires exact prompt tokens; configure a router tokenizer or send input_ids",
        ));
    }
    Ok(None)
}

/// Resolve the claimed worker again and acquire its breaker permit only
/// after selection, so a half-open P cannot exclude its own probe.
async fn admit_claim(
    ctx: &AppContext,
    resolver: &crate::buckets_reorg::BucketResolver,
    request: &PreparedRequest,
    headers: &HeaderMap,
    assignment: &Assignment,
) -> Result<Option<forward::SelectedWorkers>, ApiError> {
    let Some(p) = ctx
        .registry
        .workers_for_mode(&request.model, WorkerMode::Prefill)
        .into_iter()
        .find(|p| p.url.trim_end_matches('/') == assignment.worker_url)
    else {
        assignment.reject_with(OfferExpiry::Replaced);
        return Ok(None);
    };
    match reorg::select_workers_for_prefill(ctx, resolver, request, headers, &p).await {
        Ok((workers, bucket)) => {
            let decode = workers.decode.as_ref().expect("pull selects a P/D pair");
            if assignment.admit_pair(&workers.prefill, decode, bucket) {
                return Ok(Some(workers));
            }
            assignment.reject();
        }
        Err(ApiError::NoPrefillWorkersAvailable { .. } | ApiError::NoHealthyWorkers { .. }) => {
            assignment.reject_with(OfferExpiry::Replaced);
        }
        Err(ApiError::NoDecodeWorkersAvailable { .. } | ApiError::PolicySelectionFailed { .. }) => {
            assignment.reject();
        }
        Err(error) => {
            assignment.reject();
            return Err(error);
        }
    }
    Ok(None)
}

async fn serve(
    ctx: &AppContext,
    resolver: &crate::buckets_reorg::BucketResolver,
    mut request: PreparedRequest,
    headers: HeaderMap,
    start: Instant,
    tokens: usize,
) -> Result<Response<Body>, ApiError> {
    let buckets = reorg::matching_buckets(resolver, &request, &headers)?;
    let mut fleet = worker_fleet(ctx, &request);
    let eligible = eligible_prefills(ctx, &buckets, &request.model);
    if eligible.is_empty() {
        return Err(ApiError::NoPrefillWorkersAvailable {
            model: request.model.0.clone(),
        });
    }
    // Forwarding consumes the parsed body. Keep the same logprob limit across
    // retries and fleet refreshes, and still admit against the full prompt.
    let max_prefix_len = request.max_prefix_len(tokens);
    let matched = prefix_hits(ctx, &request, &eligible, max_prefix_len);
    let (lease, mut claims) =
        ctx.pull_queue
            .enqueue(eligible, matched, tokens, request.body.len())?;
    let enqueued = tokio::time::Instant::now();
    let affinity_wait = Duration::from_millis(ctx.config.proxy.pull.affinity_max_wait_ms);
    // Queue + claim + header phase is bounded by min(stale, request_timeout),
    // while streaming body completion is bounded by stale_request_timeout alone
    // (matching push mode, where request_timeout_secs only bounds headers).
    let stale_deadline = start + ctx.router_inflight_load.stale_request_timeout();
    let header_deadline =
        stale_deadline.min(start + Duration::from_secs(ctx.config.proxy.request_timeout_secs));
    let duration = forward::RequestDurationGuard::new(ctx, &request.model, start);
    // Kept across claim attempts: a worker that claims and rejects faster than
    // the interval must not keep pushing the next refresh out.
    let mut next_check = tokio::time::Instant::now() + FLEET_RECHECK;
    // The initial fingerprint may predate our live membership lookup.
    let mut next_refresh = next_check;
    let dispatch = async {
        // Admission failures must not buy another 30 seconds with each poll.
        let mut base_deadline = tokio::time::Instant::now() + NO_CLAIMANT_TIMEOUT;
        loop {
            let assignment = loop {
                let now = tokio::time::Instant::now();
                if now >= next_check {
                    next_check = now + FLEET_RECHECK;
                    let current = worker_fleet(ctx, &request);
                    if current != fleet || now >= next_refresh {
                        fleet = current;
                        next_refresh = now + FLEET_REFRESH;
                        let eligible = eligible_prefills(ctx, &buckets, &request.model);
                        // The KV subscriber may clear a restarted worker's tree
                        // after its new epoch is already visible. Recheck on each
                        // refresh until the queue switches to FIFO for this prompt.
                        let matched = if enqueued.elapsed() < affinity_wait {
                            prefix_hits(ctx, &request, &eligible, max_prefix_len)
                        } else {
                            HashMap::new()
                        };
                        ctx.pull_queue.update_candidates(&lease, eligible, matched);
                    }
                }
                // After the base budget runs out, recompute at every fleet
                // check. A lost prefix can shorten a previously extended wait.
                let claim_deadline = if now < base_deadline {
                    base_deadline
                } else {
                    base_deadline
                        .checked_add(lease.affinity_wait().unwrap_or_default())
                        .unwrap_or_else(|| header_deadline.into())
                };
                if now >= claim_deadline {
                    return Err(ApiError::NoPrefillWorkersAvailable {
                        model: request.model.0.clone(),
                    });
                }
                tokio::select! {
                    biased;
                    claim = claims.recv() => {
                        break claim.ok_or(ApiError::PrefillFailed { status: None })?;
                    }
                    _ = tokio::time::sleep_until(next_check.min(claim_deadline)) => {}
                }
            };
            if let Some(workers) =
                admit_claim(ctx, resolver, &request, &headers, &assignment).await?
            {
                let result = forward::forward_request(
                    ctx,
                    &mut request,
                    workers,
                    headers.clone(),
                    start,
                    &duration,
                    Some(assignment.clone()),
                )
                .await;
                // A commit is never replayable, including on transport failure.
                if !assignment.expired() {
                    return result.map(|r| r.response);
                }
            }
            // Use the recorded reason even if expiry raced admission or a rejection.
            match assignment.expiry_reason() {
                Some(OfferExpiry::LeaseElapsed) => {
                    ctx.pull_queue.requeue(&lease);
                    base_deadline = tokio::time::Instant::now() + NO_CLAIMANT_TIMEOUT;
                }
                Some(OfferExpiry::Rejected) => {
                    ctx.pull_queue.requeue_after(&lease, ADMISSION_BACKOFF)
                }
                Some(OfferExpiry::HeldElsewhere(until)) => {
                    ctx.pull_queue.requeue_at(&lease, Some(until))
                }
                Some(OfferExpiry::Replaced) => ctx.pull_queue.requeue(&lease),
                None => return Err(ApiError::PrefillFailed { status: None }),
            }
        }
    };
    let response = tokio::time::timeout_at(header_deadline.into(), dispatch)
        .await
        .map_err(|_| ApiError::StaleRequestExpired {
            model: request.model.0.clone(),
        })??;
    // Non-2xx upstream bodies have already been collected. Stop P before
    // returning the error, even if the client never consumes its response.
    if !response.status().is_success() {
        lease.expire();
        return Ok(response);
    }
    // The deadline belongs to the client's response, not the upstream pump:
    // a short D stream can be fully buffered while the client is still idle.
    // A weak lease lets disconnect reclaim the request without waiting for the
    // timer; expiry also removes pending state so draining never waits on it.
    let lease = Arc::new(lease);
    let weak_lease = Arc::downgrade(&lease);
    let finished = CancellationToken::new();
    let deadline_guard = finished.clone().drop_guard();
    tokio::spawn(async move {
        tokio::select! {
            biased;
            _ = finished.cancelled() => {}
            _ = tokio::time::sleep_until(stale_deadline.into()) => {
                if let Some(lease) = weak_lease.upgrade() {
                    lease.expire();
                }
            }
        }
    });
    Ok(response.map(|body| {
        let stream = futures::stream::try_unfold(
            (body.into_data_stream(), lease, deadline_guard),
            move |(mut body, lease, guard)| async move {
                let expiration = lease.expiration();
                let item = tokio::select! {
                    biased;
                    _ = expiration.cancelled() => {
                        return Err(axum::Error::new(std::io::Error::other(
                            "response exceeded stale_request_timeout",
                        )));
                    }
                    item = body.next() => item,
                };
                match item {
                    Some(Ok(bytes)) => Ok(Some((bytes, (body, lease, guard)))),
                    Some(Err(error)) => {
                        lease.expire();
                        Err(error)
                    }
                    None => {
                        lease.finish();
                        Ok(None)
                    }
                }
            },
        );
        Body::from_stream(stream)
    }))
}
