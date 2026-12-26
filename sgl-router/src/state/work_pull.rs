// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Bounded router-owned requests and fenced, idempotent pull assignments.
//! A committed assignment is never made available to a second prefill worker.
use crate::buckets_reorg::{Bucket, BucketGroups};
use crate::config::PullConfig;
use crate::discovery::WorkerMode;
use crate::health::circuit_breaker::{CircuitBreaker, OwnedCircuitPermit};
use crate::server::error::ApiError;
use crate::workers::{Worker, WorkerRegistry};
use axum::body::Body;
use axum::http::{HeaderMap, Response, StatusCode};
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, Notify};
use tokio_util::sync::CancellationToken;

pub const MAX_OUTCOME_BYTES: usize = 4 * 1024 * 1024;
/// Largest prefill body an offer carries; the agent caps offers at 16 MiB.
pub const MAX_OFFER_BODY_BYTES: usize = 15 * 1024 * 1024;
// The raw HTTP body is a JSON string in the control message. Each byte can
// expand to a six-byte JSON escape, in addition to the bounded identity fields.
pub const MAX_OUTCOME_WIRE_BYTES: usize = 6 * MAX_OUTCOME_BYTES + 16 * 1024;

#[derive(Clone, Debug, Serialize)]
pub struct Offer {
    pub status: &'static str,
    pub assignment_id: String,
    pub request_id: String,
    pub path: &'static str,
    pub body: serde_json::Value,
    pub headers: HashMap<String, String>,
    pub input_tokens: usize,
    pub expires_in_ms: u64,
}

#[derive(Deserialize)]
pub struct Acquire {
    pub worker_url: String,
    pub worker_epoch: String,
    pub dp_rank: u32,
    pub poll_id: String,
    pub max_tokens: usize,
    /// Remaining compute watermark (tokens). When omitted by older agents,
    /// falls back to `max_tokens` for wire compatibility.
    #[serde(default)]
    pub max_work_tokens: Option<usize>,
    /// True when the worker's pending compute queue is clear, allowing one
    /// oversized request whose prompt exceeds `max_work_tokens` (within KV).
    #[serde(default)]
    pub allow_oversized_work: bool,
    pub max_requests: usize,
    /// Uncommitted offers this worker may hold at once: its concurrent claims.
    #[serde(default = "one")]
    pub max_offered: usize,
    pub wait_ms: u64,
    /// A shared worker can be in a backfill window set by another router.
    /// Fix its end once at receipt so long-poll rescans cannot extend it.
    #[serde(
        default,
        rename = "backfill_remaining_ms",
        deserialize_with = "poll_deadline"
    )]
    pub backfill_until: Option<Instant>,
}

const MAX_POLL_MS: u64 = 30_000;

fn poll_deadline<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Instant>, D::Error> {
    let ms = u64::deserialize(deserializer)?.min(MAX_POLL_MS);
    Ok((ms > 0).then(|| Instant::now() + Duration::from_millis(ms)))
}

impl Acquire {
    fn is_heartbeat(&self) -> bool {
        self.max_tokens == 0 || self.max_work_tokens == Some(0)
    }

    fn effective_claim_limit(&self) -> usize {
        if self.allow_oversized_work {
            self.max_tokens
        } else {
            self.max_work_tokens
                .map_or(self.max_tokens, |work| self.max_tokens.min(work))
        }
    }

    fn fits(&self, tokens: usize) -> bool {
        tokens <= self.effective_claim_limit()
    }
}

fn one() -> usize {
    1
}

/// Upper bound on `Acquire::max_offered`, so one agent cannot pin the queue.
pub const MAX_OFFERED_PER_WORKER: usize = 16;
/// Fitting requests one claim compares for prefix affinity.
const AFFINITY_SCAN: usize = 16;

#[derive(Deserialize)]
pub struct Action {
    pub assignment_id: String,
    pub worker_epoch: String,
    pub worker_url: Option<String>,
}

#[derive(Deserialize)]
pub struct Reject {
    #[serde(flatten)]
    pub action: Action,
    /// A poll opened before another router's hold may return an offer
    /// during it. The same worker can claim again when the hold ends.
    #[serde(
        default,
        rename = "hold_remaining_ms",
        deserialize_with = "poll_deadline"
    )]
    pub hold_until: Option<Instant>,
}

#[derive(Deserialize)]
pub struct Outcome {
    #[serde(flatten)]
    pub action: Action,
    pub status_code: u16,
    pub body: String,
}

/// These all report "expired" to agents. Only a published offer timing out renews
/// the client's no-claim timeout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OfferExpiry {
    LeaseElapsed,
    Rejected,
    HeldElsewhere(Instant),
    Replaced,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Offered,
    Committed,
    Completed,
    Cancelled,
    Expired(OfferExpiry),
}
impl Phase {
    fn name(self) -> &'static str {
        match self {
            Self::Offered => "offered",
            Self::Committed => "committed",
            Self::Completed => "completed",
            Self::Cancelled => "cancelled",
            Self::Expired(_) => "expired",
        }
    }
    fn terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Cancelled | Self::Expired(_))
    }
}
/// Cumulative pull counters, rendered on `/metrics` scrape.
#[derive(Default)]
struct PullCounters {
    enqueued: AtomicU64,
    queue_full: AtomicU64,
    push_fallback: AtomicU64,
    offered: AtomicU64,
    committed: AtomicU64,
    completed: AtomicU64,
    cancelled: AtomicU64,
    expired: AtomicU64,
    /// Enqueue to commit, across every attempt of the request.
    queue_wait_us: AtomicU64,
    /// Assignment creation to commit: one claim's control-plane round trips.
    claim_us: AtomicU64,
}

fn micros(elapsed: Duration) -> u64 {
    u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX)
}

/// Only an outstanding offer needs these identities and its selected groups.
/// An in-place Service change need not invalidate an offer if another Service
/// in the same group still matches.
struct OfferedPair {
    workers: [Arc<Worker>; 2],
    services: [Option<HashSet<String>>; 2],
}

impl OfferedPair {
    /// Called once under the registry write lock and the assignment lock.
    fn admit_decode(&self) -> Result<OwnedCircuitPermit, OfferExpiry> {
        let [prefill, decode] = &self.workers;
        if prefill.mode() != WorkerMode::Prefill
            || decode.mode() != WorkerMode::Decode
            || self
                .workers
                .iter()
                .zip(&self.services)
                .any(|(worker, filter)| {
                    filter
                        .as_ref()
                        .is_some_and(|services| !worker.matches_services(services))
                })
        {
            return Err(OfferExpiry::Replaced);
        }
        // Another offer may have claimed the last recovery probe while the
        // agent was binding capacity. It is still safe to reselect now.
        decode.breaker.acquire_owned().ok_or(OfferExpiry::Replaced)
    }
}

struct AssignmentState {
    phase: Phase,
    offer: Option<Offer>,
    prefill_permit: Option<OwnedCircuitPermit>,
    offered_pair: Option<Arc<OfferedPair>>,
    decode_permit: Option<OwnedCircuitPermit>,
    outcome: Option<(u16, String)>,
    /// Set once the client's response ended while still committed. The
    /// background prefill task still needs its outcome before this deadline.
    orphaned_until: Option<Instant>,
    /// Committed work ended by the prefill side (its agent rejected it, or its
    /// epoch rotated): a prefill failure, not a router-side cancellation.
    prefill_cancelled: bool,
}
impl AssignmentState {
    /// Preserve the background task's result after the client no longer needs
    /// the body, including a failure carried by a successful SSE response.
    fn compact_outcome(&mut self) {
        if let Some((status, body)) = &mut self.outcome {
            *body = if (200..300).contains(status)
                && crate::proxy::sse::has_error_event(body.as_bytes())
            {
                "data: {\"error\":{}}\n\n".into()
            } else {
                String::new()
            };
        }
    }
}
pub struct Assignment {
    pub id: String,
    pub worker_url: String,
    epoch: String,
    poll_id: String,
    tokens: usize,
    expires: Instant,
    created: Instant,
    enqueued: Instant,
    /// The queued request (lease id) this assignment serves.
    request: String,
    hold: Arc<QuotaHold>,
    expiration: CancellationToken,
    state: Mutex<AssignmentState>,
    changed: Notify,
    queue_changed: Arc<Notify>,
    counters: Arc<PullCounters>,
    /// The queue's terminal log: each assignment appends itself once, on its
    /// first terminal transition, so tombstones are evicted in that order
    /// instead of by scanning every assignment under the queue lock.
    retired: Arc<Mutex<VecDeque<(Instant, String)>>>,
}
impl Assignment {
    pub fn expiration(&self) -> CancellationToken {
        self.expiration.clone()
    }

    fn notify_changed(&self) {
        self.changed.notify_waiters();
        // Leaving Offered makes another queued request claimable by this P.
        // Wake queue waiters as well as this assignment's client/worker.
        self.queue_changed.notify_waiters();
    }
    /// The only writer of `phase` outside tests, so each change counts once.
    fn transition(&self, state: &mut AssignmentState, to: Phase) {
        if state.phase == to {
            return;
        }
        if to.terminal() && !state.phase.terminal() {
            drop(state.prefill_permit.take());
            // P can finish before the dispatch task wakes to send D.
            if to != Phase::Completed {
                state.decode_permit = None;
            }
            // A leaf lock: nothing holding it takes an assignment or queue lock.
            self.retired
                .lock()
                .unwrap()
                .push_back((Instant::now(), self.id.clone()));
        }
        // Only the first accept needs the original registration identities.
        state.offered_pair = None;
        state.phase = to;
        let c = &self.counters;
        match to {
            Phase::Committed => {
                self.hold.release();
                c.committed.fetch_add(1, Ordering::Relaxed);
                c.queue_wait_us
                    .fetch_add(micros(self.enqueued.elapsed()), Ordering::Relaxed);
                c.claim_us
                    .fetch_add(micros(self.created.elapsed()), Ordering::Relaxed);
            }
            Phase::Completed => {
                c.completed.fetch_add(1, Ordering::Relaxed);
            }
            Phase::Cancelled => {
                c.cancelled.fetch_add(1, Ordering::Relaxed);
            }
            Phase::Expired(_) => {
                c.expired.fetch_add(1, Ordering::Relaxed);
            }
            Phase::Offered => {}
        }
    }
    fn state(&self) -> std::sync::MutexGuard<'_, AssignmentState> {
        let mut state = self.state.lock().unwrap();
        let now = Instant::now();
        self.expire_offer_locked(&mut state, now);
        self.expire_orphan_locked(&mut state, now);
        state
    }
    fn expire_offer_locked(&self, state: &mut AssignmentState, now: Instant) {
        if state.phase == Phase::Offered && now >= self.expires {
            // A timeout during pair selection or serialization is an admission
            // failure. The agent never got a lease to accept, so retain both
            // the original claim deadline and the elapsed affinity credit.
            let reason = if state.offer.take().is_some() {
                OfferExpiry::LeaseElapsed
            } else {
                OfferExpiry::Rejected
            };
            self.transition(state, Phase::Expired(reason));
            self.notify_changed();
        }
    }
    fn expire_orphan(&self, now: Instant) {
        let mut state = self.state.lock().unwrap();
        self.expire_orphan_locked(&mut state, now);
    }
    fn expire_orphan_locked(&self, state: &mut AssignmentState, now: Instant) {
        if state.phase == Phase::Committed && state.orphaned_until.is_some_and(|at| now >= at) {
            self.transition(state, Phase::Cancelled);
            self.notify_changed();
        }
    }
    pub fn status(&self) -> &'static str {
        self.state().phase.name()
    }
    pub fn expired(&self) -> bool {
        self.expiry_reason().is_some()
    }
    pub(crate) fn expiry_reason(&self) -> Option<OfferExpiry> {
        match self.state().phase {
            Phase::Expired(reason) => Some(reason),
            _ => None,
        }
    }
    /// Attach admission before publishing the offer. P may finish after D's
    /// response ends, so the assignment owns the permit until its terminal state.
    pub(crate) fn admit_pair(
        &self,
        prefill: &Arc<Worker>,
        decode: &Arc<Worker>,
        bucket: &Bucket,
    ) -> bool {
        let BucketGroups::Pd {
            prefill: p_group,
            decode: d_group,
        } = &bucket.groups
        else {
            return false;
        };
        let mut state = self.state();
        if state.phase != Phase::Offered
            || state.prefill_permit.is_some()
            || prefill.url.trim_end_matches('/') != self.worker_url
            || prefill.dp_ranks() != 1
        {
            return false;
        }
        let Some(permit) = prefill.breaker.acquire_owned() else {
            return false;
        };
        state.prefill_permit = Some(permit);
        state.offered_pair = Some(Arc::new(OfferedPair {
            workers: [prefill.clone(), decode.clone()],
            services: [
                p_group.worker_services.clone(),
                d_group.worker_services.clone(),
            ],
        }));
        true
    }

    pub(crate) fn take_decode_permit(&self) -> Result<OwnedCircuitPermit, ApiError> {
        self.state()
            .decode_permit
            .take()
            .ok_or(ApiError::PullAssignmentCancelled)
    }
    pub fn cancel(&self) {
        let mut state = self.state();
        if matches!(state.phase, Phase::Offered | Phase::Committed) {
            self.transition(&mut state, Phase::Cancelled);
            state.offer = None;
            self.notify_changed();
        }
    }
    fn abandon(&self) {
        self.cancel();
        // The client can leave after P reports but before response() consumes
        // it. Preserve its classification without retaining the full body.
        let mut state = self.state();
        state.decode_permit = None;
        state.compact_outcome();
    }
    /// Production commits through [`PullQueue::accept`], which also leaves the FIFO.
    #[cfg(test)]
    fn accept(&self) -> &'static str {
        self.accept_if(true)
    }
    fn accept_if(&self, pair_registered: bool) -> &'static str {
        let mut state = self.state();
        if state.phase == Phase::Offered && state.offer.is_some() {
            // Recheck registration only for the first commit. A repeated accept
            // must preserve a committed assignment even after either worker disappears.
            let phase = if !pair_registered {
                Phase::Expired(OfferExpiry::Replaced)
            } else {
                match state
                    .offered_pair
                    .as_deref()
                    .map(OfferedPair::admit_decode)
                    .transpose()
                {
                    Ok(permit) => {
                        state.decode_permit = permit;
                        Phase::Committed
                    }
                    Err(reason) => Phase::Expired(reason),
                }
            };
            self.transition(&mut state, phase);
            state.offer = None;
            self.notify_changed();
        }
        state.phase.name()
    }
    pub fn reject(&self) -> &'static str {
        self.reject_with(OfferExpiry::Rejected)
    }
    pub(crate) fn reject_with(&self, reason: OfferExpiry) -> &'static str {
        let mut state = self.state();
        let to = match state.phase {
            Phase::Offered => Phase::Expired(reason),
            Phase::Committed => {
                state.prefill_cancelled = true;
                Phase::Cancelled
            }
            other => other,
        };
        self.transition(&mut state, to);
        state.offer = None;
        self.notify_changed();
        state.phase.name()
    }
    pub fn outcome(&self, status: u16, body: String) -> &'static str {
        let mut state = self.state();
        match state.phase {
            Phase::Committed => {
                // Count the first committed outcome even when D's response has
                // already ended. Resolve the breaker before releasing the probe.
                if let Some(permit) = &state.prefill_permit {
                    crate::proxy::record_upstream_status(permit.breaker(), status);
                }
                state.outcome = Some((status, body));
                if state.orphaned_until.is_some() {
                    state.compact_outcome();
                }
                self.transition(&mut state, Phase::Completed);
            }
            // No execution was authorized; let the waiting client reoffer safely.
            Phase::Offered => self.transition(&mut state, Phase::Expired(OfferExpiry::Rejected)),
            _ => {}
        }
        state.offer = None;
        self.notify_changed();
        state.phase.name()
    }
    pub async fn offer(&self) -> Option<Offer> {
        loop {
            let changed = self.changed.notified();
            {
                let state = self.state();
                if state.phase != Phase::Offered {
                    return None;
                }
                if let Some(mut offer) = state.offer.clone() {
                    offer.expires_in_ms = self
                        .expires
                        .saturating_duration_since(Instant::now())
                        .as_millis() as u64;
                    return Some(offer);
                }
            }
            let _ = tokio::time::timeout_at(self.expires.into(), changed).await;
        }
    }
    pub async fn publish_and_wait(
        &self,
        rid: &str,
        path: &'static str,
        body: &Bytes,
        headers: &HeaderMap,
    ) -> Result<(), ApiError> {
        if body.len() > MAX_OFFER_BODY_BYTES {
            return Err(ApiError::BadRequest(
                "pull offer payload exceeds 15 MiB".into(),
            ));
        }
        let body = serde_json::from_slice(body).map_err(|e| ApiError::BadRequest(e.to_string()))?;
        // Must match what the agent forwards to its local /generate
        // (`PrefillPullAgent._execute`): trace context only.
        let headers = ["traceparent", "tracestate", "baggage"]
            .into_iter()
            .filter_map(|name| {
                headers
                    .get(name)
                    .and_then(|v| v.to_str().ok())
                    .filter(|v| v.len() <= 4096)
                    .map(|v| (name.to_owned(), v.to_owned()))
            })
            .collect();
        {
            let mut state = self.state();
            if state.phase == Phase::Offered {
                state.offer = Some(Offer {
                    status: "offer",
                    assignment_id: self.id.clone(),
                    request_id: rid.to_owned(),
                    path,
                    body,
                    headers,
                    input_tokens: self.tokens,
                    expires_in_ms: 0,
                });
                self.changed.notify_waiters();
            }
        }
        loop {
            let changed = self.changed.notified();
            match self.state().phase {
                Phase::Committed | Phase::Completed => return Ok(()),
                Phase::Offered => {}
                _ => return Err(ApiError::PrefillFailed { status: None }),
            }
            let _ = tokio::time::timeout_at(self.expires.into(), changed).await;
        }
    }
    pub async fn response(&self) -> Result<Response<Body>, ApiError> {
        loop {
            let changed = self.changed.notified();
            let orphaned_until = {
                let mut state = self.state();
                if let Some((status, body)) = state.outcome.take() {
                    return Ok(Response::builder()
                        .status(status)
                        .header("content-type", "application/json")
                        .body(Body::from(body))
                        .unwrap());
                }
                if state.phase == Phase::Cancelled && !state.prefill_cancelled {
                    return Err(ApiError::PullAssignmentCancelled);
                }
                if state.phase.terminal() {
                    return Err(ApiError::PrefillFailed { status: None });
                }
                state.orphaned_until
            };
            if let Some(until) = orphaned_until {
                let _ = tokio::time::timeout_at(until.into(), changed).await;
            } else {
                changed.await;
            }
        }
    }
}

/// Why a poll claimed nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Unclaimed {
    Nothing,
    /// Intake closed and no queued or uncommitted work can return.
    Drained,
    /// The breaker is open or already has a recovery probe.
    BreakerUnavailable,
    /// A starved request this worker cannot fit yet holds it back.
    Held(Instant),
}

/// What one acquire long poll ended with.
#[derive(Debug)]
pub enum Polled {
    Offer(Box<Offer>),
    Empty,
    /// Held back for a starved request: the worker should ask its scheduler
    /// for fresher room and poll again soon, not wait out a long poll.
    Held(Instant),
    /// A claimed request was undone before an offer could be published (for
    /// example, decode unavailable or client disconnect): the worker should
    /// retry after a short backoff instead of sleeping the full retry interval.
    Retry,
}

/// What `--pull-max-requests/bytes/tokens` bound: requests not yet committed.
/// Committed work is bounded by its decode worker's admission instead, so a
/// long decode no longer keeps new requests out with 503s.
#[derive(Default)]
struct Quota {
    requests: AtomicUsize,
    bytes: AtomicUsize,
    tokens: AtomicUsize,
}

/// One request's share of [`Quota`], returned exactly once: at commit, or when
/// the request ends uncommitted.
struct QuotaHold {
    quota: Arc<Quota>,
    tokens: usize,
    bytes: usize,
    held: AtomicBool,
}

impl QuotaHold {
    fn release(&self) {
        if self.held.swap(false, Ordering::Relaxed) {
            self.quota.requests.fetch_sub(1, Ordering::Relaxed);
            self.quota.bytes.fetch_sub(self.bytes, Ordering::Relaxed);
            self.quota.tokens.fetch_sub(self.tokens, Ordering::Relaxed);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Deferral {
    RemotePrefix,
    HotterRequest,
}

/// Disjoint intervals during which fitting polls deferred to cache affinity.
/// Times are offsets from enqueue, bounded by the original affinity window.
#[derive(Default)]
struct AffinityWait {
    elapsed: Duration,
    since: Option<Duration>,
    skipped: HashMap<String, Deferral>,
}

impl AffinityWait {
    fn defer(&mut self, worker: &str, age: Duration, reason: Deferral) {
        self.since.get_or_insert(age);
        if let Some(previous) = self.skipped.get_mut(worker) {
            *previous = reason;
        } else {
            self.skipped.insert(worker.to_owned(), reason);
        }
    }

    fn stop(&mut self, age: Duration) {
        if let Some(since) = self.since.take() {
            self.elapsed += age.saturating_sub(since);
            self.skipped.clear();
        }
    }

    // Losing one of several fitting workers does not end a shared interval
    // while another one is still waiting for a better cache.
    fn refresh(
        &mut self,
        eligible: &HashSet<String>,
        matched: &HashMap<String, usize>,
        age: Duration,
    ) {
        if self.since.is_none() {
            return;
        }
        let best = matched.values().copied().max().unwrap_or(0);
        // Local overtaking compares two requests, not two workers' hits on
        // the same request. It survives a refresh while the claimant remains.
        self.skipped.retain(|worker, reason| {
            eligible.contains(worker)
                && (*reason == Deferral::HotterRequest
                    || matched.get(worker).copied().unwrap_or(0) < best)
        });
        if self.skipped.is_empty() {
            self.stop(age);
        }
    }

    /// While deferred, project through the window. A refresh can shorten it.
    fn credit(&self, window: Duration) -> Option<Duration> {
        let active = self
            .since
            .map_or(Duration::ZERO, |since| window.saturating_sub(since));
        let total = self.elapsed.saturating_add(active).min(window);
        (!total.is_zero()).then_some(total)
    }
}

struct Pending {
    eligible: HashSet<String>,
    tokens: usize,
    hold: Arc<QuotaHold>,
    expiration: CancellationToken,
    claims: mpsc::UnboundedSender<Arc<Assignment>>,
    current: Option<Arc<Assignment>>,
    enqueued: Instant,
    affinity_wait: AffinityWait,
    /// Latest cached prompt token counts by eligible worker URL.
    matched: HashMap<String, usize>,
    /// Admission rejected this claimant or its compatible decode group.
    retry_after: HashMap<String, Instant>,
}

impl Pending {
    fn backed_off_until(&self, worker: &str, now: Instant) -> Option<Instant> {
        self.retry_after.get(worker).copied().filter(|&at| at > now)
    }

    fn prefers_other(&self, worker: &str, now: Instant) -> bool {
        let mine = self.matched.get(worker).copied().unwrap_or(0);
        self.matched
            .iter()
            .any(|(url, &tokens)| tokens > mine && self.backed_off_until(url, now).is_none())
    }
}

#[derive(Default)]
struct QueueState {
    /// Set once shutdown stops new intake; held requests still finish.
    closing: bool,
    /// Each worker's assignments that were live when last looked at; terminal
    /// ones are dropped as they are seen. Bounded by in-flight work per worker,
    /// unlike `assignments`, which also keeps tombstones for idempotent replies.
    by_worker: HashMap<String, Vec<Arc<Assignment>>>,
    pending: HashMap<String, Pending>,
    fifo: VecDeque<String>,
    assignments: HashMap<String, Arc<Assignment>>,
    /// Per worker: the current epoch, and retired ones with when each last
    /// retired or was refused. A retired epoch is refused until it stays silent
    /// for `TOMBSTONE_TTL`; at most `MAX_RETIRED_EPOCHS` are kept.
    epochs: HashMap<String, (String, HashMap<String, Instant>)>,
    /// Largest grant each worker has reported: a request above it may never fit.
    largest_grant: HashMap<String, usize>,
    /// Committed assignments whose client finished, by outcome deadline; the
    /// grace is constant, so pushing to the back keeps it sorted.
    orphans: VecDeque<(Instant, Arc<Assignment>)>,
    /// Last valid acquire or zero-budget heartbeat per worker. Separate from
    /// capacity, so a saturated P can remain an eligible queue destination.
    last_poll: HashMap<String, Instant>,
    /// A worker gets a full backfill window after its last advertised hold,
    /// even if the oldest waiting request changes in the meantime.
    last_hold_end: HashMap<String, Instant>,
}
/// Agents heartbeat every 10 s even while their scheduler has no capacity.
/// Allow a missed heartbeat and the control timeout before dropping eligibility.
const WORKER_LIVE_FOR: Duration = Duration::from_secs(45);
/// An agent long-polls at least every 30 s, so ten idle minutes means it is gone.
const WORKER_IDLE_FORGET: Duration = Duration::from_secs(600);

/// `url`'s live assignments, pruning the terminal ones first.
fn live<'a>(
    by_worker: &'a mut HashMap<String, Vec<Arc<Assignment>>>,
    url: &str,
) -> &'a [Arc<Assignment>] {
    match by_worker.get_mut(url) {
        Some(list) => {
            list.retain(|a| !a.state().phase.terminal());
            list
        }
        None => &[],
    }
}

/// How long a terminal assignment answers status/outcome before it is dropped.
const TOMBSTONE_TTL: Duration = Duration::from_secs(600);
/// Bounds the fencing history of one worker URL. Arbitrary; an agent that
/// restarts this often within `TOMBSTONE_TTL` is refused until older ones age out.
const MAX_RETIRED_EPOCHS: usize = 128;

impl QueueState {
    fn active_urls(&self, now: Instant) -> impl Iterator<Item = &String> {
        self.last_poll
            .iter()
            .filter(move |(_, at)| now.saturating_duration_since(**at) < WORKER_LIVE_FOR)
            .map(|(url, _)| url)
    }

    /// Drops the epoch fence and grant history of workers that stopped polling
    /// and hold no live assignment, so worker churn under discovery stays bounded.
    fn forget_idle_workers(&mut self, now: Instant) {
        let idle: Vec<String> = self
            .last_poll
            .iter()
            .filter(|(_, at)| now.duration_since(**at) >= WORKER_IDLE_FORGET)
            .map(|(url, _)| url.clone())
            .collect();
        for url in idle {
            if live(&mut self.by_worker, &url).is_empty() {
                self.by_worker.remove(&url);
                self.last_poll.remove(&url);
                self.epochs.remove(&url);
                self.largest_grant.remove(&url);
                self.last_hold_end.remove(&url);
            }
        }
    }
}

pub struct PullQueue {
    pub(crate) instance_id: String,
    limits: PullConfig,
    state: Mutex<QueueState>,
    changed: Arc<Notify>,
    counters: Arc<PullCounters>,
    quota: Arc<Quota>,
    retired: Arc<Mutex<VecDeque<(Instant, String)>>>,
    /// Per model: when the worker-fleet fingerprint was computed, and its value.
    fleet_cache: Mutex<HashMap<String, (Instant, u64)>>,
}
impl PullQueue {
    pub fn new(limits: PullConfig) -> Arc<Self> {
        Arc::new(Self {
            instance_id: uuid::Uuid::new_v4().to_string(),
            limits,
            state: Mutex::new(QueueState::default()),
            changed: Arc::new(Notify::new()),
            counters: Arc::new(PullCounters::default()),
            quota: Arc::new(Quota::default()),
            retired: Arc::new(Mutex::new(VecDeque::new())),
            fleet_cache: Mutex::new(HashMap::new()),
        })
    }

    /// Stops new requests at the door. Already queued or claimed requests keep
    /// being claimed and served, which needs the control plane: the server must
    /// keep accepting connections until [`Self::drained`] resolves.
    pub fn close(&self) {
        // Under the queue lock, as enqueue's check and drained's emptiness test
        // are: otherwise an enqueue past its check could land after drained()
        // saw an empty queue and the listener closed.
        self.state.lock().unwrap().closing = true;
        self.changed.notify_waiters();
    }

    pub(crate) fn check_open(&self) -> Result<(), ApiError> {
        if self.state.lock().unwrap().closing {
            return Err(ApiError::PullDraining);
        }
        Ok(())
    }

    /// Resolves once no request is held: every queued, claimed or decoding
    /// request has answered its client or given up, and every committed
    /// prefill whose client already finished has reported or passed its grace.
    /// Exiting earlier left the agent retrying that outcome against a gone router.
    pub async fn drained(&self) {
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            let next_orphan = {
                let mut state = self.state.lock().unwrap();
                Self::expire_orphans(&mut state, Instant::now());
                state
                    .orphans
                    .retain(|(_, a)| a.state().phase == Phase::Committed);
                if state.pending.is_empty() && state.orphans.is_empty() {
                    return;
                }
                state.orphans.front().map(|(at, _)| *at)
            };
            match next_orphan {
                Some(at) => {
                    let _ = tokio::time::timeout_at(at.into(), changed).await;
                }
                None => changed.await,
            }
        }
    }

    /// The model's worker-fleet fingerprint, recomputed at most once per `ttl`
    /// and shared by every queued request of that model.
    pub fn fleet_generation(
        &self,
        model: &str,
        ttl: Duration,
        compute: impl FnOnce() -> u64,
    ) -> u64 {
        let now = Instant::now();
        let mut cache = self.fleet_cache.lock().unwrap();
        if let Some(&(at, generation)) = cache.get(model) {
            if now.duration_since(at) < ttl {
                return generation;
            }
        }
        let generation = compute();
        cache.insert(model.to_owned(), (now, generation));
        generation
    }

    /// Registered engines alone do not imply that a pull agent can claim work.
    /// Only agents that contacted this router recently belong to the pull fleet.
    pub fn active_workers(&self) -> HashSet<String> {
        self.active_workers_at(Instant::now())
    }

    fn active_workers_at(&self, now: Instant) -> HashSet<String> {
        self.state
            .lock()
            .unwrap()
            .active_urls(now)
            .cloned()
            .collect()
    }

    /// Snapshot presence and identity together for the shared fleet fingerprint.
    pub(crate) fn active_worker_epochs(&self) -> HashMap<String, String> {
        let state = self.state.lock().unwrap();
        state
            .active_urls(Instant::now())
            .map(|url| (url.clone(), state.epochs[url].0.clone()))
            .collect()
    }

    /// Drops tombstones past their TTL, then the oldest while there are `cap`.
    /// Live assignments are not counted: committed ones are bounded by the
    /// prefills' own admission, and counting them stopped every offer once
    /// enough requests were in flight.
    fn evict_tombstones(&self, state: &mut QueueState, now: Instant, cap: usize) {
        // `retired` holds exactly the tombstones still in `assignments`.
        let mut retired = self.retired.lock().unwrap();
        while let Some((at, id)) = retired.front() {
            if now.duration_since(*at) < TOMBSTONE_TTL && retired.len() < cap {
                break;
            }
            state.assignments.remove(id);
            retired.pop_front();
        }
    }

    /// Cancels committed assignments whose client finished and whose outcome
    /// is overdue. Run on every poll from any worker, so it does not wait for
    /// the claimant (possibly gone) to read its status.
    fn expire_orphans(state: &mut QueueState, now: Instant) {
        while let Some((at, _)) = state.orphans.front() {
            if *at > now {
                break;
            }
            let (_, a) = state.orphans.pop_front().unwrap();
            a.expire_orphan(now);
        }
    }

    pub fn record_push_fallback(&self) {
        self.counters.push_fallback.fetch_add(1, Ordering::Relaxed);
    }

    /// Prometheus text for the pull queue: live occupancy plus cumulative counters.
    pub fn render_metrics(&self) -> String {
        let (waiting, claimed, bytes, tokens) = {
            let state = self.state.lock().unwrap();
            let waiting = state
                .pending
                .values()
                .filter(|p| p.current.is_none())
                .count();
            (
                waiting,
                state.pending.len() - waiting,
                self.quota.bytes.load(Ordering::Relaxed),
                self.quota.tokens.load(Ordering::Relaxed),
            )
        };
        let c = &self.counters;
        let read = |v: &AtomicU64| v.load(Ordering::Relaxed);
        let mut out = String::new();
        let mut metric = |name: &str, kind: &str, help: &str, samples: &[(&str, String)]| {
            out.push_str(&format!("# HELP {name} {help}\n# TYPE {name} {kind}\n"));
            for (labels, value) in samples {
                out.push_str(&format!("{name}{labels} {value}\n"));
            }
        };
        metric(
            "sgl_router_pull_requests",
            "gauge",
            "Requests the pull queue holds. state=waiting: unclaimed; state=claimed: offered, executing, or in decode until the response ends.",
            &[
                ("{state=\"waiting\"}", waiting.to_string()),
                ("{state=\"claimed\"}", claimed.to_string()),
            ],
        );
        metric(
            "sgl_router_pull_held_bytes",
            "gauge",
            "Request body bytes counted against --pull-max-bytes: queued and offered requests, not committed ones.",
            &[("", bytes.to_string())],
        );
        metric(
            "sgl_router_pull_held_tokens",
            "gauge",
            "Prompt tokens counted against --pull-max-tokens: queued and offered requests, not committed ones.",
            &[("", tokens.to_string())],
        );
        metric(
            "sgl_router_pull_enqueued_total",
            "counter",
            "Requests admitted to the pull queue.",
            &[("", read(&c.enqueued).to_string())],
        );
        metric(
            "sgl_router_pull_queue_full_total",
            "counter",
            "Requests refused with 503 pull_queue_full.",
            &[("", read(&c.queue_full).to_string())],
        );
        metric(
            "sgl_router_pull_push_fallback_total",
            "counter",
            "Requests pull could not serve that --pull-push-fallback dispatched through push.",
            &[("", read(&c.push_fallback).to_string())],
        );
        metric(
            "sgl_router_pull_assignments_total",
            "counter",
            "Assignment transitions. phase=offered: claims; expired: uncommitted offers that timed out or were rejected, and may be reoffered; cancelled: committed or offered work revoked by the client or an epoch change.",
            &[
                ("{phase=\"offered\"}", read(&c.offered).to_string()),
                ("{phase=\"committed\"}", read(&c.committed).to_string()),
                ("{phase=\"completed\"}", read(&c.completed).to_string()),
                ("{phase=\"cancelled\"}", read(&c.cancelled).to_string()),
                ("{phase=\"expired\"}", read(&c.expired).to_string()),
            ],
        );
        let seconds = |v: &AtomicU64| format!("{:.6}", read(v) as f64 / 1e6);
        metric(
            "sgl_router_pull_queue_wait_seconds_sum",
            "counter",
            "Enqueue-to-commit time summed over committed requests; divide by assignments_total{phase=\"committed\"}.",
            &[("", seconds(&c.queue_wait_us))],
        );
        metric(
            "sgl_router_pull_claim_seconds_sum",
            "counter",
            "Offer-to-commit time (bind and accept round trips) summed over committed requests.",
            &[("", seconds(&c.claim_us))],
        );
        out
    }
    pub fn enqueue(
        self: &Arc<Self>,
        eligible: HashSet<String>,
        matched: HashMap<String, usize>,
        tokens: usize,
        bytes: usize,
    ) -> Result<(RequestLease, mpsc::UnboundedReceiver<Arc<Assignment>>), ApiError> {
        let mut state = self.state.lock().unwrap();
        if state.closing {
            return Err(ApiError::PullDraining);
        }
        // Checked and added under the queue lock; releases may run without it,
        // which only makes more room.
        let q = &self.quota;
        if q.requests.load(Ordering::Relaxed) >= self.limits.max_requests
            || bytes
                > self
                    .limits
                    .max_bytes
                    .saturating_sub(q.bytes.load(Ordering::Relaxed))
            || tokens
                > self
                    .limits
                    .max_tokens
                    .saturating_sub(q.tokens.load(Ordering::Relaxed))
        {
            self.counters.queue_full.fetch_add(1, Ordering::Relaxed);
            return Err(ApiError::PullQueueFull);
        }
        let id = uuid::Uuid::new_v4().to_string();
        let (claims, receiver) = mpsc::unbounded_channel();
        let expiration = CancellationToken::new();
        state.pending.insert(
            id.clone(),
            Pending {
                eligible,
                tokens,
                hold: Arc::new(QuotaHold {
                    quota: self.quota.clone(),
                    tokens,
                    bytes,
                    held: AtomicBool::new(true),
                }),
                expiration: expiration.clone(),
                claims,
                current: None,
                enqueued: Instant::now(),
                affinity_wait: AffinityWait::default(),
                matched,
                retry_after: HashMap::new(),
            },
        );
        state.fifo.push_back(id.clone());
        q.requests.fetch_add(1, Ordering::Relaxed);
        q.bytes.fetch_add(bytes, Ordering::Relaxed);
        q.tokens.fetch_add(tokens, Ordering::Relaxed);
        self.counters.enqueued.fetch_add(1, Ordering::Relaxed);
        self.changed.notify_waiters();
        Ok((
            RequestLease {
                queue: self.clone(),
                id,
                expiration,
            },
            receiver,
        ))
    }
    /// Replaces who may claim a queued request and their prefix hits, e.g.
    /// after prefill workers were replaced. A live claim keeps its worker.
    pub fn update_candidates(
        &self,
        lease: &RequestLease,
        eligible: HashSet<String>,
        matched: HashMap<String, usize>,
    ) {
        let mut state = self.state.lock().unwrap();
        if let Some(p) = state.pending.get_mut(&lease.id) {
            let age = tokio::time::Instant::now()
                .into_std()
                .saturating_duration_since(p.enqueued);
            p.affinity_wait.refresh(
                &eligible,
                &matched,
                age.min(Duration::from_millis(self.limits.affinity_max_wait_ms)),
            );
            if p.eligible == eligible && p.matched == matched {
                return;
            }
            p.eligible = eligible;
            p.matched = matched;
            self.changed.notify_waiters();
        }
    }

    pub fn requeue(&self, lease: &RequestLease) {
        self.requeue_at(lease, None);
    }

    /// Keep the FIFO position and cool down only the failed claimant. Another
    /// prefill may have a different set of compatible decode workers.
    pub fn requeue_after(&self, lease: &RequestLease, delay: Duration) {
        self.requeue_at(lease, Some(Instant::now() + delay));
    }

    pub(crate) fn requeue_at(&self, lease: &RequestLease, not_before: Option<Instant>) {
        let mut state = self.state.lock().unwrap();
        let Some(p) = state.pending.get_mut(&lease.id) else {
            return;
        };
        let Some(failed) = p.current.as_ref() else {
            return;
        };
        // Only an uncommitted attempt can return to its original FIFO position.
        let Some(reason) = failed.expiry_reason() else {
            return;
        };
        let now = Instant::now();
        p.retry_after.retain(|_, until| *until > now);
        if let Some(until) = not_before.filter(|&at| at > now) {
            p.retry_after.insert(failed.worker_url.clone(), until);
        }
        // All other retries retain the original deadline and the time
        // already spent waiting for prefix affinity.
        if reason == OfferExpiry::LeaseElapsed {
            p.affinity_wait = AffinityWait::default();
        }
        p.current = None;
        self.changed.notify_waiters();
    }

    // A new queue head cannot extend its predecessor's hold or skip its
    // backfill window. Long polls use the same boundaries as selection.
    fn hold_window(
        &self,
        enqueued: Instant,
        now: Instant,
        last_end: Option<Instant>,
        backfill_until: Option<Instant>,
    ) -> (bool, Option<Instant>) {
        let period = u128::from(self.limits.starvation_ms);
        if period == 0 {
            return (false, None);
        }
        // Ignore a staggered local hold during the agent's shared backfill.
        // An open poll must reconsider the local head when that window ends.
        if let Some(until) = backfill_until.filter(|&until| until > now) {
            return (false, Some(until));
        }
        if let Some(end) = last_end {
            if now >= end && now.duration_since(end).as_millis() < period {
                return (
                    false,
                    end.checked_add(Duration::from_millis(self.limits.starvation_ms)),
                );
            }
        }
        let window = now.saturating_duration_since(enqueued).as_millis() / period;
        let next = u64::try_from((window + 1) * period)
            .ok()
            .and_then(|ms| enqueued.checked_add(Duration::from_millis(ms)));
        let holding = window % 2 == 1;
        let boundary = match (last_end, next) {
            (Some(end), Some(next)) if holding && end > now => Some(end.min(next)),
            _ => next,
        };
        (holding, boundary)
    }

    /// FIFO position of the request this worker should claim, if any.
    ///
    /// The queue is in enqueue order, so requests past the affinity wait form
    /// its head: the first that fits is taken as is. Among younger requests,
    /// the first `AFFINITY_SCAN` that fit are compared and the longest prefix
    /// hit on this worker wins, FIFO on ties; one whose prefix another worker
    /// holds longer is left for that worker until it ages. Only the oldest
    /// feasible waiter can hold the worker during a drain window.
    fn select(
        &self,
        state: &mut QueueState,
        input: &Acquire,
        largest_grant: usize,
        now: Instant,
    ) -> Result<usize, Unclaimed> {
        let affinity_wait = Duration::from_millis(self.limits.affinity_max_wait_ms);
        let mut checked_hold = false;
        let worker = input.worker_url.as_str();
        let eligible = |p: &Pending| {
            p.current.is_none()
                && p.eligible.contains(worker)
                && p.backed_off_until(worker, now).is_none()
        };
        let mut pick: Option<(usize, usize)> = None;
        let mut compared = 0;
        let mut first_local = None;
        for (position, id) in state.fifo.iter().enumerate() {
            let Some(p) = state.pending.get_mut(id) else {
                continue;
            };
            if !eligible(p) {
                continue;
            }
            let waited = now.saturating_duration_since(p.enqueued);
            if !input.fits(p.tokens) {
                if !checked_hold && pick.is_none() && p.tokens <= largest_grant {
                    checked_hold = true;
                    let last_end = state.last_hold_end.get(worker).copied();
                    if let (true, Some(until)) =
                        self.hold_window(p.enqueued, now, last_end, input.backfill_until)
                    {
                        if last_end != Some(until) {
                            state.last_hold_end.insert(worker.to_owned(), until);
                        }
                        return Err(Unclaimed::Held(until));
                    }
                }
                continue;
            }
            if waited >= affinity_wait {
                pick.get_or_insert((position, 0));
                break;
            }
            // One left for another worker's longer prefix does not use up the
            // scan, or a run of them could hide the next request this worker fits.
            if p.prefers_other(worker, now) {
                // Before the first local candidate this request is guaranteed
                // to lose a turn, even if the poll later ends in a hold.
                if pick.is_none() {
                    p.affinity_wait
                        .defer(worker, waited, Deferral::RemotePrefix);
                }
                continue;
            }
            let mine = p.matched.get(worker).copied().unwrap_or(0);
            first_local.get_or_insert(position);
            if pick.is_none_or(|(_, best)| mine > best) {
                pick = Some((position, mine));
            }
            compared += 1;
            if compared >= AFFINITY_SCAN {
                break;
            }
        }
        let (chosen, _) = pick.ok_or(Unclaimed::Nothing)?;
        // Only a later winner needs a second pass. The overtaken range can
        // contain arbitrarily many remote hits, so avoid buffering positions.
        for id in state.fifo.range(first_local.unwrap_or(chosen)..chosen) {
            let Some(p) = state.pending.get_mut(id) else {
                continue;
            };
            if eligible(p) && input.fits(p.tokens) {
                let waited = now.saturating_duration_since(p.enqueued);
                let reason = if p.prefers_other(worker, now) {
                    Deferral::RemotePrefix
                } else {
                    Deferral::HotterRequest
                };
                p.affinity_wait.defer(worker, waited, reason);
            }
        }
        Ok(chosen)
    }

    #[cfg(test)]
    fn try_acquire(&self, input: &Acquire) -> Result<Option<Arc<Assignment>>, ApiError> {
        self.try_acquire_at(input, Instant::now())
    }

    #[cfg(test)]
    fn try_acquire_at(
        &self,
        input: &Acquire,
        now: Instant,
    ) -> Result<Option<Arc<Assignment>>, ApiError> {
        Ok(self
            .try_claim(input, &CircuitBreaker::disabled(), now, true)?
            .ok())
    }

    /// `now` is shared with [`Self::next_wake`] so both agree on which
    /// requests are still within their affinity wait or starvation hold.
    fn try_claim(
        &self,
        input: &Acquire,
        breaker: &CircuitBreaker,
        now: Instant,
        record_contact: bool,
    ) -> Result<Result<Arc<Assignment>, Unclaimed>, ApiError> {
        let mut state = self.state.lock().unwrap();
        // Bound outcome tombstones independently of live requests.
        self.evict_tombstones(&mut state, now, self.limits.max_requests.saturating_mul(5));
        Self::expire_orphans(&mut state, now);
        state.forget_idle_workers(now);
        if let Some((current, retired)) = state.epochs.get_mut(&input.worker_url) {
            if current != &input.worker_epoch {
                retired.retain(|_, at| now.saturating_duration_since(*at) < TOMBSTONE_TTL);
                let stale = || {
                    ApiError::BadRequest(
                        "stale worker epoch; restart the agent/router session".into(),
                    )
                };
                if let Some(seen) = retired.get_mut(&input.worker_epoch) {
                    // An old agent still retrying stays fenced: aging out from its
                    // retirement would let it rotate the live agent's epoch away.
                    *seen = now;
                    return Err(stale());
                }
                if retired.len() >= MAX_RETIRED_EPOCHS {
                    return Err(stale());
                }
                retired.insert(std::mem::replace(current, input.worker_epoch.clone()), now);
                // A restarted agent may have less room (smaller pool, new
                // flags). The old epoch's largest grant would let a request
                // it can no longer fit hold back the shorter ones behind it.
                state.largest_grant.remove(&input.worker_url);
                state.last_hold_end.remove(&input.worker_url);
                for a in live(&mut state.by_worker, &input.worker_url) {
                    // Losing an agent session revokes uncommitted offers so
                    // their clients can requeue. Committed work stays cancelled:
                    // an epoch change cannot prove that execution has stopped.
                    a.reject_with(OfferExpiry::Replaced);
                }
            }
        } else {
            state.epochs.insert(
                input.worker_url.clone(),
                (input.worker_epoch.clone(), HashMap::new()),
            );
        }
        // A stale epoch must neither revive a dead agent nor keep the new
        // agent's fencing history from being collected.
        // Only receiving another HTTP acquire proves contact. Rechecking a
        // long poll on queue notifications or at its deadline does not prove
        // its agent is still alive and must not extend the session lifetime.
        if record_contact {
            let was_active = state
                .last_poll
                .insert(input.worker_url.clone(), now)
                .is_some_and(|at| now.saturating_duration_since(at) < WORKER_LIVE_FOR);
            if !was_active {
                self.changed.notify_waiters();
            }
        }
        // A heartbeat shares authentication and epoch fencing with acquire but
        // cannot return an existing offer, claim a request, or block for room.
        if input.is_heartbeat() {
            return Ok(Err(Unclaimed::Nothing));
        }
        // A retried poll of a live assignment gets it back. Once terminal, a
        // retry may claim afresh: the agent reserves only after an offer, and
        // a lost offer that expired has been returned to the queue.
        let drained = state.closing && state.fifo.is_empty();
        let mine = live(&mut state.by_worker, &input.worker_url);
        if let Some(a) = mine
            .iter()
            .find(|a| a.epoch == input.worker_epoch && a.poll_id == input.poll_id)
        {
            return Ok(Ok(a.clone()));
        }
        if drained {
            return Ok(Err(Unclaimed::Drained));
        }
        // An offered probe already occupies the half-open slot. Its poll can
        // still be retried, but a new poll must wait for the breaker to admit.
        if !breaker.would_allow() {
            return Ok(Err(Unclaimed::BreakerUnavailable));
        }
        let offered = mine
            .iter()
            .filter(|a| a.state().phase == Phase::Offered)
            .count();
        if offered >= input.max_offered {
            return Ok(Err(Unclaimed::Nothing));
        }
        let largest_grant = {
            let largest = state
                .largest_grant
                .entry(input.worker_url.clone())
                .or_default();
            *largest = (*largest).max(input.max_tokens);
            *largest
        };
        let position = match self.select(&mut state, input, largest_grant, now) {
            Ok(position) => position,
            Err(unclaimed) => return Ok(Err(unclaimed)),
        };
        let id = state.fifo[position].clone();
        let p = state.pending.get_mut(&id).unwrap();
        let assignment = Arc::new(Assignment {
            id: uuid::Uuid::new_v4().to_string(),
            worker_url: input.worker_url.clone(),
            epoch: input.worker_epoch.clone(),
            poll_id: input.poll_id.clone(),
            tokens: p.tokens,
            created: now,
            expires: now + Duration::from_millis(self.limits.offer_timeout_ms),
            state: Mutex::new(AssignmentState {
                phase: Phase::Offered,
                offer: None,
                prefill_permit: None,
                offered_pair: None,
                decode_permit: None,
                outcome: None,
                orphaned_until: None,
                prefill_cancelled: false,
            }),
            changed: Notify::new(),
            queue_changed: self.changed.clone(),
            enqueued: p.enqueued,
            request: id.clone(),
            hold: p.hold.clone(),
            expiration: p.expiration.clone(),
            counters: self.counters.clone(),
            retired: self.retired.clone(),
        });
        self.counters.offered.fetch_add(1, Ordering::Relaxed);
        p.affinity_wait.stop(
            now.saturating_duration_since(p.enqueued)
                .min(Duration::from_millis(self.limits.affinity_max_wait_ms)),
        );
        p.current = Some(assignment.clone());
        let _ = p.claims.send(assignment.clone());
        state
            .assignments
            .insert(assignment.id.clone(), assignment.clone());
        state
            .by_worker
            .entry(input.worker_url.clone())
            .or_default()
            .push(assignment.clone());
        Ok(Ok(assignment))
    }
    pub async fn acquire(
        &self,
        input: &Acquire,
        breaker: &CircuitBreaker,
    ) -> Result<Polled, ApiError> {
        if input.is_heartbeat() {
            let _ = self.try_claim(input, breaker, Instant::now(), true)?;
            return Ok(Polled::Empty);
        }
        let deadline = Instant::now() + Duration::from_millis(input.wait_ms.min(MAX_POLL_MS));
        let mut record_contact = true;
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            // Register before checking the queue so a concurrent accept cannot
            // fall between observing Offered and beginning the long poll.
            changed.as_mut().enable();
            // One instant for both checks: with two, a wait ending between them
            // was "not yet" to the claim and "already over" to the wake-up, and
            // the poll slept to its deadline.
            let now = Instant::now();
            let claimed = self.try_claim(input, breaker, now, record_contact)?;
            record_contact = false;
            match claimed {
                Ok(a) => {
                    return Ok(a
                        .offer()
                        .await
                        .map_or(Polled::Retry, |o| Polled::Offer(Box::new(o))))
                }
                Err(Unclaimed::BreakerUnavailable | Unclaimed::Drained) => {
                    return Ok(Polled::Empty)
                }
                // Only fresher room can serve this worker now, and it learns
                // of that by asking its scheduler, not by waiting here.
                Err(Unclaimed::Held(until)) => return Ok(Polled::Held(until)),
                Err(Unclaimed::Nothing) => {}
            }
            // A request left for another worker's cache, or a starved one's
            // hold, starts or ends with time; no queue notification signals either.
            let wake = self
                .next_wake(input, now)
                .map_or(deadline, |at| at.min(deadline));
            if tokio::time::timeout_at(wake.into(), changed).await.is_err()
                && Instant::now() >= deadline
            {
                // Check once at the boundary: work becoming claimable at the
                // deadline should not force an additional empty poll/backoff.
                return Ok(
                    match self.try_claim(input, breaker, Instant::now(), false)? {
                        Ok(a) => a
                            .offer()
                            .await
                            .map_or(Polled::Retry, |o| Polled::Offer(Box::new(o))),
                        Err(Unclaimed::Held(until)) => Polled::Held(until),
                        Err(
                            Unclaimed::Nothing | Unclaimed::BreakerUnavailable | Unclaimed::Drained,
                        ) => Polled::Empty,
                    },
                );
            }
        }
    }

    /// When `select` may next answer differently for this worker without a
    /// queue notification: a request it skips for another worker's longer
    /// prefix hit stops waiting for that worker, or a starved request's hold
    /// starts or ends. Only future instants count; a past one made the long
    /// poll time out immediately and rescan the queue in a busy loop.
    fn next_wake(&self, input: &Acquire, now: Instant) -> Option<Instant> {
        let affinity_wait = Duration::from_millis(self.limits.affinity_max_wait_ms);
        let mut checked_hold = false;
        let worker = input.worker_url.as_str();
        let state = self.state.lock().unwrap();
        let largest_grant = state.largest_grant.get(worker).copied().unwrap_or(0);
        state
            .fifo
            .iter()
            .filter_map(|id| state.pending.get(id))
            .filter(|p| p.current.is_none() && p.eligible.contains(worker))
            .filter_map(|p| {
                if let Some(at) = p.backed_off_until(worker, now) {
                    return Some(at);
                }
                if !input.fits(p.tokens) {
                    if checked_hold || p.tokens > largest_grant {
                        return None;
                    }
                    checked_hold = true;
                    return self
                        .hold_window(
                            p.enqueued,
                            now,
                            state.last_hold_end.get(worker).copied(),
                            input.backfill_until,
                        )
                        .1;
                }
                if p.prefers_other(worker, now) {
                    p.enqueued.checked_add(affinity_wait)
                } else {
                    None
                }
            })
            .filter(|&at| at > now)
            .min()
    }
    pub(crate) fn accept_registered(
        &self,
        a: &Assignment,
        registry: &WorkerRegistry,
    ) -> &'static str {
        // Release the assignment lock before taking the registry lock. The
        // first accept checks the phase again under both locks. Replays need
        // neither a live registration nor a second breaker permit.
        let pair = a.state().offered_pair.clone();
        pair.and_then(|pair| {
            registry.with_registered_workers(&pair.workers, || self.accept(a, true))
        })
        .unwrap_or_else(|| self.accept(a, false))
    }

    /// Commits `a` and takes its request out of the FIFO: a committed request
    /// never returns to waiting, and leaving it there made every poll and
    /// scan grow with the requests in decode.
    fn accept(&self, a: &Assignment, pair_registered: bool) -> &'static str {
        let status = a.accept_if(pair_registered);
        if status == "committed" {
            let mut state = self.state.lock().unwrap();
            if let Some(position) = state.fifo.iter().position(|id| id == &a.request) {
                state.fifo.remove(position);
                // accept_if notified before taking the queue lock. A woken
                // poll may have seen the last offer still in the FIFO.
                if state.closing && state.fifo.is_empty() {
                    self.changed.notify_waiters();
                }
            }
        }
        status
    }

    pub fn assignment(&self, input: &Action) -> Result<Option<Arc<Assignment>>, ApiError> {
        let state = self.state.lock().unwrap();
        let Some(a) = state.assignments.get(&input.assignment_id) else {
            return Ok(None);
        };
        if a.epoch != input.worker_epoch
            || input
                .worker_url
                .as_ref()
                .is_some_and(|url| url.trim_end_matches('/') != a.worker_url)
        {
            return Err(ApiError::BadRequest(
                "assignment belongs to another worker epoch".into(),
            ));
        }
        Ok(Some(a.clone()))
    }
}

pub struct RequestLease {
    queue: Arc<PullQueue>,
    id: String,
    expiration: CancellationToken,
}
impl RequestLease {
    /// Only a fitting poll skipped for affinity can extend the no-claim budget.
    pub(crate) fn affinity_wait(&self) -> Option<Duration> {
        self.queue
            .state
            .lock()
            .unwrap()
            .pending
            .get(&self.id)?
            .affinity_wait
            .credit(Duration::from_millis(
                self.queue.limits.affinity_max_wait_ms,
            ))
    }

    /// The client's response ended normally. P's outcome usually arrives
    /// after D's stream ends, so its assignment stays committed for that
    /// report instead of being cancelled (and P aborting work it finished).
    pub fn finish(&self) {
        self.release(true);
    }

    pub fn expiration(&self) -> CancellationToken {
        self.expiration.clone()
    }

    /// End a request even when its client retains an unread response body.
    pub fn expire(&self) {
        self.release(false);
    }

    fn release(&self, finished: bool) {
        let mut state = self.queue.state.lock().unwrap();
        let Some(p) = state.pending.remove(&self.id) else {
            return;
        };
        if !finished {
            self.expiration.cancel();
        }
        p.hold.release();
        let mut committed = false;
        if let Some(a) = p.current {
            let mut s = a.state();
            if finished && s.phase == Phase::Committed {
                // D succeeded, so P's outcome is due shortly; a 200 stream
                // that carried an error, or a lost outcome, ends at the grace.
                let until = Instant::now() + ORPHAN_OUTCOME_GRACE;
                s.orphaned_until = Some(until);
                s.outcome = None;
                drop(s);
                // A response() already parked on `changed` must re-arm with the deadline.
                a.notify_changed();
                state.orphans.push_back((until, a.clone()));
                committed = true;
            } else {
                committed = s.phase == Phase::Committed;
                drop(s);
                a.abandon();
            }
        }
        if !committed {
            state.fifo.retain(|id| id != &self.id);
        }
        // Pollers only care about waiting requests; drained() about the last.
        if !committed || state.pending.is_empty() {
            self.queue.changed.notify_waiters();
        }
    }
}
impl Drop for RequestLease {
    fn drop(&mut self) {
        self.release(false);
    }
}

/// How long P may take to report a committed prefill once its client's
/// response ended. D finishing implies the KV arrived, so P is done or close;
/// arbitrary, well under the bootstrap timeout P would otherwise wait out.
const ORPHAN_OUTCOME_GRACE: Duration = Duration::from_secs(30);

pub fn validate_acquire(input: &Acquire) -> Result<(), ApiError> {
    if input.dp_rank != 0
        || input.max_requests != 1
        || !(1..=MAX_OFFERED_PER_WORKER).contains(&input.max_offered)
        || (input.is_heartbeat() && input.wait_ms != 0)
        || input.worker_epoch.is_empty()
        || input.worker_epoch.len() > 128
        || input.poll_id.is_empty()
        || input.poll_id.len() > 128
    {
        return Err(ApiError::BadRequest("pull requires dp_rank=0, max_requests=1, max_offered in 1..=16, zero wait_ms for a zero-token heartbeat and bounded epoch/poll IDs".into()));
    }
    Ok(())
}

pub fn validate_outcome(input: &Outcome) -> Result<(), ApiError> {
    if StatusCode::from_u16(input.status_code).is_err()
        || input.status_code < 200
        || input.body.len() > MAX_OUTCOME_BYTES
    {
        return Err(ApiError::BadRequest(
            "invalid pull outcome status or body size".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::poll;
    fn acquire(worker: &str, epoch: &str, poll: &str, max_tokens: usize) -> Acquire {
        Acquire {
            worker_url: worker.into(),
            worker_epoch: epoch.into(),
            dp_rank: 0,
            poll_id: poll.into(),
            max_tokens,
            max_work_tokens: None,
            allow_oversized_work: false,
            max_requests: 1,
            max_offered: 1,
            wait_ms: 0,
            backfill_until: None,
        }
    }

    #[tokio::test]
    async fn zero_budget_heartbeats_keep_saturated_agents_live_without_claiming() {
        let queue = PullQueue::new(PullConfig::default());
        let (_lease, mut claims) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        let mut heartbeat = acquire("p", "old", "heartbeat", 0);
        assert!(validate_acquire(&heartbeat).is_ok());
        let now = Instant::now();
        assert!(queue.try_acquire_at(&heartbeat, now).unwrap().is_none());
        assert!(claims.try_recv().is_err());
        assert!(queue.active_workers_at(now).contains("p"));
        assert!(!queue.active_workers_at(now).contains("push-only"));
        assert!(queue.active_workers_at(now + WORKER_LIVE_FOR).is_empty());

        // A saturated worker's independent heartbeat renews its membership
        // even though no normal positive-budget acquire has ever succeeded.
        heartbeat.worker_epoch = "new".into();
        let renewed = now + Duration::from_secs(40);
        assert!(queue.try_acquire_at(&heartbeat, renewed).unwrap().is_none());
        assert!(queue
            .active_workers_at(renewed + Duration::from_secs(40))
            .contains("p"));
        heartbeat.worker_epoch = "old".into();
        assert!(queue
            .try_acquire_at(&heartbeat, renewed + WORKER_LIVE_FOR)
            .is_err());
        assert!(queue
            .active_workers_at(renewed + WORKER_LIVE_FOR)
            .is_empty());

        heartbeat.worker_epoch = "new".into();
        heartbeat.wait_ms = 1;
        assert!(validate_acquire(&heartbeat).is_err());
        heartbeat.wait_ms = 0;
        assert!(matches!(
            queue
                .acquire(&heartbeat, &CircuitBreaker::disabled())
                .await
                .unwrap(),
            Polled::Empty
        ));
        assert!(claims.try_recv().is_err());
    }

    fn offer(assignment: &Assignment) -> Offer {
        Offer {
            status: "offer",
            assignment_id: assignment.id.clone(),
            request_id: "rid".into(),
            path: "/generate",
            body: serde_json::Value::Null,
            headers: HashMap::new(),
            input_tokens: assignment.tokens,
            expires_in_ms: 0,
        }
    }

    #[test]
    fn first_commit_rechecks_services_for_both_selected_groups() {
        use crate::buckets_reorg::EngineGroup;
        use crate::discovery::{ModelId, WorkerId, WorkerSpec};
        use crate::policies_reorg::power_of_two::PowerOfTwoPolicy;
        use crate::state::load_monitor::engine_reported_load::EngineReportedLoadTable;

        let policy = Arc::new(PowerOfTwoPolicy::new(EngineReportedLoadTable::new()));
        let group = |service: &str| {
            let mut group = EngineGroup::new(policy.clone());
            group.worker_services = Some([service.to_owned(), "ns/shared".into()].into());
            group
        };
        let bucket = Bucket::new(
            "selected",
            BucketGroups::Pd {
                prefill: group("ns/p"),
                decode: group("ns/d"),
            },
        );
        let registry = WorkerRegistry::default();
        let register = |name: &str, mode| {
            let id = WorkerId(name.into());
            registry
                .add(WorkerSpec {
                    id: id.clone(),
                    mode,
                    model_ids: vec![ModelId("tiny".into())],
                    services: [format!("ns/{name}")].into(),
                    url: format!("http://{name}"),
                    bootstrap_port: Some(8997),
                    ..Default::default()
                })
                .unwrap();
            registry.get(&id).unwrap()
        };
        let p = register("p", WorkerMode::Prefill);
        let d = register("d", WorkerMode::Decode);
        let queue = PullQueue::new(PullConfig::default());
        for worker in [&p, &d] {
            let (lease, _) = queue
                .enqueue([p.url.clone()].into(), HashMap::new(), 10, 10)
                .unwrap();
            let claim = |poll| {
                let a = queue
                    .try_acquire(&acquire(&p.url, "epoch", poll, 10))
                    .unwrap()
                    .unwrap();
                assert!(a.admit_pair(&p, &d, &bucket));
                a.state().offer = Some(offer(&a));
                a
            };
            let old = claim("old");
            registry.set_services(&worker.id, ["ns/other".into()].into());
            assert_eq!(queue.accept_registered(&old, &registry), "expired");
            queue.requeue(&lease);
            registry.set_services(&worker.id, ["ns/shared".into()].into());
            let next = claim("new");
            // Changing services is fine as long as this group still matches.
            registry.set_services(&worker.id, [format!("ns/{}", worker.id.0)].into());
            assert_eq!(queue.accept_registered(&next, &registry), "committed");
            registry.set_services(&worker.id, ["ns/other".into()].into());
            assert_eq!(queue.accept_registered(&next, &registry), "committed");
            registry.set_services(&worker.id, ["ns/shared".into()].into());
        }
    }

    #[test]
    fn registration_recheck_expires_only_uncommitted_work() {
        let queue = PullQueue::new(PullConfig::default());
        let (lease, _) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        let first = queue
            .try_acquire(&acquire("p", "e", "first", 10))
            .unwrap()
            .unwrap();
        first.state().offer = Some(offer(&first));
        assert_eq!(queue.accept(&first, false), "expired");
        assert_eq!(first.expiry_reason(), Some(OfferExpiry::Replaced));
        queue.requeue(&lease);
        let second = queue
            .try_acquire(&acquire("p", "e", "second", 10))
            .unwrap()
            .unwrap();
        second.state().offer = Some(offer(&second));
        assert_eq!(queue.accept(&second, true), "committed");
        assert_eq!(queue.accept(&second, false), "committed");
        assert!(!queue.state.lock().unwrap().fifo.contains(&lease.id));
    }

    #[tokio::test]
    async fn waiting_long_polls_do_not_renew_agent_presence_without_another_request() {
        let queue = PullQueue::new(PullConfig::default());
        let mut input = acquire("p", "e", "poll", 100);
        input.wait_ms = 30_000;
        let breaker = CircuitBreaker::disabled();
        let pending = queue.acquire(&input, &breaker);
        tokio::pin!(pending);
        assert!(poll!(pending.as_mut()).is_pending());
        let received = queue.state.lock().unwrap().last_poll["p"];

        // A queue notification rechecks the outstanding poll, even if its
        // agent has disappeared. That server-side work is not a heartbeat.
        queue.changed.notify_waiters();
        assert!(poll!(pending.as_mut()).is_pending());
        assert_eq!(queue.state.lock().unwrap().last_poll["p"], received);
        assert!(queue
            .active_workers_at(received + WORKER_LIVE_FOR)
            .is_empty());

        // Retrying the HTTP acquire, including with the same poll ID, is real
        // contact and should renew presence without creating a second offer.
        let retry = queue.acquire(&input, &breaker);
        tokio::pin!(retry);
        assert!(poll!(retry.as_mut()).is_pending());
        assert!(queue
            .active_workers_at(received + WORKER_LIVE_FOR)
            .contains("p"));
    }

    #[test]
    fn queued_requests_respect_bytes_tokens_and_reclaim_on_cancellation() {
        let queue = PullQueue::new(PullConfig {
            max_requests: 10,
            max_bytes: 100,
            max_tokens: 20,
            ..Default::default()
        });
        let (first, _) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 60)
            .unwrap();
        assert!(queue
            .enqueue(HashSet::new(), HashMap::new(), 1, 41)
            .is_err());
        assert!(queue
            .enqueue(HashSet::new(), HashMap::new(), 11, 1)
            .is_err());
        drop(first);
        assert!(queue
            .enqueue(HashSet::new(), HashMap::new(), 20, 100)
            .is_ok());
    }
    #[test]
    fn claimant_is_pinned_and_another_poll_cannot_steal_an_offer() {
        let queue = PullQueue::new(PullConfig::default());
        let (_lease, _) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        assert!(queue
            .try_acquire(&acquire("q", "e", "1", 10))
            .unwrap()
            .is_none());
        assert!(queue
            .try_acquire(&acquire("p", "e", "1", 9))
            .unwrap()
            .is_none());
        let a = queue
            .try_acquire(&acquire("p", "e", "1", 10))
            .unwrap()
            .unwrap();
        assert!(Arc::ptr_eq(
            &a,
            &queue
                .try_acquire(&acquire("p", "e", "1", 10))
                .unwrap()
                .unwrap()
        ));
        assert!(queue
            .try_acquire(&acquire("p", "e", "2", 10))
            .unwrap()
            .is_none());
    }
    #[test]
    fn epoch_rotation_requeues_unpublished_work_after_decode_rejection() {
        let queue = PullQueue::new(PullConfig::default());
        let (lease, mut claims) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        let a = queue
            .try_acquire(&acquire("p", "old", "1", 10))
            .unwrap()
            .unwrap();
        queue.try_acquire(&acquire("p", "new", "2", 10)).unwrap();
        assert_eq!(a.accept(), "expired");
        assert!(queue.try_acquire(&acquire("p", "old", "3", 10)).is_err());
        // Rotation can happen during D selection, before an offer is published.
        // A subsequent D rejection must still permit clearing Pending.current.
        assert_eq!(a.reject(), "expired");
        assert_eq!(a.expiry_reason(), Some(OfferExpiry::Replaced));
        queue.requeue(&lease);
        let retried = queue
            .try_acquire(&acquire("p", "new", "4", 10))
            .unwrap()
            .expect("uncommitted work must remain claimable after rotation");
        assert_ne!(retried.id, a.id);
        assert_eq!(claims.try_recv().unwrap().id, a.id);
        assert_eq!(claims.try_recv().unwrap().id, retried.id);
        assert!(claims.try_recv().is_err());
    }

    #[tokio::test]
    async fn epoch_rotation_cancels_committed_work_without_requeue() {
        let queue = PullQueue::new(PullConfig::default());
        let (lease, _) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        let a = queue
            .try_acquire(&acquire("p", "old", "1", 10))
            .unwrap()
            .unwrap();
        let body = Bytes::from_static(b"{}");
        let headers = HeaderMap::new();
        let publish = a.publish_and_wait("rid", "/generate", &body, &headers);
        tokio::pin!(publish);
        assert!(poll!(publish.as_mut()).is_pending());
        assert_eq!(a.accept(), "committed");

        assert!(queue
            .try_acquire(&acquire("p", "new", "2", 10))
            .unwrap()
            .is_none());
        assert_eq!(a.status(), "cancelled");
        // Losing the prefill after commit is a prefill failure: counting it as a
        // client cancellation hid P crashes behind the cancelled metric.
        assert!(matches!(
            a.response().await,
            Err(ApiError::PrefillFailed { status: None })
        ));
        assert_eq!(a.accept(), "cancelled");
        assert_eq!(a.reject(), "cancelled");
        queue.requeue(&lease);
        assert!(queue
            .try_acquire(&acquire("p", "new", "3", 10))
            .unwrap()
            .is_none());
    }
    #[tokio::test]
    async fn a_router_side_cancellation_stays_a_cancellation() {
        let queue = PullQueue::new(PullConfig::default());
        let (lease, _) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        let a = queue
            .try_acquire(&acquire("p", "e", "1", 10))
            .unwrap()
            .unwrap();
        a.state().phase = Phase::Committed;
        // The client left before P reported.
        drop(lease);
        assert!(matches!(
            a.response().await,
            Err(ApiError::PullAssignmentCancelled)
        ));
    }

    #[test]
    fn stale_actions_cannot_commit_another_workers_assignment() {
        let queue = PullQueue::new(PullConfig::default());
        let (_lease, _) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        let a = queue
            .try_acquire(&acquire("p", "e", "1", 10))
            .unwrap()
            .unwrap();
        assert!(queue
            .assignment(&Action {
                assignment_id: a.id.clone(),
                worker_epoch: "other".into(),
                worker_url: None
            })
            .is_err());
        assert!(queue
            .assignment(&Action {
                assignment_id: a.id.clone(),
                worker_epoch: "e".into(),
                worker_url: Some("q".into())
            })
            .is_err());
        assert_eq!(a.status(), "offered");
    }

    #[tokio::test]
    async fn client_cancellation_compacts_a_completed_but_unread_outcome() {
        let queue = PullQueue::new(PullConfig::default());
        let (lease, _) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        let assignment = queue
            .try_acquire(&acquire("p", "e", "1", 10))
            .unwrap()
            .unwrap();
        assignment.state().phase = Phase::Committed;
        assert_eq!(
            assignment.outcome(200, "x".repeat(1024 * 1024)),
            "completed"
        );
        drop(lease);
        // Keep the result for the background task, without retaining the large
        // body. Duplicate reports cannot replace the first result.
        assert_eq!(assignment.status(), "completed");
        assert_eq!(assignment.state().outcome, Some((200, String::new())));
        assert_eq!(assignment.outcome(200, "retry".into()), "completed");
        let response = assignment.response().await.unwrap();
        assert_eq!(response.status(), 200);
        assert!(axum::body::to_bytes(response.into_body(), 0)
            .await
            .unwrap()
            .is_empty());
        assert!(assignment.state().outcome.is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn accepting_one_offer_wakes_the_next_acquire_without_new_arrivals() {
        let queue = PullQueue::new(PullConfig::default());
        let (_first, mut first_claims) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        let (_second, mut second_claims) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        let first = queue
            .try_acquire(&acquire("p", "e", "first", 10))
            .unwrap()
            .unwrap();
        assert_eq!(first_claims.recv().await.unwrap().id, first.id);
        let body = Bytes::from_static(b"{}");
        let headers = HeaderMap::new();
        let publish_first = first.publish_and_wait("rid-first", "/generate", &body, &headers);
        tokio::pin!(publish_first);
        assert!(poll!(publish_first.as_mut()).is_pending());

        let mut input = acquire("p", "e", "second", 10);
        input.wait_ms = 10_000;
        let breaker = CircuitBreaker::disabled();
        let waiting = queue.acquire(&input, &breaker);
        tokio::pin!(waiting);
        assert!(poll!(waiting.as_mut()).is_pending());
        assert!(second_claims.try_recv().is_err());
        assert_eq!(first.accept(), "committed");

        // The next poll must claim B at the same instant, without advancing the
        // long-poll timer, adding requests, or changing D's state.
        assert!(poll!(waiting.as_mut()).is_pending());
        let second = second_claims
            .try_recv()
            .expect("accept must wake the queue");
        let publish_second = second.publish_and_wait("rid-second", "/generate", &body, &headers);
        tokio::pin!(publish_second);
        assert!(poll!(publish_second.as_mut()).is_pending());
        let offer = match poll!(waiting.as_mut()) {
            std::task::Poll::Ready(Ok(Polled::Offer(offer))) => offer,
            _ => panic!("second offer should be immediately available"),
        };
        assert_eq!(offer.request_id, "rid-second");
    }

    #[test]
    fn local_cache_winner_credits_only_the_older_fitting_candidates() {
        let queue = PullQueue::new(PullConfig {
            affinity_max_wait_ms: 60_000,
            ..Default::default()
        });
        let enqueue = |tokens, hit| {
            queue
                .enqueue(
                    HashSet::from(["p".into()]),
                    HashMap::from([("p".into(), hit)]),
                    tokens,
                    10,
                )
                .unwrap()
                .0
        };
        let first = enqueue(10, 4);
        let second = enqueue(10, 2);
        let large = enqueue(100, 8);
        let hot = enqueue(10, 9);
        let younger = enqueue(10, 1);
        let start = queue.state.lock().unwrap().pending[&first.id].enqueued;
        let winner = queue
            .try_acquire_at(&acquire("p", "e", "1", 10), start + Duration::from_secs(2))
            .unwrap()
            .unwrap();
        assert_eq!(winner.request, hot.id);
        assert_eq!(first.affinity_wait(), Some(Duration::from_secs(58)));
        assert!(second.affinity_wait().is_some());
        assert_eq!(large.affinity_wait(), None);
        assert_eq!(hot.affinity_wait(), None);
        assert_eq!(younger.affinity_wait(), None);
    }

    #[tokio::test(start_paused = true)]
    async fn local_overtaking_credit_survives_an_unchanged_fleet_refresh() {
        let queue = PullQueue::new(PullConfig {
            affinity_max_wait_ms: 60_000,
            ..Default::default()
        });
        let eligible = HashSet::from(["p".into()]);
        let (cold, _) = queue
            .enqueue(eligible.clone(), HashMap::new(), 10, 10)
            .unwrap();
        let (hot, _) = queue
            .enqueue(eligible.clone(), HashMap::from([("p".into(), 8)]), 10, 10)
            .unwrap();
        let start = queue.state.lock().unwrap().pending[&cold.id].enqueued;
        let picked = queue
            .try_acquire_at(&acquire("p", "e", "1", 10), start + Duration::from_secs(2))
            .unwrap()
            .unwrap();
        assert_eq!(picked.request, hot.id);
        tokio::time::advance(Duration::from_secs(7)).await;
        queue.update_candidates(&cold, eligible, HashMap::new());
        assert_eq!(cold.affinity_wait(), Some(Duration::from_secs(58)));
        queue.update_candidates(&cold, HashSet::new(), HashMap::new());
        let elapsed = cold.affinity_wait().unwrap().as_secs_f64();
        assert!((4.9..=5.1).contains(&elapsed));
    }

    #[test]
    fn remote_hits_only_get_affinity_credit_when_overtaken() {
        let queue = PullQueue::new(PullConfig {
            affinity_max_wait_ms: 60_000,
            ..Default::default()
        });
        let enqueue = |worker: &str, hit| {
            queue
                .enqueue(
                    HashSet::from(["p".into(), "q".into()]),
                    HashMap::from([(worker.to_owned(), hit)]),
                    10,
                    10,
                )
                .unwrap()
                .0
        };
        let first = enqueue("p", 1);
        let second = enqueue("p", 1);
        let remote: Vec<_> = (0..=AFFINITY_SCAN).map(|_| enqueue("q", 8)).collect();
        let winner = queue
            .try_acquire(&acquire("p", "e", "first", 10))
            .unwrap()
            .unwrap();
        assert_eq!(winner.request, first.id);
        assert!(remote.iter().all(|r| r.affinity_wait().is_none()));
        drop(first);

        // A better local hit behind the remote run overtakes all of it.
        let hot = enqueue("p", 9);
        let tail = enqueue("q", 8);
        let winner = queue
            .try_acquire(&acquire("p", "e", "second", 10))
            .unwrap()
            .unwrap();
        assert_eq!(winner.request, hot.id);
        assert!(second.affinity_wait().is_some());
        assert!(remote.iter().all(|r| r.affinity_wait().is_some()));
        assert_eq!(tail.affinity_wait(), None);
    }

    #[test]
    fn affinity_credit_counts_overlapping_skips_once_and_excludes_gaps() {
        let mut wait = AffinityWait::default();
        let seconds = Duration::from_secs;
        let candidates = HashSet::from(["a".into(), "cached".into()]);
        let hits = HashMap::from([("cached".into(), 8)]);
        wait.defer("a", seconds(1), Deferral::RemotePrefix);
        wait.defer("b", seconds(2), Deferral::RemotePrefix);
        // b disappears, but a is still deferring to the same cached worker.
        wait.refresh(&candidates, &hits, seconds(3));
        wait.refresh(&candidates, &hits, seconds(4));
        wait.refresh(&HashSet::new(), &HashMap::new(), seconds(6));
        assert_eq!(wait.credit(seconds(60)), Some(seconds(5)));
        // A cache reappearing does not start another interval without a poll.
        wait.refresh(&candidates, &hits, seconds(8));
        wait.defer("a", seconds(10), Deferral::RemotePrefix);
        wait.refresh(&candidates, &HashMap::new(), seconds(12));
        assert_eq!(wait.credit(seconds(60)), Some(seconds(7)));
    }

    #[test]
    fn affinity_credit_requires_a_fitting_poll_and_does_not_accumulate() {
        let queue = PullQueue::new(PullConfig {
            affinity_max_wait_ms: 60_000,
            ..Default::default()
        });
        let (lease, _claims) = queue
            .enqueue(
                HashSet::from(["p".into(), "q".into()]),
                HashMap::from([("q".into(), 8)]),
                10,
                10,
            )
            .unwrap();
        let start = queue.state.lock().unwrap().pending[&lease.id].enqueued;
        let at = |seconds| start + Duration::from_secs(seconds);
        assert!(queue
            .try_acquire_at(&acquire("p", "e", "1", 5), at(1))
            .unwrap()
            .is_none());
        assert_eq!(lease.affinity_wait(), None);
        for seconds in [2, 31, 59] {
            assert!(queue
                .try_acquire_at(&acquire("p", "e", "2", 10), at(seconds))
                .unwrap()
                .is_none());
            assert_eq!(lease.affinity_wait(), Some(Duration::from_secs(58)));
        }
        let a = queue
            .try_acquire_at(&acquire("p", "e", "3", 10), at(60))
            .unwrap()
            .unwrap();
        a.reject();
        queue.requeue(&lease);
        assert_eq!(lease.affinity_wait(), Some(Duration::from_secs(58)));
        // A slow admission can run out of time before publishing an offer.
        let next = queue
            .try_acquire_at(&acquire("p", "e", "4", 10), at(61))
            .unwrap()
            .unwrap();
        next.expire_offer_locked(&mut next.state(), next.expires);
        assert_eq!(next.expiry_reason(), Some(OfferExpiry::Rejected));
        queue.requeue(&lease);
        assert_eq!(lease.affinity_wait(), Some(Duration::from_secs(58)));
        // Only a new budget following a real lease timeout discards credit.
        let published = queue
            .try_acquire_at(&acquire("p", "e", "5", 10), at(62))
            .unwrap()
            .unwrap();
        published.state().offer = Some(offer(&published));
        published.expire_offer_locked(&mut published.state(), published.expires);
        assert_eq!(published.expiry_reason(), Some(OfferExpiry::LeaseElapsed));
        queue.requeue(&lease);
        assert_eq!(lease.affinity_wait(), None);
    }

    #[test]
    fn claims_prefer_own_prefix_and_leave_other_owners_prefix_until_it_ages() {
        let both = || HashSet::from(["p".to_string(), "q".to_string()]);
        let queue = PullQueue::new(PullConfig {
            affinity_max_wait_ms: 60_000,
            ..Default::default()
        });
        let (_a, mut a_claims) = queue
            .enqueue(both(), HashMap::from([("q".to_string(), 8)]), 10, 10)
            .unwrap();
        let (_b, mut b_claims) = queue.enqueue(both(), HashMap::new(), 10, 10).unwrap();
        let (_c, mut c_claims) = queue
            .enqueue(both(), HashMap::from([("p".to_string(), 6)]), 10, 10)
            .unwrap();
        let mut input = acquire("p", "e", "1", 10);
        input.max_offered = 3;
        // C hits p's cache, so it goes before the older B; A is q's prefix.
        let first = queue.try_acquire(&input).unwrap().unwrap();
        assert_eq!(c_claims.try_recv().unwrap().id, first.id);
        input.poll_id = "2".into();
        let second = queue.try_acquire(&input).unwrap().unwrap();
        assert_eq!(b_claims.try_recv().unwrap().id, second.id);
        input.poll_id = "3".into();
        assert!(queue.try_acquire(&input).unwrap().is_none());
        let for_q = queue
            .try_acquire(&acquire("q", "e", "1", 10))
            .unwrap()
            .unwrap();
        assert_eq!(a_claims.try_recv().unwrap().id, for_q.id);

        // Once aged, the owner's claim no longer wins: plain FIFO.
        let queue = PullQueue::new(PullConfig {
            affinity_max_wait_ms: 0,
            ..Default::default()
        });
        let (_a, mut a_claims) = queue
            .enqueue(both(), HashMap::from([("q".to_string(), 8)]), 10, 10)
            .unwrap();
        let (_c, _) = queue
            .enqueue(both(), HashMap::from([("p".to_string(), 6)]), 10, 10)
            .unwrap();
        let aged = queue
            .try_acquire(&acquire("p", "e", "1", 10))
            .unwrap()
            .unwrap();
        assert_eq!(a_claims.try_recv().unwrap().id, aged.id);
    }

    #[tokio::test]
    async fn long_poll_claims_when_another_workers_affinity_wait_ends() {
        // The request is q's prefix; p must get it once the 50 ms wait ends,
        // not when its own 5 s long poll does.
        let queue = PullQueue::new(PullConfig {
            affinity_max_wait_ms: 50,
            ..Default::default()
        });
        let both = HashSet::from(["p".to_string(), "q".to_string()]);
        let (_lease, _claims) = queue
            .enqueue(both, HashMap::from([("q".to_string(), 8)]), 10, 10)
            .unwrap();
        let mut input = acquire("p", "e", "1", 10);
        input.wait_ms = 5_000;
        let started = Instant::now();
        let claimed = tokio::time::timeout(Duration::from_secs(2), async {
            // acquire() also waits for D to publish; observe the claim itself.
            let breaker = CircuitBreaker::disabled();
            let waiting = queue.acquire(&input, &breaker);
            tokio::pin!(waiting);
            loop {
                tokio::select! {
                    _ = &mut waiting => unreachable!("no offer is ever published"),
                    _ = tokio::time::sleep(Duration::from_millis(10)) => {
                        let state = queue.state.lock().unwrap();
                        if state.pending.values().any(|p| p.current.is_some()) {
                            return;
                        }
                    }
                }
            }
        })
        .await;
        assert!(
            claimed.is_ok(),
            "the claim waited for the long-poll deadline"
        );
        assert!(started.elapsed() >= Duration::from_millis(50));
    }

    #[test]
    fn affinity_wakeups_ignore_waits_that_already_ended() {
        // A request past its wait yet unclaimable (held by starvation or
        // max_offered) once produced a past instant, so every long poll woke
        // at once and rescanned the queue until its deadline.
        let both = || HashSet::from(["p".to_string(), "q".to_string()]);
        let q_prefix = || HashMap::from([("q".to_string(), 8)]);
        let ended = PullQueue::new(PullConfig {
            affinity_max_wait_ms: 0,
            ..Default::default()
        });
        let (_ended, _) = ended.enqueue(both(), q_prefix(), 10, 10).unwrap();
        assert!(ended
            .next_wake(&acquire("p", "e", "1", 10), Instant::now())
            .is_none());
        let pending = PullQueue::new(PullConfig {
            affinity_max_wait_ms: 60_000,
            ..Default::default()
        });
        let (_pending, _) = pending.enqueue(both(), q_prefix(), 10, 10).unwrap();
        let now = Instant::now();
        assert!(pending
            .next_wake(&acquire("p", "e", "1", 10), now)
            .is_some_and(|at| at > now));
    }

    #[test]
    fn a_claim_that_skips_for_affinity_always_gets_a_wakeup() {
        // Judged at two instants, a wait ending between them was skipped by the
        // claim and dropped by the wake-up, so the poll slept to its deadline.
        let queue = PullQueue::new(PullConfig {
            affinity_max_wait_ms: 50,
            ..Default::default()
        });
        let both = HashSet::from(["p".to_string(), "q".to_string()]);
        let (_lease, _) = queue
            .enqueue(both, HashMap::from([("q".to_string(), 8)]), 10, 10)
            .unwrap();
        let input = acquire("p", "e", "1", 10);
        let start = queue
            .state
            .lock()
            .unwrap()
            .pending
            .values()
            .next()
            .unwrap()
            .enqueued;
        for offset_ms in [0, 25, 49] {
            let now = start + Duration::from_millis(offset_ms);
            assert!(queue.try_acquire_at(&input, now).unwrap().is_none());
            assert!(
                queue.next_wake(&input, now).is_some_and(|at| at > now),
                "skipped at +{offset_ms}ms without a wake-up"
            );
        }
        let aged = start + Duration::from_millis(60);
        assert!(queue.try_acquire_at(&input, aged).unwrap().is_some());
    }

    #[test]
    fn shared_backfill_overrides_local_hold_only_until_its_deadline() {
        let queue = PullQueue::new(PullConfig::default());
        queue.try_acquire(&acquire("p", "e", "idle", 100)).unwrap();
        let enqueue = |tokens| {
            queue
                .enqueue(HashSet::from(["p".into()]), HashMap::new(), tokens, 10)
                .unwrap()
                .0
        };
        let head = enqueue(80);
        let start = queue.state.lock().unwrap().pending[&head.id].enqueued;
        let at = |s| start + Duration::from_secs(s);
        let mut poll = acquire("p", "e", "busy", 20);
        poll.backfill_until = Some(at(8));
        // The local hold is [5, 10). Even without arrivals an open poll must
        // wake at 8 and restore the hold for the last two seconds.
        assert_eq!(queue.next_wake(&poll, at(6)), Some(at(8)));
        let short = enqueue(10);
        let picked = queue.try_acquire_at(&poll, at(7)).unwrap().unwrap();
        assert_eq!(picked.request, short.id);
        picked.reject();
        let _next = enqueue(10);
        assert!(matches!(
            queue.try_claim(&poll, &CircuitBreaker::disabled(), at(8), true),
            Ok(Err(Unclaimed::Held(until))) if until == at(10)
        ));
    }

    #[test]
    fn changing_starved_head_preserves_worker_backfill_window() {
        let queue = PullQueue::new(PullConfig::default());
        queue.try_acquire(&acquire("p", "e", "0", 100)).unwrap();
        let enqueue = |tokens| {
            queue
                .enqueue(HashSet::from(["p".into()]), HashMap::new(), tokens, 10)
                .unwrap()
                .0
        };
        let first = enqueue(80);
        let second = enqueue(80);
        let short = enqueue(10);
        let start = queue.state.lock().unwrap().pending[&first.id].enqueued;
        let at = |s| start + Duration::from_secs(s);
        {
            let mut state = queue.state.lock().unwrap();
            state.pending.get_mut(&second.id).unwrap().enqueued = at(4);
            state.pending.get_mut(&short.id).unwrap().enqueued = at(28);
        }
        let small = acquire("p", "e", "1", 20);
        let breaker = CircuitBreaker::disabled();
        let held_until = |time| match queue.try_claim(&small, &breaker, at(time), true) {
            Ok(Err(Unclaimed::Held(until))) => until,
            _ => panic!("expected a hold at t={time}"),
        };
        assert_eq!(held_until(28), at(30));
        // The first client leaves during a hold. Its successor would hold
        // until t=34 if it could restart the worker's clock.
        drop(first);
        assert_eq!(held_until(29), at(30));
        assert_eq!(queue.next_wake(&small, at(30)), Some(at(35)));
        let winner = queue.try_acquire_at(&small, at(30)).unwrap().unwrap();
        assert_eq!(winner.request, short.id);
    }

    #[test]
    fn starved_long_request_holds_back_younger_ones_for_a_bounded_time() {
        // Holding back without a bound could stall the whole queue: other
        // routers and push traffic keep taking the room this one waits for.
        let queue = PullQueue::new(PullConfig {
            starvation_ms: 1000,
            ..Default::default()
        });
        // p has reported room for 100 tokens before.
        assert!(queue
            .try_acquire(&acquire("p", "e", "0", 100))
            .unwrap()
            .is_none());
        let (_long, _) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 80, 10)
            .unwrap();
        let (_short, mut short_claims) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        let start = queue
            .state
            .lock()
            .unwrap()
            .pending
            .values()
            .map(|p| p.enqueued)
            .min()
            .unwrap();
        let at = |ms| start + Duration::from_millis(ms);
        // Within one starvation period of starving, the short request waits.
        assert!(queue
            .try_acquire_at(&acquire("p", "e", "1", 20), at(1500))
            .unwrap()
            .is_none());
        assert!(short_claims.try_recv().is_err());
        // After it, the hold lapses and the short request is served.
        let short = queue
            .try_acquire_at(&acquire("p", "e", "2", 20), at(2500))
            .unwrap()
            .expect("the hold must end after one starvation period");
        assert_eq!(short_claims.try_recv().unwrap().id, short.id);

        // A long request that missed its first window gets another chance.
        let (_next, mut claims) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        short.reject();
        let small = acquire("p", "e", "3", 20);
        assert_eq!(queue.next_wake(&small, at(2500)), Some(at(3000)));
        assert!(queue.try_acquire_at(&small, at(3500)).unwrap().is_none());
        assert!(claims.try_recv().is_err());
        let big = queue
            .try_acquire_at(&acquire("p", "e", "4", 100), at(3600))
            .unwrap()
            .unwrap();
        assert_eq!(big.tokens, 80);

        // Longer than any grant this worker ever reported: it never holds p.
        let queue = PullQueue::new(PullConfig {
            starvation_ms: 1000,
            ..Default::default()
        });
        let (_huge, _) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 500, 10)
            .unwrap();
        let (_short, mut short_claims) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        let short = queue
            .try_acquire_at(
                &acquire("p", "e", "1", 20),
                Instant::now() + Duration::from_millis(1500),
            )
            .unwrap()
            .unwrap();
        assert_eq!(short_claims.try_recv().unwrap().id, short.id);
    }

    #[test]
    fn committed_requests_leave_the_queue_quota() {
        // --pull-max-* counted decode too, so long decodes 503'd new requests.
        let queue = PullQueue::new(PullConfig {
            max_requests: 1,
            ..Default::default()
        });
        let (_held, _) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        assert!(matches!(
            queue.enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10),
            Err(ApiError::PullQueueFull)
        ));
        let a = queue
            .try_acquire(&acquire("p", "e", "1", 10))
            .unwrap()
            .unwrap();
        // Offered is still queue work; committed is decode work.
        assert!(queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .is_err());
        a.state().offer = Some(Offer {
            status: "offer",
            assignment_id: a.id.clone(),
            request_id: "rid".into(),
            path: "/generate",
            body: serde_json::Value::Null,
            headers: HashMap::new(),
            input_tokens: 10,
            expires_in_ms: 0,
        });
        assert_eq!(a.accept(), "committed");
        assert!(queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .is_ok());
    }

    #[test]
    fn an_orphaned_committed_assignment_keeps_only_a_compact_outcome() {
        // With the client gone, a lost outcome left the assignment committed
        // forever (never a tombstone), and a late one stored an unread body.
        let queue = PullQueue::new(PullConfig::default());
        let (lease, _) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        let a = queue
            .try_acquire(&acquire("p", "e", "1", 10))
            .unwrap()
            .unwrap();
        a.state().phase = Phase::Committed;
        lease.finish();
        drop(lease);
        assert_eq!(a.outcome(500, "x".repeat(1 << 20)), "completed");
        assert_eq!(a.state().outcome, Some((500, String::new())));

        let (lease, _) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        let b = queue
            .try_acquire(&acquire("p", "e", "2", 10))
            .unwrap()
            .unwrap();
        b.state().phase = Phase::Committed;
        lease.finish();
        drop(lease);
        assert_eq!(b.status(), "committed");
        b.state().orphaned_until = Some(Instant::now());
        assert_eq!(b.status(), "cancelled");
        assert!(queue
            .retired
            .lock()
            .unwrap()
            .iter()
            .any(|(_, id)| id == &b.id));
    }

    #[test]
    fn committed_work_in_flight_does_not_stop_offers() {
        // The tombstone cap (5 x max_requests) counted live assignments, so
        // enough committed work in flight stopped every offer router-wide.
        let queue = PullQueue::new(PullConfig {
            max_requests: 1,
            ..Default::default()
        });
        let mut leases = Vec::new();
        for i in 0..7 {
            let (lease, _) = queue
                .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
                .unwrap();
            let a = queue
                .try_acquire(&acquire("p", "e", &format!("{i}"), 10))
                .unwrap()
                .expect("committed work must not use up the tombstone cap");
            a.state().offer = Some(Offer {
                status: "offer",
                assignment_id: a.id.clone(),
                request_id: "rid".into(),
                path: "/generate",
                body: serde_json::Value::Null,
                headers: HashMap::new(),
                input_tokens: 10,
                expires_in_ms: 0,
            });
            assert_eq!(queue.accept(&a, true), "committed");
            leases.push(lease);
        }
    }

    #[test]
    fn an_overdue_orphan_is_cancelled_by_any_workers_poll() {
        // Expiry ran only when something read the assignment's status, which
        // a departed claimant never does again.
        let queue = PullQueue::new(PullConfig::default());
        let (lease, _) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        let a = queue
            .try_acquire(&acquire("p", "e", "1", 10))
            .unwrap()
            .unwrap();
        a.state().phase = Phase::Committed;
        lease.finish();
        drop(lease);
        let later = Instant::now() + ORPHAN_OUTCOME_GRACE + Duration::from_secs(1);
        assert!(queue
            .try_acquire_at(&acquire("q", "e", "1", 10), later)
            .unwrap()
            .is_none());
        assert!(queue
            .retired
            .lock()
            .unwrap()
            .iter()
            .any(|(_, id)| id == &a.id));
        assert!(queue.state.lock().unwrap().orphans.is_empty());
    }

    #[tokio::test]
    async fn a_held_poll_returns_at_once_for_fresher_room() {
        // A held worker's long poll waited out wait_ms with the grant it began
        // with, so room freed meanwhile was not seen for up to 10 s.
        let queue = PullQueue::new(PullConfig {
            starvation_ms: 300,
            ..Default::default()
        });
        assert!(queue
            .try_acquire(&acquire("p", "e", "0", 100))
            .unwrap()
            .is_none());
        let (_long, _) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 80, 10)
            .unwrap();
        tokio::time::sleep(Duration::from_millis(350)).await;
        let mut input = acquire("p", "e", "1", 20);
        input.wait_ms = 10_000;
        let polled = tokio::time::timeout(
            Duration::from_millis(200),
            queue.acquire(&input, &CircuitBreaker::disabled()),
        )
        .await
        .expect("a held poll must not wait out wait_ms")
        .unwrap();
        assert!(matches!(polled, Polled::Held(_)));
    }

    #[test]
    fn a_starvation_hold_wakes_its_poll_when_it_ends() {
        // The hold ended with time, which no queue notification signals, so
        // the poll slept to its deadline at low traffic.
        let queue = PullQueue::new(PullConfig {
            starvation_ms: 1000,
            ..Default::default()
        });
        assert!(queue
            .try_acquire(&acquire("p", "e", "0", 100))
            .unwrap()
            .is_none());
        let (_long, _) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 80, 10)
            .unwrap();
        let enqueued = queue
            .state
            .lock()
            .unwrap()
            .pending
            .values()
            .next()
            .unwrap()
            .enqueued;
        assert_eq!(
            queue.next_wake(
                &acquire("p", "e", "1", 20),
                enqueued + Duration::from_millis(1500)
            ),
            Some(enqueued + Duration::from_millis(2000))
        );
    }

    #[test]
    fn a_committed_request_leaves_the_fifo() {
        // Requests in decode stayed in the FIFO, so every poll's scan grew
        // with decode concurrency.
        let queue = PullQueue::new(PullConfig::default());
        let (_lease, _) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        let a = queue
            .try_acquire(&acquire("p", "e", "1", 10))
            .unwrap()
            .unwrap();
        a.state().offer = Some(Offer {
            status: "offer",
            assignment_id: a.id.clone(),
            request_id: "rid".into(),
            path: "/generate",
            body: serde_json::Value::Null,
            headers: HashMap::new(),
            input_tokens: 10,
            expires_in_ms: 0,
        });
        assert_eq!(queue.accept(&a, true), "committed");
        assert!(queue.state.lock().unwrap().fifo.is_empty());
    }

    #[test]
    fn a_finished_response_does_not_cancel_its_committed_prefill() {
        // D's stream ends before P reports; dropping the lease then cancelled
        // the assignment, and P aborted work it had finished and reported 499.
        let queue = PullQueue::new(PullConfig::default());
        let (lease, _) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        let a = queue
            .try_acquire(&acquire("p", "e", "1", 10))
            .unwrap()
            .unwrap();
        a.state().phase = Phase::Committed;
        lease.finish();
        drop(lease);
        assert_eq!(a.status(), "committed");
        assert_eq!(a.outcome(200, "{}".into()), "completed");

        // A client that went away still cancels.
        let (lease, _) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        let b = queue
            .try_acquire(&acquire("p", "e", "2", 10))
            .unwrap()
            .unwrap();
        b.state().phase = Phase::Committed;
        drop(lease);
        assert_eq!(b.status(), "cancelled");
    }

    #[test]
    fn tombstones_are_evicted_oldest_first_without_touching_live_work() {
        // Eviction scanned every assignment under the queue lock on each poll.
        // It now follows terminal order, and a live assignment is never evicted.
        let queue = PullQueue::new(PullConfig {
            max_requests: 1,
            ..Default::default()
        });
        let (lease, _) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        let mut ids = Vec::new();
        for i in 0..7 {
            let a = queue
                .try_acquire(&acquire("p", "e", &format!("{i}"), 10))
                .unwrap()
                .unwrap();
            ids.push(a.id.clone());
            a.reject();
            queue.requeue(&lease);
        }
        let live = queue
            .try_acquire(&acquire("p", "e", "live", 10))
            .unwrap()
            .unwrap();
        let state = queue.state.lock().unwrap();
        // Cap is 5: the two oldest tombstones went, the newest stayed.
        assert!(state.assignments.len() <= 5);
        assert!(!state.assignments.contains_key(&ids[0]));
        assert!(!state.assignments.contains_key(&ids[1]));
        assert!(state.assignments.contains_key(&ids[6]));
        assert!(state.assignments.contains_key(&live.id));
        assert_eq!(state.by_worker["p"].len(), 1);
    }

    #[test]
    fn fleet_fingerprint_is_shared_within_its_ttl() {
        // Each queued request rebuilt and sorted the fleet every second; they
        // now share one computation per model per interval.
        let queue = PullQueue::new(PullConfig::default());
        let calls = std::cell::Cell::new(0);
        let compute = || {
            calls.set(calls.get() + 1);
            7
        };
        for _ in 0..100 {
            assert_eq!(
                queue.fleet_generation("m", Duration::from_secs(60), compute),
                7
            );
        }
        assert_eq!(calls.get(), 1);
        assert_eq!(queue.fleet_generation("m", Duration::ZERO, || 8), 8);
    }

    #[test]
    fn a_restarted_worker_is_not_held_by_its_old_capacity() {
        // Largest grant 100 under the old epoch, 20 after the restart: an
        // 80-token request starved past its wait kept blocking the 10-token one.
        let queue = PullQueue::new(PullConfig {
            starvation_ms: 1000,
            ..Default::default()
        });
        assert!(queue
            .try_acquire(&acquire("p", "old", "0", 100))
            .unwrap()
            .is_none());
        let (_long, _) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 80, 10)
            .unwrap();
        let (_short, mut short_claims) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        // Inside the hold window, the old epoch's grant of 100 holds it back.
        let inside_hold = Instant::now() + Duration::from_millis(1500);
        let breaker = CircuitBreaker::disabled();
        assert!(matches!(
            queue.try_claim(&acquire("p", "old", "1", 20), &breaker, inside_hold, true),
            Ok(Err(Unclaimed::Held(_)))
        ));
        let short = queue
            .try_acquire_at(&acquire("p", "new", "2", 20), inside_hold)
            .unwrap()
            .expect("the old epoch's capacity must not hold back a fitting request");
        assert_eq!(short_claims.try_recv().unwrap().id, short.id);
    }

    #[test]
    fn rejected_claimant_cannot_block_other_workers_even_with_a_prefix_hit() {
        let queue = PullQueue::new(PullConfig::default());
        let (lease, _claims) = queue
            .enqueue(
                HashSet::from(["p".into(), "q".into(), "r".into()]),
                HashMap::from([("p".into(), 8)]),
                10,
                10,
            )
            .unwrap();
        let now = Instant::now();
        let claim = |worker| {
            queue
                .try_acquire_at(&acquire(worker, "e", "1", 10), now)
                .unwrap()
        };
        for worker in ["p", "q"] {
            let failed = claim(worker).expect("the other worker must not be backed off");
            failed.reject();
            queue.requeue_after(&lease, Duration::from_millis(250));
        }
        for worker in ["p", "q"] {
            assert!(claim(worker).is_none());
            assert!(queue
                .next_wake(&acquire(worker, "e", "2", 10), now)
                .is_some());
        }
        assert_eq!(claim("r").unwrap().request, lease.id);
    }

    #[test]
    fn a_decode_rejected_request_lets_the_next_one_be_claimed() {
        // Requeued at once, the head request with no admissible decode was
        // claimed again by every poll, starving requests behind it.
        let queue = PullQueue::new(PullConfig::default());
        let p = || HashSet::from(["p".to_string()]);
        let (head, mut head_claims) = queue.enqueue(p(), HashMap::new(), 10, 10).unwrap();
        let (_next, mut next_claims) = queue.enqueue(p(), HashMap::new(), 10, 10).unwrap();
        let now = Instant::now();
        let first = queue
            .try_acquire_at(&acquire("p", "e", "1", 100), now)
            .unwrap()
            .unwrap();
        assert_eq!(head_claims.try_recv().unwrap().id, first.id);
        first.reject();
        queue.requeue_after(&head, Duration::from_millis(250));
        let second = queue
            .try_acquire_at(&acquire("p", "e", "2", 100), now)
            .unwrap()
            .expect("the request behind must be claimable during the backoff");
        assert_eq!(next_claims.try_recv().unwrap().id, second.id);
        second.reject();
        let later = now + Duration::from_millis(300);
        let third = queue
            .try_acquire_at(&acquire("p", "e", "3", 100), later)
            .unwrap()
            .expect("the backed-off request is claimable once its backoff ends");
        assert_eq!(head_claims.try_recv().unwrap().id, third.id);
    }

    #[test]
    fn retired_epochs_age_out_instead_of_blocking_restarts_forever() {
        // After 128 restarts at one URL every new epoch was refused until the
        // worker sat idle for ten minutes or the router restarted.
        let queue = PullQueue::new(PullConfig::default());
        let now = Instant::now();
        for i in 0..=MAX_RETIRED_EPOCHS {
            queue
                .try_acquire_at(&acquire("p", &format!("e{i}"), "0", 0), now)
                .unwrap();
        }
        assert!(queue
            .try_acquire_at(&acquire("p", "fresh", "0", 0), now)
            .is_err());
        let later = now + TOMBSTONE_TTL;
        // The live agent keeps polling, so idle-worker cleanup (also ten
        // minutes) cannot be what lets the fresh epoch in.
        let current = acquire("p", &format!("e{MAX_RETIRED_EPOCHS}"), "0", 0);
        queue
            .try_acquire_at(&current, later - Duration::from_secs(1))
            .unwrap();
        assert!(queue
            .try_acquire_at(&acquire("p", "fresh", "0", 0), later)
            .is_ok());
    }

    #[test]
    fn a_retrying_old_agent_stays_fenced_past_the_tombstone_ttl() {
        // The retired epoch aged out ten minutes after retirement even while
        // its agent kept retrying; its next acquire then rotated the live
        // agent's epoch away and cancelled that agent's committed work.
        let queue = PullQueue::new(PullConfig::default());
        let poll =
            |epoch: &str, at: Instant| queue.try_acquire_at(&acquire("p", epoch, "0", 0), at);
        let start = Instant::now();
        poll("old", start).unwrap();
        poll("new", start).unwrap();
        let retry = start + TOMBSTONE_TTL - Duration::from_secs(100);
        poll("new", retry).unwrap();
        assert!(poll("old", retry).is_err());
        let past_ttl = start + TOMBSTONE_TTL + Duration::from_secs(100);
        poll("new", past_ttl).unwrap();
        assert!(poll("old", past_ttl).is_err());
    }

    #[test]
    fn busy_worker_respects_work_budget_while_idle_worker_accepts_oversized_prompt() {
        // With 1 token of compute budget left and ample KV, a busy worker must
        // not claim an oversized prompt; once its compute queue clears
        // (allow_oversized_work), it may claim one oversized prompt within KV.
        let queue = PullQueue::new(PullConfig::default());
        let p = || HashSet::from(["p".to_string()]);
        let (_big, mut big_claims) = queue.enqueue(p(), HashMap::new(), 100, 10).unwrap();
        let (_small, mut small_claims) = queue.enqueue(p(), HashMap::new(), 1, 10).unwrap();

        let mut busy = acquire("p", "e", "busy-1", 1000);
        busy.max_work_tokens = Some(1);
        busy.allow_oversized_work = false;
        let claimed = queue
            .try_acquire(&busy)
            .unwrap()
            .expect("busy worker should still claim the fitting small request");
        assert_eq!(small_claims.try_recv().unwrap().id, claimed.id);
        assert!(big_claims.try_recv().is_err());
        claimed.reject();

        let mut busy_only_big = acquire("p", "e", "busy-2", 1000);
        busy_only_big.max_work_tokens = Some(1);
        busy_only_big.allow_oversized_work = false;
        assert!(queue.try_acquire(&busy_only_big).unwrap().is_none());

        let mut idle = acquire("p", "e", "idle-1", 1000);
        idle.max_work_tokens = Some(64);
        idle.allow_oversized_work = true;
        let claimed_big = queue
            .try_acquire(&idle)
            .unwrap()
            .expect("idle worker must be allowed one oversized prompt within KV");
        assert_eq!(big_claims.try_recv().unwrap().id, claimed_big.id);
    }

    #[test]
    fn oversized_request_holds_busy_worker_until_compute_queue_clears() {
        // When a worker has ample KV (1000) but only 10 compute tokens left, a
        // starved 100-token request must hold it back so its compute queue can
        // clear and claim the oversized prompt.
        let queue = PullQueue::new(PullConfig {
            starvation_ms: 1000,
            ..Default::default()
        });
        let p = || HashSet::from(["p".to_string()]);
        let mut init = acquire("p", "e", "0", 1000);
        init.max_work_tokens = Some(64);
        init.allow_oversized_work = true;
        assert!(queue.try_acquire(&init).unwrap().is_none());

        let (big, _) = queue.enqueue(p(), HashMap::new(), 100, 10).unwrap();
        let (_small, mut small_claims) = queue.enqueue(p(), HashMap::new(), 5, 10).unwrap();
        let start = queue.state.lock().unwrap().pending[&big.id].enqueued;
        let inside_hold = start + Duration::from_millis(1950);
        let mut busy = acquire("p", "e", "1", 1000);
        busy.max_work_tokens = Some(10);
        busy.allow_oversized_work = false;
        let breaker = CircuitBreaker::disabled();
        assert!(matches!(
            queue.try_claim(&busy, &breaker, inside_hold, true),
            Ok(Err(Unclaimed::Held(until))) if until.duration_since(inside_hold) == Duration::from_millis(50)
        ));
        assert!(small_claims.try_recv().is_err());
    }

    #[tokio::test]
    async fn closing_wakes_idle_polls_and_does_not_park_new_ones() {
        let queue = PullQueue::new(PullConfig::default());
        let mut input = acquire("p", "e", "1", 10);
        input.wait_ms = 30_000;
        let breaker = CircuitBreaker::disabled();
        let waiting = queue.acquire(&input, &breaker);
        tokio::pin!(waiting);
        // The first contact itself notifies the queue. Wait until it is parked.
        assert!(poll!(waiting.as_mut()).is_pending());
        queue.close();
        assert!(matches!(
            poll!(waiting.as_mut()),
            std::task::Poll::Ready(Ok(Polled::Empty))
        ));
        let next = queue.acquire(&input, &breaker);
        tokio::pin!(next);
        assert!(matches!(
            poll!(next.as_mut()),
            std::task::Poll::Ready(Ok(Polled::Empty))
        ));
    }

    #[tokio::test]
    async fn closing_refuses_new_requests_and_drains_once_held_ones_end() {
        // Shutdown stopped axum accepting while held requests still needed the
        // control plane; the queue now refuses intake and reports when empty.
        let queue = PullQueue::new(PullConfig::default());
        let (held, _) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        queue.close();
        assert!(matches!(
            queue.enqueue(HashSet::from(["p".into()]), HashMap::new(), 1, 1),
            Err(ApiError::PullDraining)
        ));
        // Held work is still claimable while draining.
        assert!(queue
            .try_acquire(&acquire("p", "e", "1", 10))
            .unwrap()
            .is_some());
        let drained = queue.drained();
        tokio::pin!(drained);
        assert!(futures::poll!(drained.as_mut()).is_pending());
        drop(held);
        assert!(futures::poll!(drained.as_mut()).is_ready());
    }

    #[test]
    fn metrics_count_each_assignment_transition_once() {
        let queue = PullQueue::new(PullConfig {
            max_requests: 1,
            ..Default::default()
        });
        let (lease, _) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        assert!(queue.enqueue(HashSet::new(), HashMap::new(), 1, 1).is_err());
        let first = queue
            .try_acquire(&acquire("p", "e", "1", 10))
            .unwrap()
            .unwrap();
        // A repeated reject is idempotent and must not count a second expiry.
        first.reject();
        first.reject();
        assert_eq!(first.expiry_reason(), Some(OfferExpiry::Rejected));
        queue.requeue(&lease);
        let _second = queue
            .try_acquire(&acquire("p", "e", "2", 10))
            .unwrap()
            .unwrap();
        // The client going away cancels the live offer.
        drop(lease);
        let text = queue.render_metrics();
        for line in [
            "sgl_router_pull_enqueued_total 1",
            "sgl_router_pull_queue_full_total 1",
            "sgl_router_pull_assignments_total{phase=\"offered\"} 2",
            "sgl_router_pull_assignments_total{phase=\"expired\"} 1",
            "sgl_router_pull_assignments_total{phase=\"cancelled\"} 1",
            "sgl_router_pull_assignments_total{phase=\"committed\"} 0",
            "sgl_router_pull_requests{state=\"waiting\"} 0",
            "sgl_router_pull_requests{state=\"claimed\"} 0",
        ] {
            assert!(text.contains(line), "missing `{line}` in:\n{text}");
        }
    }

    #[test]
    fn rejected_request_keeps_its_original_fifo_position_without_duplicates() {
        let queue = PullQueue::new(PullConfig::default());
        let (first, _) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        let (_second, mut second_claims) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        let a = queue
            .try_acquire(&acquire("p", "e", "first", 10))
            .unwrap()
            .unwrap();
        a.reject();
        queue.requeue(&first);
        queue.requeue(&first);
        let retried = queue
            .try_acquire(&acquire("p", "e", "retry", 10))
            .unwrap()
            .unwrap();
        assert!(
            second_claims.try_recv().is_err(),
            "A must precede B after rejection"
        );
        assert_ne!(retried.id, a.id);
        retried.state().phase = Phase::Committed;
        queue.requeue(&first);
        let b = queue
            .try_acquire(&acquire("p", "e", "next", 10))
            .unwrap()
            .unwrap();
        assert_eq!(second_claims.try_recv().unwrap().id, b.id);
        assert_eq!(queue.state.lock().unwrap().fifo.len(), 2);
    }

    #[tokio::test]
    async fn undone_claim_before_publish_returns_retry_instead_of_empty() {
        // When dispatch undoes a claim (e.g. decode unavailable) before
        // publishing an offer, returning plain Empty made the agent sleep its
        // full retry_interval.
        let queue = PullQueue::new(PullConfig::default());
        let (_lease, mut claims) = queue
            .enqueue(HashSet::from(["p".into()]), HashMap::new(), 10, 10)
            .unwrap();
        let mut input = acquire("p", "e", "1", 20);
        input.wait_ms = 10_000;
        let breaker = CircuitBreaker::disabled();
        let poll = queue.acquire(&input, &breaker);
        let undo = async {
            let assignment = claims.recv().await.unwrap();
            assignment.reject();
        };
        let (polled, ()) = tokio::join!(poll, undo);
        assert!(matches!(polled.unwrap(), Polled::Retry));
    }
}
