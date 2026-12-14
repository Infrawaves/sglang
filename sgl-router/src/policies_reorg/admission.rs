// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Per-engine admission: a set of caps compared against the selected engine's
//! current measurements and request admission context (warm cache hit vs cold,
//! heavy variance-wall request vs regular).

use std::fmt::Debug;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::state::load_monitor::cold_pressure::UNREPORTED_GRACE;
use crate::state::load_monitor::engine_ranking::engine_pending_prefill_tokens;
use crate::state::load_monitor::engine_reported_load::EngineReportedLoadSnapshot;
use crate::workers::Worker;

use super::{PickError, Rejection, Stage};

/// Default cold-state prefill throughput floor (tokens/sec) used when an engine
/// has no fresh throughput sample yet or reports a degenerate micro-sample.
/// Set below typical B300 busy-time throughput (~21.7K tok/s) so measured rates
/// are used directly while still guarding against micro-sample or ViT dips.
pub const DEFAULT_MIN_PREFILL_THROUGHPUT_TPS: f64 = 15_000.0;

/// Default upper clamp for measured prefill throughput (uncached tokens/sec) so
/// short-prompt micro-bursts cannot push instantaneous throughput to 60K+ and
/// punch a hole through `max_prefill_queue_ms`.
pub const DEFAULT_MAX_PREFILL_THROUGHPUT_TPS: f64 = 40_000.0;

/// Default `Retry-After` header value (seconds) on HTTP 429 overload responses.
pub const DEFAULT_OVERLOAD_RETRY_AFTER_SECS: u64 = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    Allow,
    Reject(String),
}

/// Per-request facts that govern tiered overload admission.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RequestAdmissionContext {
    /// True when the request has a prefix-cache hit on the candidate engine,
    /// allowing it to bypass the cold-only spillover tier (`spillover_prefill_queue_ms`).
    pub is_warm_cache_hit: bool,
    /// True when the request trips the heavy-request variance wall (`>= min_tokens`
    /// or `>= min_images`).
    pub is_heavy: bool,
}

/// One engine's measurements at pick time. Reported values are `None` without a
/// fresh, complete report, never zero. In-flight requests and heavy-request
/// counts are tracked by this router and always known.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngineMetrics {
    pub stage: Stage,
    pub running_requests: Option<u64>,
    pub running_capacity: Option<u64>,
    pub waiting_requests: Option<u64>,
    pub kv_tokens: Option<u64>,
    pub kv_capacity: Option<u64>,
    /// Raw engine-reported waiting uncached prefill tokens.
    pub pending_prefill_tokens: Option<u64>,
    /// Pending uncached prefill tokens plus router-local dispatches acquired
    /// since the engine snapshot (`captured_at`), discounted by cold ratio.
    /// Eliminates the ~1 s ZMQ LoadStat blind window during bursts.
    pub effective_pending_prefill_tokens: Option<u64>,
    /// Measured prefill throughput in uncached tokens/sec across DP ranks (EMA-smoothed).
    pub prefill_throughput_tps: Option<f64>,
    /// Decode KV (+ prealloc) usage ratio (`num_total_tokens / max_total_num_tokens`),
    /// preserved from the last-known snapshot when `load_stale` is true so overload
    /// admission never treats a stalled decode worker as 0% KV.
    pub effective_kv_usage: Option<f64>,
    /// True when this engine previously reported native ZMQ LoadStat and went
    /// silent past the freshness window (> 5s), or is silent past
    /// `UNREPORTED_GRACE` (30s) in a pool where sibling workers are reporting.
    /// Overload admission refuses to treat a stale/stalled engine as 0 load.
    pub load_stale: bool,
    pub inflight_requests: u64,
    pub heavy_inflight: u64,
}

impl Default for EngineMetrics {
    fn default() -> Self {
        Self {
            stage: Stage::Plain,
            running_requests: None,
            running_capacity: None,
            waiting_requests: None,
            kv_tokens: None,
            kv_capacity: None,
            pending_prefill_tokens: None,
            effective_pending_prefill_tokens: None,
            prefill_throughput_tps: None,
            effective_kv_usage: None,
            load_stale: false,
            inflight_requests: 0,
            heavy_inflight: 0,
        }
    }
}

impl EngineMetrics {
    /// Read `engine` from the load snapshot selection already captured.
    pub fn observe(engine: &Worker, load: &EngineReportedLoadSnapshot) -> Self {
        let basic = load.fresh_load_for_url(&engine.url);
        let fresh_native = load.fresh_native_cache_load_for_url(&engine.url);
        let stale_native = if fresh_native.is_none() {
            load.stale_native_cache_load_for_url(&engine.url)
        } else {
            None
        };
        let load_stale = stale_native.is_some()
            || (fresh_native.is_none()
                && engine.pooled_at.elapsed() >= UNREPORTED_GRACE
                && load.has_any_native_cache_reports());
        // Fresh-only fields stay `None` when stale so load-balancing policies
        // (e.g. CacheAware Balanced) never divert traffic onto a stale worker
        // using an old low reading. Overload fields preserve the last snapshot
        // plus unconfirmed in-flight dispatches so admission never fails open.
        let overload_native = fresh_native.or(stale_native);
        let capacity = |max: u64| (max > 0).then_some(max);
        let effective_pending_prefill_tokens = overload_native.map(|n| {
            let raw = engine.prefill_tokens_acquired_since(n.captured_at);
            let cold_ratio = engine.prefill_cold_ratio(
                n.total_prefill_uncached_tokens,
                n.total_prefill_input_tokens,
            );
            engine_pending_prefill_tokens(n, raw, cold_ratio)
        });
        let effective_kv_usage = overload_native.and_then(|n| {
            capacity(n.max_total_num_tokens).map(|cap| n.num_total_tokens as f64 / cap as f64)
        });
        Self {
            stage: engine.mode(),
            // Native first, so the count covers the ranks `running_capacity` sums.
            running_requests: fresh_native
                .map(|load| load.num_running_reqs)
                .or(basic.map(|load| load.num_running_reqs)),
            running_capacity: fresh_native.and_then(|load| capacity(load.max_running_requests)),
            waiting_requests: basic.map(|load| load.num_waiting_reqs),
            kv_tokens: fresh_native.map(|load| load.num_total_tokens),
            kv_capacity: fresh_native.and_then(|load| capacity(load.max_total_num_tokens)),
            pending_prefill_tokens: fresh_native.map(|load| load.num_waiting_uncached_tokens),
            effective_pending_prefill_tokens,
            prefill_throughput_tps: overload_native
                .and_then(|load| load.prefill_throughput_tokens_per_s),
            effective_kv_usage,
            load_stale,
            inflight_requests: engine.router_inflight_load() as u64,
            heavy_inflight: engine.heavy_inflight() as u64,
        }
    }

    /// Estimated prefill queue wait time in milliseconds, combining engine-reported
    /// uncached waiting tokens with unconfirmed router dispatches since `captured_at`,
    /// divided by measured throughput (clamped to `[min_throughput_tps, max_throughput_tps]`).
    ///
    /// Returns `None` when no native LoadStat exists yet (newly pooled worker fail-open).
    pub fn effective_prefill_queue_ms(
        &self,
        min_throughput_tps: f64,
        max_throughput_tps: Option<f64>,
    ) -> Option<f64> {
        let pending = self.effective_pending_prefill_tokens?;
        if pending == 0 {
            return Some(0.0);
        }
        let tps = self
            .prefill_throughput_tps
            .filter(|rate| rate.is_finite() && *rate > 0.0)
            .map_or(min_throughput_tps, |rate| {
                let floored = rate.max(min_throughput_tps);
                match max_throughput_tps {
                    Some(cap) if cap.is_finite() && cap > 0.0 => {
                        floored.min(cap.max(min_throughput_tps))
                    }
                    _ => floored,
                }
            });
        Some(1_000.0 * pending as f64 / tps)
    }
}

/// Checks one selected engine. Policies decide when to check and how to handle
/// rejection; admission never selects replacements or reserves capacity.
pub trait EngineAdmission: Send + Sync + Debug {
    fn check(&self, engine: &Worker, metrics: &EngineMetrics) -> Result<Decision, PickError>;

    /// Request-aware admission check supporting warm-vs-cold spillover and
    /// heavy-request variance-wall caps. Defaults to [`Self::check`].
    fn check_with_request(
        &self,
        engine: &Worker,
        metrics: &EngineMetrics,
        _request: RequestAdmissionContext,
    ) -> Result<Decision, PickError> {
        self.check(engine, metrics)
    }
}

/// Splits `engines` into those `admission` admits under `load`, in order, and
/// the rejections, so a load-based pick never lands on an engine at a cap.
pub fn partition_admitted(
    admission: &dyn EngineAdmission,
    engines: &[Arc<Worker>],
    load: &EngineReportedLoadSnapshot,
) -> Result<(Vec<Arc<Worker>>, Vec<Rejection>), PickError> {
    partition_admitted_for_request(admission, engines, load, RequestAdmissionContext::default())
}

/// Request-aware counterpart of [`partition_admitted`].
pub fn partition_admitted_for_request(
    admission: &dyn EngineAdmission,
    engines: &[Arc<Worker>],
    load: &EngineReportedLoadSnapshot,
    request: RequestAdmissionContext,
) -> Result<(Vec<Arc<Worker>>, Vec<Rejection>), PickError> {
    let mut admitted = Vec::with_capacity(engines.len());
    let mut rejections = Vec::new();
    for engine in engines {
        let metrics = EngineMetrics::observe(engine, load);
        match admission.check_with_request(engine, &metrics, request)? {
            Decision::Allow => admitted.push(Arc::clone(engine)),
            Decision::Reject(reason) => rejections.push(Rejection {
                engine: engine.id.clone(),
                reason,
            }),
        }
    }
    Ok((admitted, rejections))
}

/// Per-engine caps; an unset limit is not checked and unknown metrics fail open.
/// Each admits while the engine's load is below it: counts directly, usages as
/// shares, in (0, 1], of the engine's reported capacity, and prefill queue times
/// in milliseconds.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AdmissionLimits {
    pub max_running_usage: Option<f64>,
    pub max_kv_usage: Option<f64>,
    /// Decode-only KV (+ prealloc) usage share cap in (0, 1], e.g. 0.78–0.80.
    pub max_decode_kv_usage: Option<f64>,
    pub max_waiting_requests: Option<u64>,
    pub max_pending_prefill_tokens: Option<u64>,
    /// Prefill/Plain cold-request spillover threshold in ms (e.g. 2500–3000).
    /// Requests with a prefix-cache hit bypass this tier and use `max_prefill_queue_ms`.
    pub spillover_prefill_queue_ms: Option<f64>,
    /// Prefill/Plain hard overload threshold in ms (e.g. 6000–8000) for all requests.
    pub max_prefill_queue_ms: Option<f64>,
    /// Cold-state prefill throughput floor (tokens/sec); defaults to 15,000.
    pub min_prefill_throughput_tps: Option<f64>,
    /// Upper clamp for measured prefill throughput (tokens/sec); defaults to 40,000.
    pub max_prefill_throughput_tps: Option<f64>,
    pub max_inflight_requests: Option<u64>,
    /// Heavy-request variance wall: minimum prompt token estimate to classify as heavy.
    pub heavy_req_min_tokens: Option<u64>,
    /// Heavy-request variance wall: minimum image/media part count to classify as heavy.
    pub heavy_req_min_images: Option<usize>,
    /// Heavy-request variance wall: max concurrent heavy requests per prefill/plain worker.
    pub heavy_req_max_per_worker: Option<u64>,
    /// Heavy-request variance wall: max concurrent heavy requests across the whole pool.
    pub heavy_req_max_pool: Option<u64>,
    /// Optional queue-pressure activation threshold (ms) for the heavy-request gate.
    /// When set (e.g. 2000), heavy concurrency caps only enforce on workers whose
    /// estimated prefill queue wait reaches at least this value (or whose LoadStat is stale).
    pub heavy_req_min_queue_ms: Option<f64>,
    /// `Retry-After` header seconds returned on HTTP 429 overload rejections (defaults to 2).
    pub overload_retry_after_secs: Option<u64>,
}

impl AdmissionLimits {
    /// Rejects usages outside (0, 1], non-positive counts or queue-ms bounds,
    /// and inverted spillover/hard queue or throughput bounds.
    pub fn validate(&self) -> Result<(), PickError> {
        let share = |usage: Option<f64>| usage.is_none_or(|u| u.is_finite() && u > 0.0 && u <= 1.0);
        let positive_f64 = |v: Option<f64>| v.is_none_or(|x| x.is_finite() && x > 0.0);
        let count = |cap: Option<u64>| cap != Some(0);
        if !(share(self.max_running_usage)
            && share(self.max_kv_usage)
            && share(self.max_decode_kv_usage))
        {
            return Err(PickError::InvalidConfiguration(
                "admission usages must be in (0, 1]".into(),
            ));
        }
        if !(positive_f64(self.spillover_prefill_queue_ms)
            && positive_f64(self.max_prefill_queue_ms)
            && positive_f64(self.min_prefill_throughput_tps)
            && positive_f64(self.max_prefill_throughput_tps)
            && positive_f64(self.heavy_req_min_queue_ms))
        {
            return Err(PickError::InvalidConfiguration(
                "prefill queue time and throughput limits must be finite and positive".into(),
            ));
        }
        if let (Some(min_tps), Some(max_tps)) = (
            self.min_prefill_throughput_tps,
            self.max_prefill_throughput_tps,
        ) {
            if min_tps > max_tps {
                return Err(PickError::InvalidConfiguration(
                    "min_prefill_throughput_tps must be <= max_prefill_throughput_tps".into(),
                ));
            }
        }
        if let (Some(spillover), Some(hard)) =
            (self.spillover_prefill_queue_ms, self.max_prefill_queue_ms)
        {
            if spillover >= hard {
                return Err(PickError::InvalidConfiguration(
                    "spillover_prefill_queue_ms must be less than max_prefill_queue_ms".into(),
                ));
            }
        }
        if !(count(self.max_waiting_requests)
            && count(self.max_pending_prefill_tokens)
            && count(self.max_inflight_requests)
            && count(self.heavy_req_min_tokens)
            && count(self.heavy_req_max_per_worker)
            && count(self.heavy_req_max_pool)
            && count(self.overload_retry_after_secs)
            && self.heavy_req_min_images != Some(0))
        {
            return Err(PickError::InvalidConfiguration(
                "admission counts must be positive".into(),
            ));
        }
        Ok(())
    }

    /// These limits, with each unset one taken from `defaults`.
    pub fn or(&self, defaults: &Self) -> Self {
        Self {
            max_running_usage: self.max_running_usage.or(defaults.max_running_usage),
            max_kv_usage: self.max_kv_usage.or(defaults.max_kv_usage),
            max_decode_kv_usage: self.max_decode_kv_usage.or(defaults.max_decode_kv_usage),
            max_waiting_requests: self.max_waiting_requests.or(defaults.max_waiting_requests),
            max_pending_prefill_tokens: self
                .max_pending_prefill_tokens
                .or(defaults.max_pending_prefill_tokens),
            spillover_prefill_queue_ms: self
                .spillover_prefill_queue_ms
                .or(defaults.spillover_prefill_queue_ms),
            max_prefill_queue_ms: self.max_prefill_queue_ms.or(defaults.max_prefill_queue_ms),
            min_prefill_throughput_tps: self
                .min_prefill_throughput_tps
                .or(defaults.min_prefill_throughput_tps),
            max_prefill_throughput_tps: self
                .max_prefill_throughput_tps
                .or(defaults.max_prefill_throughput_tps),
            max_inflight_requests: self
                .max_inflight_requests
                .or(defaults.max_inflight_requests),
            heavy_req_min_tokens: self.heavy_req_min_tokens.or(defaults.heavy_req_min_tokens),
            heavy_req_min_images: self.heavy_req_min_images.or(defaults.heavy_req_min_images),
            heavy_req_max_per_worker: self
                .heavy_req_max_per_worker
                .or(defaults.heavy_req_max_per_worker),
            heavy_req_max_pool: self.heavy_req_max_pool.or(defaults.heavy_req_max_pool),
            heavy_req_min_queue_ms: self
                .heavy_req_min_queue_ms
                .or(defaults.heavy_req_min_queue_ms),
            overload_retry_after_secs: self
                .overload_retry_after_secs
                .or(defaults.overload_retry_after_secs),
        }
    }

    pub fn effective_min_prefill_throughput_tps(&self) -> f64 {
        self.min_prefill_throughput_tps
            .unwrap_or(DEFAULT_MIN_PREFILL_THROUGHPUT_TPS)
    }

    pub fn effective_max_prefill_throughput_tps(&self) -> f64 {
        let min_tps = self.effective_min_prefill_throughput_tps();
        self.max_prefill_throughput_tps
            .unwrap_or(DEFAULT_MAX_PREFILL_THROUGHPUT_TPS)
            .max(min_tps)
    }

    pub fn effective_overload_retry_after_secs(&self) -> u64 {
        self.overload_retry_after_secs
            .unwrap_or(DEFAULT_OVERLOAD_RETRY_AFTER_SECS)
    }

    /// True when heavy-request classification AND at least one concurrency cap are configured.
    pub fn has_heavy_gate(&self) -> bool {
        (self.heavy_req_min_tokens.is_some() || self.heavy_req_min_images.is_some())
            && (self.heavy_req_max_per_worker.is_some() || self.heavy_req_max_pool.is_some())
    }

    /// True when prefill queue-time admission (spillover or hard cap) is enabled.
    pub fn has_prefill_queue_admission(&self) -> bool {
        self.max_prefill_queue_ms.is_some() || self.spillover_prefill_queue_ms.is_some()
    }

    /// True when any stage-scoped 429 overload gate (prefill queue-ms, decode KV interlock,
    /// or queue-gated heavy admission) requires a load snapshot.
    pub fn has_overload_admission(&self) -> bool {
        self.has_prefill_queue_admission()
            || self.max_decode_kv_usage.is_some()
            || self.heavy_req_min_queue_ms.is_some()
    }

    /// True when the heavy-request gate should enforce on `engine` given
    /// `heavy_req_min_queue_ms`. Always true when no queue activation threshold
    /// is configured; otherwise requires `load_stale` or `queue_ms >= min_queue_ms`.
    pub fn heavy_gate_active_on(&self, engine: &EngineMetrics) -> bool {
        match self.heavy_req_min_queue_ms {
            None => true,
            Some(min_queue_ms) => {
                engine.load_stale
                    || engine
                        .effective_prefill_queue_ms(
                            self.effective_min_prefill_throughput_tps(),
                            Some(self.effective_max_prefill_throughput_tps()),
                        )
                        .is_some_and(|queue_ms| queue_ms >= min_queue_ms)
            }
        }
    }

    /// Check stage-scoped 429 overload gates only (heavy per-worker cap, prefill queue-ms
    /// tiers, stale-report protection, and decode KV + prealloc interlock).
    /// Shared by both legacy and reorg routing.
    pub fn check_overload(
        &self,
        engine: &EngineMetrics,
        request: RequestAdmissionContext,
    ) -> Decision {
        if matches!(engine.stage, Stage::Prefill | Stage::Plain) {
            if request.is_heavy && self.heavy_gate_active_on(engine) {
                if let Some(max) = self.heavy_req_max_per_worker {
                    if engine.heavy_inflight >= max {
                        return Decision::Reject("heavy_req_worker_limit".into());
                    }
                }
            }

            if self.has_prefill_queue_admission() {
                if let Some(queue_ms) = engine.effective_prefill_queue_ms(
                    self.effective_min_prefill_throughput_tps(),
                    Some(self.effective_max_prefill_throughput_tps()),
                ) {
                    if let Some(hard_ms) = self.max_prefill_queue_ms {
                        if queue_ms >= hard_ms {
                            return Decision::Reject("prefill_queue_hard".into());
                        }
                    }
                    if !request.is_warm_cache_hit {
                        if let Some(spillover_ms) = self.spillover_prefill_queue_ms {
                            if queue_ms >= spillover_ms {
                                return Decision::Reject("prefill_queue_spillover".into());
                            }
                        }
                    }
                }
                if engine.load_stale {
                    return Decision::Reject("prefill_load_stale".into());
                }
            }
        }

        if engine.stage == Stage::Decode && self.max_decode_kv_usage.is_some() {
            let kv_usage = engine.effective_kv_usage.or_else(|| {
                engine
                    .kv_tokens
                    .zip(engine.kv_capacity)
                    .filter(|&(_, cap)| cap > 0)
                    .map(|(used, cap)| used as f64 / cap as f64)
            });
            if let (Some(share), Some(usage)) = (self.max_decode_kv_usage, kv_usage) {
                if usage >= share {
                    return Decision::Reject("decode_kv_usage".into());
                }
            }
            if engine.load_stale {
                return Decision::Reject("decode_load_stale".into());
            }
        }

        Decision::Allow
    }

    /// True when a request with `estimated_tokens` and `media_parts` triggers the
    /// heavy-request variance wall.
    pub fn is_heavy_request(&self, estimated_tokens: u64, media_parts: usize) -> bool {
        if !self.has_heavy_gate() {
            return false;
        }
        self.heavy_req_min_tokens
            .is_some_and(|min| estimated_tokens >= min)
            || self
                .heavy_req_min_images
                .is_some_and(|min| media_parts >= min)
    }
}

impl EngineAdmission for AdmissionLimits {
    fn check(&self, engine: &Worker, metrics: &EngineMetrics) -> Result<Decision, PickError> {
        self.check_with_request(engine, metrics, RequestAdmissionContext::default())
    }

    fn check_with_request(
        &self,
        _: &Worker,
        engine: &EngineMetrics,
        request: RequestAdmissionContext,
    ) -> Result<Decision, PickError> {
        let is_prefill_stage = matches!(engine.stage, Stage::Prefill | Stage::Plain);

        let counts = [
            (
                "max_waiting_requests",
                self.max_waiting_requests,
                engine.waiting_requests,
            ),
            (
                "max_inflight_requests",
                self.max_inflight_requests,
                Some(engine.inflight_requests),
            ),
        ];
        for (name, max, current) in counts {
            if let (Some(max), Some(current)) = (max, current) {
                if current >= max {
                    return Ok(Decision::Reject(name.into()));
                }
            }
        }

        if is_prefill_stage {
            if let (Some(max), Some(current)) = (
                self.max_pending_prefill_tokens,
                engine.pending_prefill_tokens,
            ) {
                if current >= max {
                    return Ok(Decision::Reject("max_pending_prefill_tokens".into()));
                }
            }
        }

        if let Decision::Reject(reason) = self.check_overload(engine, request) {
            return Ok(Decision::Reject(reason));
        }

        let usages = [
            (
                "max_running_usage",
                self.max_running_usage,
                engine.running_requests,
                engine.running_capacity,
            ),
            (
                "max_kv_usage",
                self.max_kv_usage,
                engine.kv_tokens,
                engine.kv_capacity,
            ),
        ];
        for (name, share, used, capacity) in usages {
            if let (Some(share), Some(used), Some(capacity)) = (share, used, capacity) {
                // Dividing exact integers lands on the share itself at the
                // boundary; multiplying the share can round to either side.
                if used as f64 / capacity as f64 >= share {
                    return Ok(Decision::Reject(name.into()));
                }
            }
        }

        Ok(Decision::Allow)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::{ModelId, WorkerId, WorkerSpec};
    use crate::state::load_monitor::engine_reported_load::{
        EngineReportedLoadTable, LoadStat, NativeCacheRankLoad,
    };
    use std::time::Instant;

    #[test]
    fn effective_prefill_queue_ms_overlays_unconfirmed_dispatches_since_captured_at() {
        let engine = Worker::new(WorkerSpec {
            id: WorkerId("p1".into()),
            url: "http://p1".into(),
            mode: Stage::Prefill,
            model_ids: vec![ModelId("m".into())],
            bootstrap_port: Some(8998),
            ..Default::default()
        });
        let table = EngineReportedLoadTable::new();
        let t0 = Instant::now();
        table.set(
            &engine.url,
            0,
            LoadStat {
                num_running_reqs: 1,
                num_waiting_reqs: 1,
                num_tokens: 100,
                max_total_num_tokens: 1_000_000,
                native_cache: Some(NativeCacheRankLoad {
                    num_waiting_uncached_tokens: 69_000,
                    num_total_tokens: 100,
                    max_running_requests: 64,
                    total_prefill_uncached_tokens: 0,
                    total_prefill_busy_us: 0,
                    total_prefill_input_tokens: None,
                }),
            },
            t0,
        );
        // Dispatch acquired after t0 is overlaid onto num_waiting_uncached_tokens.
        let _guard = engine.timestamped_load_guard(46_000);
        let metrics = EngineMetrics::observe(&engine, &table.capture_snapshot(Instant::now()));
        assert_eq!(
            metrics.effective_pending_prefill_tokens,
            Some(69_000 + 46_000)
        );
        assert_eq!(
            metrics.effective_prefill_queue_ms(23_000.0, None),
            Some(5_000.0)
        );
        // Default cold floor (15,000 tok/s): 115,000 / 15,000 = 7666.67 ms.
        assert!(
            (metrics
                .effective_prefill_queue_ms(
                    DEFAULT_MIN_PREFILL_THROUGHPUT_TPS,
                    Some(DEFAULT_MAX_PREFILL_THROUGHPUT_TPS),
                )
                .unwrap()
                - 115_000.0 * 1_000.0 / 15_000.0)
                .abs()
                < 1e-6
        );
    }

    #[test]
    fn stale_prefill_and_decode_workers_never_fail_open() {
        use std::time::Duration;

        let fresh_p = Worker::new(WorkerSpec {
            id: WorkerId("p-fresh".into()),
            url: "http://p-fresh".into(),
            mode: Stage::Prefill,
            model_ids: vec![ModelId("m".into())],
            bootstrap_port: Some(8998),
            ..Default::default()
        });
        let stale_p = Worker::new(WorkerSpec {
            id: WorkerId("p-stale".into()),
            url: "http://p-stale".into(),
            mode: Stage::Prefill,
            model_ids: vec![ModelId("m".into())],
            bootstrap_port: Some(8998),
            ..Default::default()
        });
        let new_p = Worker::new(WorkerSpec {
            id: WorkerId("p-new".into()),
            url: "http://p-new".into(),
            mode: Stage::Prefill,
            model_ids: vec![ModelId("m".into())],
            bootstrap_port: Some(8998),
            ..Default::default()
        });
        let stale_d = Worker::new(WorkerSpec {
            id: WorkerId("d-stale".into()),
            url: "http://d-stale".into(),
            mode: Stage::Decode,
            model_ids: vec![ModelId("m".into())],
            ..Default::default()
        });

        let table = EngineReportedLoadTable::with_freshness(Duration::from_secs(5));
        let now = Instant::now();
        let old = now - Duration::from_secs(10);

        // Fresh prefill is over 15s cap (300K / 15K = 20s).
        table.set(
            &fresh_p.url,
            0,
            LoadStat {
                num_running_reqs: 4,
                num_waiting_reqs: 8,
                num_tokens: 100,
                max_total_num_tokens: 1_000_000,
                native_cache: Some(NativeCacheRankLoad {
                    num_waiting_uncached_tokens: 300_000,
                    num_total_tokens: 100,
                    max_running_requests: 64,
                    total_prefill_uncached_tokens: 0,
                    total_prefill_busy_us: 0,
                    total_prefill_input_tokens: None,
                }),
            },
            now,
        );
        // Stale prefill reported 0 waiting 10s ago and then froze (stopped publishing).
        table.set(
            &stale_p.url,
            0,
            LoadStat {
                num_running_reqs: 1,
                num_waiting_reqs: 0,
                num_tokens: 100,
                max_total_num_tokens: 1_000_000,
                native_cache: Some(NativeCacheRankLoad {
                    num_waiting_uncached_tokens: 0,
                    num_total_tokens: 100,
                    max_running_requests: 64,
                    total_prefill_uncached_tokens: 0,
                    total_prefill_busy_us: 0,
                    total_prefill_input_tokens: None,
                }),
            },
            old,
        );
        // Stale decode reported 50% KV 10s ago and then froze.
        table.set(
            &stale_d.url,
            0,
            LoadStat {
                num_running_reqs: 10,
                num_waiting_reqs: 0,
                num_tokens: 500_000,
                max_total_num_tokens: 1_000_000,
                native_cache: Some(NativeCacheRankLoad {
                    num_waiting_uncached_tokens: 0,
                    num_total_tokens: 500_000,
                    max_running_requests: 64,
                    total_prefill_uncached_tokens: 0,
                    total_prefill_busy_us: 0,
                    total_prefill_input_tokens: None,
                }),
            },
            old,
        );

        let snap = table.capture_snapshot(now);
        let limits = AdmissionLimits {
            max_prefill_queue_ms: Some(15_000.0),
            max_decode_kv_usage: Some(0.80),
            ..Default::default()
        };

        let fresh_m = EngineMetrics::observe(&fresh_p, &snap);
        assert!(!fresh_m.load_stale);
        assert_eq!(
            limits.check_overload(&fresh_m, RequestAdmissionContext::default()),
            Decision::Reject("prefill_queue_hard".into())
        );

        // Stale worker MUST NOT fail-open and steal traffic from fresh overloaded worker.
        let stale_m = EngineMetrics::observe(&stale_p, &snap);
        assert!(stale_m.load_stale);
        assert_eq!(
            limits.check_overload(&stale_m, RequestAdmissionContext::default()),
            Decision::Reject("prefill_load_stale".into())
        );

        // If dispatches also piled onto the stale worker past 15s, report prefill_queue_hard.
        let _inflight = stale_p.timestamped_load_guard(300_000);
        let stale_m_piled = EngineMetrics::observe(&stale_p, &snap);
        assert_eq!(
            limits.check_overload(&stale_m_piled, RequestAdmissionContext::default()),
            Decision::Reject("prefill_queue_hard".into())
        );

        // Newly pooled worker (<30s, never reported) still fails open during warmup.
        let new_m = EngineMetrics::observe(&new_p, &snap);
        assert!(!new_m.load_stale);
        assert_eq!(
            limits.check_overload(&new_m, RequestAdmissionContext::default()),
            Decision::Allow
        );

        // Stale decode worker MUST NOT fail open as 0% KV.
        let stale_dm = EngineMetrics::observe(&stale_d, &snap);
        assert!(stale_dm.load_stale);
        assert_eq!(
            limits.check_overload(&stale_dm, RequestAdmissionContext::default()),
            Decision::Reject("decode_load_stale".into())
        );
    }

    #[test]
    fn throughput_upper_clamp_prevents_short_burst_bypass() {
        let metrics = EngineMetrics {
            stage: Stage::Prefill,
            effective_pending_prefill_tokens: Some(400_000),
            // Instantaneous short-prompt spike to 60K tok/s would compute 6.67s without cap.
            prefill_throughput_tps: Some(60_000.0),
            ..Default::default()
        };
        let limits = AdmissionLimits {
            max_prefill_queue_ms: Some(10_000.0),
            min_prefill_throughput_tps: Some(15_000.0),
            max_prefill_throughput_tps: Some(35_000.0),
            ..Default::default()
        };
        // 400,000 / 35,000 = 11.43s >= 10s -> rejected instead of bypassed.
        assert_eq!(
            limits.check_overload(&metrics, RequestAdmissionContext::default()),
            Decision::Reject("prefill_queue_hard".into())
        );
    }

    #[test]
    fn heavy_req_min_queue_ms_gates_heavy_cap_on_pressure() {
        let limits = AdmissionLimits {
            heavy_req_min_tokens: Some(300_000),
            heavy_req_max_per_worker: Some(1),
            heavy_req_min_queue_ms: Some(2_000.0),
            min_prefill_throughput_tps: Some(15_000.0),
            ..Default::default()
        };
        let heavy_req = RequestAdmissionContext {
            is_warm_cache_hit: false,
            is_heavy: true,
        };
        // Idle worker (0ms queue): heavy gate stays inactive even with heavy_inflight == 1.
        let idle = EngineMetrics {
            stage: Stage::Prefill,
            effective_pending_prefill_tokens: Some(0),
            heavy_inflight: 1,
            ..Default::default()
        };
        assert_eq!(limits.check_overload(&idle, heavy_req), Decision::Allow);

        // Pressured worker (60K / 15K = 4000ms >= 2000ms): heavy gate enforces cap.
        let busy = EngineMetrics {
            stage: Stage::Prefill,
            effective_pending_prefill_tokens: Some(60_000),
            heavy_inflight: 1,
            ..Default::default()
        };
        assert_eq!(
            limits.check_overload(&busy, heavy_req),
            Decision::Reject("heavy_req_worker_limit".into())
        );
    }
}
