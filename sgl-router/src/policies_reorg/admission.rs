// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Per-engine admission: a set of caps compared against the selected engine's
//! current measurements and request admission context (warm cache hit vs cold,
//! heavy variance-wall request vs regular).

use std::fmt::Debug;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::state::load_monitor::engine_ranking::engine_pending_prefill_tokens;
use crate::state::load_monitor::engine_reported_load::EngineReportedLoadSnapshot;
use crate::workers::Worker;

use super::{PickError, Rejection, Stage};

/// Default cold-state prefill throughput floor (tokens/sec) used when an engine
/// has no fresh throughput sample yet or reports a degenerate micro-sample.
/// Set below typical B300 busy-time throughput (~21.7K tok/s) so measured rates
/// are used directly while still guarding against micro-sample or ViT dips.
pub const DEFAULT_MIN_PREFILL_THROUGHPUT_TPS: f64 = 15_000.0;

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
    /// Measured prefill throughput in uncached tokens/sec across DP ranks.
    pub prefill_throughput_tps: Option<f64>,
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
            inflight_requests: 0,
            heavy_inflight: 0,
        }
    }
}

impl EngineMetrics {
    /// Read `engine` from the load snapshot selection already captured.
    pub fn observe(engine: &Worker, load: &EngineReportedLoadSnapshot) -> Self {
        let basic = load.fresh_load_for_url(&engine.url);
        let native = load.fresh_native_cache_load_for_url(&engine.url);
        let capacity = |max: u64| (max > 0).then_some(max);
        let effective_pending_prefill_tokens = native.map(|n| {
            let raw = engine.prefill_tokens_acquired_since(n.captured_at);
            let cold_ratio = engine.prefill_cold_ratio(
                n.total_prefill_uncached_tokens,
                n.total_prefill_input_tokens,
            );
            engine_pending_prefill_tokens(n, raw, cold_ratio)
        });
        Self {
            stage: engine.mode(),
            // Native first, so the count covers the ranks `running_capacity` sums.
            running_requests: native
                .map(|load| load.num_running_reqs)
                .or(basic.map(|load| load.num_running_reqs)),
            running_capacity: native.and_then(|load| capacity(load.max_running_requests)),
            waiting_requests: basic.map(|load| load.num_waiting_reqs),
            kv_tokens: native.map(|load| load.num_total_tokens),
            kv_capacity: native.and_then(|load| capacity(load.max_total_num_tokens)),
            pending_prefill_tokens: native.map(|load| load.num_waiting_uncached_tokens),
            effective_pending_prefill_tokens,
            prefill_throughput_tps: native.and_then(|load| load.prefill_throughput_tokens_per_s),
            inflight_requests: engine.router_inflight_load() as u64,
            heavy_inflight: engine.heavy_inflight() as u64,
        }
    }

    /// Estimated prefill queue wait time in milliseconds, combining engine-reported
    /// uncached waiting tokens with unconfirmed router dispatches since `captured_at`,
    /// divided by measured throughput (floored at `min_throughput_tps`).
    ///
    /// Returns `None` when no fresh native LoadStat exists (fail-open).
    pub fn effective_prefill_queue_ms(&self, min_throughput_tps: f64) -> Option<f64> {
        let pending = self.effective_pending_prefill_tokens?;
        if pending == 0 {
            return Some(0.0);
        }
        let tps = self
            .prefill_throughput_tps
            .filter(|rate| rate.is_finite() && *rate > 0.0)
            .map_or(min_throughput_tps, |rate| rate.max(min_throughput_tps));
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
    /// Cold-state prefill throughput floor (tokens/sec); defaults to 23,000.
    pub min_prefill_throughput_tps: Option<f64>,
    pub max_inflight_requests: Option<u64>,
    /// Heavy-request variance wall: minimum prompt token estimate to classify as heavy.
    pub heavy_req_min_tokens: Option<u64>,
    /// Heavy-request variance wall: minimum image/media part count to classify as heavy.
    pub heavy_req_min_images: Option<usize>,
    /// Heavy-request variance wall: max concurrent heavy requests per prefill/plain worker.
    pub heavy_req_max_per_worker: Option<u64>,
    /// Heavy-request variance wall: max concurrent heavy requests across the whole pool.
    pub heavy_req_max_pool: Option<u64>,
    /// `Retry-After` header seconds returned on HTTP 429 overload rejections (defaults to 2).
    pub overload_retry_after_secs: Option<u64>,
}

impl AdmissionLimits {
    /// Rejects usages outside (0, 1], non-positive counts or queue-ms bounds,
    /// and inverted spillover/hard queue thresholds.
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
            && positive_f64(self.min_prefill_throughput_tps))
        {
            return Err(PickError::InvalidConfiguration(
                "prefill queue time and throughput limits must be finite and positive".into(),
            ));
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
            max_inflight_requests: self
                .max_inflight_requests
                .or(defaults.max_inflight_requests),
            heavy_req_min_tokens: self.heavy_req_min_tokens.or(defaults.heavy_req_min_tokens),
            heavy_req_min_images: self.heavy_req_min_images.or(defaults.heavy_req_min_images),
            heavy_req_max_per_worker: self
                .heavy_req_max_per_worker
                .or(defaults.heavy_req_max_per_worker),
            heavy_req_max_pool: self.heavy_req_max_pool.or(defaults.heavy_req_max_pool),
            overload_retry_after_secs: self
                .overload_retry_after_secs
                .or(defaults.overload_retry_after_secs),
        }
    }

    pub fn effective_min_prefill_throughput_tps(&self) -> f64 {
        self.min_prefill_throughput_tps
            .unwrap_or(DEFAULT_MIN_PREFILL_THROUGHPUT_TPS)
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

    /// True when any stage-scoped 429 overload gate (prefill queue-ms or decode KV interlock)
    /// is enabled and requires a fresh engine load snapshot.
    pub fn has_overload_admission(&self) -> bool {
        self.has_prefill_queue_admission() || self.max_decode_kv_usage.is_some()
    }

    /// Check stage-scoped 429 overload gates only (heavy per-worker cap, prefill queue-ms
    /// tiers, and decode KV + prealloc interlock). Shared by both legacy and reorg routing.
    pub fn check_overload(
        &self,
        engine: &EngineMetrics,
        request: RequestAdmissionContext,
    ) -> Decision {
        if matches!(engine.stage, Stage::Prefill | Stage::Plain) {
            if request.is_heavy {
                if let Some(max) = self.heavy_req_max_per_worker {
                    if engine.heavy_inflight >= max {
                        return Decision::Reject("heavy_req_worker_limit".into());
                    }
                }
            }

            if self.has_prefill_queue_admission() {
                if let Some(queue_ms) =
                    engine.effective_prefill_queue_ms(self.effective_min_prefill_throughput_tps())
                {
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
            }
        }

        if engine.stage == Stage::Decode {
            if let (Some(share), Some(used), Some(capacity)) = (
                self.max_decode_kv_usage,
                engine.kv_tokens,
                engine.kv_capacity,
            ) {
                if used as f64 / capacity as f64 >= share {
                    return Decision::Reject("decode_kv_usage".into());
                }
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
        assert_eq!(metrics.effective_prefill_queue_ms(23_000.0), Some(5_000.0));
        // Default cold floor (15,000 tok/s): 115,000 / 15,000 = 7666.67 ms.
        assert!(
            (metrics
                .effective_prefill_queue_ms(DEFAULT_MIN_PREFILL_THROUGHPUT_TPS)
                .unwrap()
                - 115_000.0 * 1_000.0 / 15_000.0)
                .abs()
                < 1e-6
        );
    }
}
