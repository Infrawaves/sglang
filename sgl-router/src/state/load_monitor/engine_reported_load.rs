// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Engine-reported runtime load, fed by the load subscriber.
//!
//! Workers publish a [`LoadStat`] gauge on their dedicated load socket (see
//! `python/sglang/srt/managers/scheduler_components/load_publisher.py`). The
//! load subscriber routes those into this table, keyed per
//! `(worker_url, dp_rank)`. Request handling captures the freshest complete
//! aggregate and falls back to Router-local load when it is unavailable.
//!
//! Load is a *gauge*, not a delta: last value wins, no sequence/replay
//! semantics. Entries older than [`EngineReportedLoadTable::freshness`] are ignored.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use dashmap::{DashMap, DashSet};
use serde::de::{self, Deserializer, IgnoredAny, SeqAccess, Visitor};
use serde::Deserialize;

/// Per-rank load fields consumed by native Cache-Aware.
///
/// Short frames cannot drive admission or pressure guards, so native
/// `cache_aware` falls back to Router-local load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeCacheRankLoad {
    pub num_waiting_uncached_tokens: u64,
    pub num_total_tokens: u64,
    pub max_running_requests: u64,
    pub total_prefill_uncached_tokens: u64,
    pub total_prefill_busy_us: u64,
    /// Cumulative prompt tokens prefilled, cache hits included. `None` from
    /// engines that predate the field.
    pub total_prefill_input_tokens: Option<u64>,
}

/// Per-scheduler runtime load snapshot. Mirrors the Python `LoadStat` in
/// `managers/scheduler_components/load_publisher.py`, published on the
/// worker's dedicated load socket (separate from KV-cache events).
///
/// The stable prefix remains `["LoadStat", running, waiting, used_tokens,
/// max_tokens, attn_dp_rank]`; V4 appends the V3 native Cache-Aware fields.
/// Older publishers therefore decode successfully with `native_cache=None`,
/// which deliberately excludes them from monitor-backed admission/guard.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadStat {
    /// Requests currently running on the engine.
    pub num_running_reqs: u64,
    /// Requests queued waiting to run.
    pub num_waiting_reqs: u64,
    /// KV tokens currently in use.
    pub num_tokens: u64,
    /// KV-cache token capacity; 0 when unknown.
    pub max_total_num_tokens: u64,
    /// V3 native Cache-Aware semantics. `None` means the publisher is an old
    /// four-field #34608 producer or sent a truncated extension.
    pub native_cache: Option<NativeCacheRankLoad>,
}

/// Engine-reported request and KV counters for one worker, summed across DP ranks.
///
/// The four #34608 fields are summed across DP ranks. `captured_at` retains
/// the oldest rank timestamp so later local dispatches can be added.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineReportedWorkerLoad {
    pub num_running_reqs: u64,
    pub num_waiting_reqs: u64,
    pub num_tokens: u64,
    pub max_total_num_tokens: u64,
    pub captured_at: Instant,
}

/// Engine-reported per-worker scheduling load: capacity, queue pressure, and prefill estimates.
///
/// Shared by cache-aware, power-of-two, session-aware, and decode selection and admission.
///
/// Prefill throughput and queue time require two monotonic samples from every
/// DP rank. Initial samples and counter resets leave both values unavailable.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineReportedSchedulingLoad {
    pub num_running_reqs: u64,
    pub num_waiting_reqs: u64,
    pub num_waiting_uncached_tokens: u64,
    pub num_used_tokens: u64,
    pub num_total_tokens: u64,
    pub max_total_num_tokens: u64,
    pub max_running_requests: u64,
    pub prefill_throughput_tokens_per_s: Option<f64>,
    pub estimated_prefill_queue_ms: Option<f64>,
    /// Cumulative tokens the engine prefilled (cache hits excluded), summed
    /// over DP ranks; monotonic until the engine restarts.
    pub total_prefill_uncached_tokens: u64,
    /// Cumulative prompt tokens prefilled, cache hits included, summed over DP
    /// ranks; `None` if any rank's engine predates the field.
    pub total_prefill_input_tokens: Option<u64>,
    pub captured_at: Instant,
}

/// One worker's waiting uncached prefill tokens, summed over its DP ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColdTokenReading {
    /// Every rank reported within the freshness window.
    Fresh(u64),
    /// Some rank's last report is older than the freshness window; the sum of
    /// the reported ranks' last values, a lower bound on the backlog.
    Stale(u64),
    /// Every reported rank is fresh but some required rank has never reported,
    /// as while a new DP worker's ranks come up; the reported ranks' sum.
    Partial(u64),
}

/// Immutable fleet-wide view of engine-reported load, captured once at request ingress.
///
/// Keys are worker URLs used for dispatch. Missing, stale, or rank-incomplete
/// workers are omitted and must use Router-local active load.
#[derive(Debug, Clone, Default)]
pub struct EngineReportedLoadSnapshot {
    pub version: u64,
    workers: HashMap<String, EngineReportedWorkerLoad>,
    /// Least pending prefill work on any one DP rank, for the workers in `workers`.
    min_rank_pending: HashMap<String, u64>,
    native_cache_workers: HashMap<String, EngineReportedSchedulingLoad>,
    /// Last-known native cache loads for workers that have reported before but
    /// are no longer fresh/rank-complete (> 5s stale or missing a rank). Kept
    /// separately so load-ranking policies stay fresh-only while overload
    /// admission never fails open to 0 load on a stalled worker.
    stale_native_cache_workers: HashMap<String, EngineReportedSchedulingLoad>,
}

impl EngineReportedLoadSnapshot {
    pub fn fresh_load_for_url(&self, worker_url: &str) -> Option<&EngineReportedWorkerLoad> {
        self.workers.get(worker_url)
    }

    /// Least pending prefill work on any one DP rank of the worker: queued
    /// requests plus uncached tokens still to prefill, including a chunked
    /// prefill's remainder. Zero means that rank is idle. A snapshot built from
    /// aggregates treats the worker as one rank.
    pub fn fresh_min_rank_pending_for_url(&self, worker_url: &str) -> Option<u64> {
        self.min_rank_pending.get(worker_url).copied().or_else(|| {
            self.fresh_load_for_url(worker_url)
                .map(|load| load.num_waiting_reqs)
        })
    }

    /// True when some worker in `fleet_urls` has a fresh queue reading
    /// strictly below `floor` — a destination where a diverted request would
    /// provably wait behind fewer than `floor` others. Workers with no fresh
    /// sample do not count: the saturation pin asks whether a provably better
    /// destination exists, and an unknown queue is not proof. This is the
    /// opposite polarity from the queue gate's fail-open, and the two
    /// compose: both leave the request with its prefix owner when the signal
    /// is missing.
    ///
    /// The caller passes the routable fleet rather than letting this scan the
    /// whole table: the table is router-wide, so it also holds decode peers,
    /// other models' workers, and workers no longer healthy enough to receive
    /// this request. None of those is a destination a diversion could reach,
    /// and a decode peer idling at zero waiting would otherwise veto the pin
    /// on every PD deployment.
    pub fn any_fresh_queue_below<'u>(
        &self,
        fleet_urls: impl IntoIterator<Item = &'u str>,
        floor: u64,
    ) -> bool {
        fleet_urls.into_iter().any(|url| {
            self.workers
                .get(url)
                .is_some_and(|load| load.num_waiting_reqs < floor)
        })
    }

    /// Returns only complete, fresh native Cache-Aware monitor data.
    pub fn fresh_native_cache_load_for_url(
        &self,
        worker_url: &str,
    ) -> Option<&EngineReportedSchedulingLoad> {
        self.native_cache_workers.get(worker_url)
    }

    /// Returns last-known native monitor data for a worker whose report went
    /// stale or lost a rank after previously reporting.
    pub fn stale_native_cache_load_for_url(
        &self,
        worker_url: &str,
    ) -> Option<&EngineReportedSchedulingLoad> {
        self.stale_native_cache_workers.get(worker_url)
    }

    /// True when at least one worker in this snapshot has ever reported native
    /// monitor data (fresh or stale). Used to distinguish an overdue silent
    /// worker from a cluster that never publishes ZMQ LoadStat.
    pub fn has_any_native_cache_reports(&self) -> bool {
        !self.native_cache_workers.is_empty() || !self.stale_native_cache_workers.is_empty()
    }

    /// Builds a view from worker data that already passed freshness and rank checks.
    /// Production requests should use [`EngineReportedLoadTable::capture_snapshot`].
    pub fn from_workers(version: u64, workers: HashMap<String, EngineReportedWorkerLoad>) -> Self {
        Self {
            version,
            workers,
            min_rank_pending: HashMap::new(),
            native_cache_workers: HashMap::new(),
            stale_native_cache_workers: HashMap::new(),
        }
    }

    /// Builds a test snapshot from complete native monitor data.
    /// Production requests must use [`EngineReportedLoadTable::capture_snapshot`].
    pub fn from_native_cache_workers(
        version: u64,
        workers: HashMap<String, EngineReportedSchedulingLoad>,
    ) -> Self {
        let basic = workers
            .iter()
            .map(|(url, load)| {
                (
                    url.clone(),
                    EngineReportedWorkerLoad {
                        num_running_reqs: load.num_running_reqs,
                        num_waiting_reqs: load.num_waiting_reqs,
                        num_tokens: load.num_used_tokens,
                        max_total_num_tokens: load.max_total_num_tokens,
                        captured_at: load.captured_at,
                    },
                )
            })
            .collect();
        Self {
            version,
            workers: basic,
            min_rank_pending: HashMap::new(),
            native_cache_workers: workers,
            stale_native_cache_workers: HashMap::new(),
        }
    }
}

impl<'de> Deserialize<'de> for LoadStat {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct LoadStatVisitor;

        impl<'de> Visitor<'de> for LoadStatVisitor {
            type Value = LoadStat;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a tagged msgpack array [\"LoadStat\", ...fields]")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<LoadStat, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let tag: String = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::missing_field("event tag"))?;
                if tag != "LoadStat" {
                    return Err(de::Error::custom(format!(
                        "expected \"LoadStat\" tag, got {tag:?}"
                    )));
                }
                // The Python publisher always emits all four counts. Treat a
                // shortened frame as malformed rather than inventing zeros:
                // a partial gauge must fall back to router-local load, never
                // make a worker appear artificially idle.
                let num_running_reqs: u64 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::missing_field("num_running_reqs"))?;
                let num_waiting_reqs: u64 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::missing_field("num_waiting_reqs"))?;
                let num_tokens: u64 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::missing_field("num_tokens"))?;
                let max_total_num_tokens: u64 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::missing_field("max_total_num_tokens"))?;
                // `attn_dp_rank` is informational: the subscriber's socket
                // rank is authoritative for aggregation. Keep accepting null
                // and integer values from both old and new publishers.
                let _attn_dp_rank: Option<IgnoredAny> = seq.next_element()?;

                // The extension is deliberately all-or-nothing. A four-field
                // #34608 message remains valid for lightweight queue routing,
                // but a partial semantic tail is not valid monitor data.
                let native_cache = match seq.next_element::<u64>()? {
                    None => None,
                    Some(num_waiting_uncached_tokens) => {
                        let num_total_tokens = seq
                            .next_element()?
                            .ok_or_else(|| de::Error::missing_field("num_total_tokens"))?;
                        let max_running_requests = seq
                            .next_element()?
                            .ok_or_else(|| de::Error::missing_field("max_running_requests"))?;
                        let total_prefill_uncached_tokens =
                            seq.next_element()?.ok_or_else(|| {
                                de::Error::missing_field("total_prefill_uncached_tokens")
                            })?;
                        let total_prefill_busy_us = seq
                            .next_element()?
                            .ok_or_else(|| de::Error::missing_field("total_prefill_busy_us"))?;
                        let total_prefill_input_tokens = seq.next_element::<u64>()?;
                        Some(NativeCacheRankLoad {
                            num_waiting_uncached_tokens,
                            num_total_tokens,
                            max_running_requests,
                            total_prefill_uncached_tokens,
                            total_prefill_busy_us,
                            total_prefill_input_tokens,
                        })
                    }
                };
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(LoadStat {
                    num_running_reqs,
                    num_waiting_reqs,
                    num_tokens,
                    max_total_num_tokens,
                    native_cache,
                })
            }
        }

        deserializer.deserialize_seq(LoadStatVisitor)
    }
}

/// Decode a single load frame's msgpack payload into a [`LoadStat`].
pub fn decode_load_stat(payload: &[u8]) -> Result<LoadStat, rmp_serde::decode::Error> {
    rmp_serde::from_slice(payload)
}

/// A per-rank load snapshot older than this is treated as stale, so a silent
/// or slow publisher degrades to the router-side load signal rather than
/// pinning a worker at its last reported value.
const DEFAULT_FRESHNESS: Duration = Duration::from_secs(5);

/// Exponential moving average smoothing factor for per-rank prefill throughput
/// (uncached tokens/sec). Smooths ~1s short-prompt spikes over ~4–7 busy ticks
/// while staying responsive to genuine long-context / ViT regime shifts.
const PREFILL_THROUGHPUT_EMA_ALPHA: f64 = 0.25;

/// Minimum cumulative prefill busy time (50 ms) required before folding a
/// counter delta into `smoothed_prefill_tps`. Sub-50ms micro-samples accumulate
/// against the retained baseline instead of injecting timing-jitter spikes into
/// the EMA.
const MIN_PREFILL_SAMPLE_BUSY_US: u64 = 50_000;

#[derive(Debug, Clone)]
struct LoadEntry {
    load: LoadStat,
    /// Anchor `(total_prefill_uncached_tokens, total_prefill_busy_us)` for the
    /// next EMA throughput update once `Δbusy_us >= MIN_PREFILL_SAMPLE_BUSY_US`.
    throughput_baseline: Option<(u64, u64)>,
    smoothed_prefill_tps: Option<f64>,
    at: Instant,
}

type NativeRankObservation = (LoadStat, Option<f64>, bool, Instant);
type NativeWorkerObservations = HashMap<u32, NativeRankObservation>;

/// Per-`(worker_url, dp_rank)` engine-reported load, written by the load
/// subscriber pump and captured once at request ingress.
#[derive(Debug)]
pub struct EngineReportedLoadTable {
    by_rank: DashMap<(String, u32), LoadEntry>,
    /// Per-rank publishers the worker advertised. A worker is usable only
    /// when every advertised rank has a fresh value; accepting a partial
    /// aggregate would make a silent rank look idle and attract traffic.
    expected: DashSet<(String, u32)>,
    freshness: Duration,
    version: AtomicU64,
}

impl EngineReportedLoadTable {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            by_rank: DashMap::new(),
            expected: DashSet::new(),
            freshness: DEFAULT_FRESHNESS,
            version: AtomicU64::new(0),
        })
    }

    #[cfg(test)]
    pub fn with_freshness(freshness: Duration) -> Arc<Self> {
        Arc::new(Self {
            by_rank: DashMap::new(),
            expected: DashSet::new(),
            freshness,
            version: AtomicU64::new(0),
        })
    }

    /// Record the latest load for one `(worker_url, dp_rank)`.
    pub fn set(&self, url: &str, dp_rank: u32, load: LoadStat, at: Instant) {
        let key = (url.to_string(), dp_rank);
        let (throughput_baseline, smoothed_prefill_tps) = {
            let prev = self.by_rank.get(&key);
            let prev_native = prev.as_deref().and_then(|e| e.load.native_cache.as_ref());
            let prev_baseline = prev.as_deref().and_then(|e| e.throughput_baseline);
            let prev_ema = prev.as_deref().and_then(|e| e.smoothed_prefill_tps);
            match (prev_baseline, load.native_cache.as_ref()) {
                (Some((base_tokens, base_busy_us)), Some(curr_n)) => {
                    let curr_pair = (
                        curr_n.total_prefill_uncached_tokens,
                        curr_n.total_prefill_busy_us,
                    );
                    let counter_reset = prev_native.is_some_and(|prev_n| {
                        curr_n.total_prefill_uncached_tokens < prev_n.total_prefill_uncached_tokens
                            || curr_n.total_prefill_busy_us < prev_n.total_prefill_busy_us
                    }) || curr_n.total_prefill_uncached_tokens < base_tokens
                        || curr_n.total_prefill_busy_us < base_busy_us;
                    if counter_reset {
                        // Counters went backwards (engine restarted); reset anchor and EMA.
                        (Some(curr_pair), None)
                    } else {
                        let busy_us = curr_n.total_prefill_busy_us - base_busy_us;
                        if busy_us >= MIN_PREFILL_SAMPLE_BUSY_US {
                            if curr_n.total_prefill_uncached_tokens > base_tokens {
                                let tokens = curr_n.total_prefill_uncached_tokens - base_tokens;
                                let rate = 1_000_000.0 * tokens as f64 / busy_us as f64;
                                let next_ema = if rate.is_finite() && rate > 0.0 {
                                    Some(prev_ema.map_or(rate, |ema| {
                                        PREFILL_THROUGHPUT_EMA_ALPHA * rate
                                            + (1.0 - PREFILL_THROUGHPUT_EMA_ALPHA) * ema
                                    }))
                                } else {
                                    prev_ema
                                };
                                (Some(curr_pair), next_ema)
                            } else {
                                // Busy window with zero uncached tokens: advance anchor without
                                // attributing those microseconds to the next uncached batch.
                                (Some(curr_pair), prev_ema)
                            }
                        } else {
                            // Idle tick or sub-50ms micro-sample: retain anchor so tiny slices
                            // accumulate cleanly without perturbing the EMA.
                            (Some((base_tokens, base_busy_us)), prev_ema)
                        }
                    }
                }
                (None, Some(curr_n)) => (
                    Some((
                        curr_n.total_prefill_uncached_tokens,
                        curr_n.total_prefill_busy_us,
                    )),
                    None,
                ),
                (_, None) => (None, None),
            }
        };
        self.by_rank.insert(
            key,
            LoadEntry {
                load,
                throughput_baseline,
                smoothed_prefill_tps,
                at,
            },
        );
        self.version.fetch_add(1, Ordering::Relaxed);
    }

    /// Mark one advertised scheduler rank as expected to publish load.
    pub fn mark_expected_rank(&self, url: &str, dp_rank: u32) {
        if self.expected.insert((url.to_string(), dp_rank)) {
            self.version.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Number of workers expected to publish load.
    pub fn expected_count(&self) -> usize {
        self.expected
            .iter()
            .map(|entry| entry.key().0.clone())
            .collect::<HashSet<_>>()
            .len()
    }

    /// Shared accumulation pass behind [`Self::capture_snapshot`]. It sums
    /// fields across ranks and keeps the oldest snapshot timestamp, but only for workers whose
    /// every advertised rank is present and fresh**. A missing or stale rank is
    /// omitted, so the caller falls back to its own load signal. (Summing
    /// only the fresh ranks would make a worker whose other ranks went silent
    /// look misleadingly idle and draw *more* traffic.) Callers that never
    /// registered expected ranks retain the all-known-ranks rule. The oldest
    /// timestamp represents the freshness of the complete aggregate.
    /// Also records each such worker's least pending prefill work on any one rank.
    fn fresh_worker_loads(
        &self,
        now: Instant,
        min_rank_pending: &mut HashMap<String, u64>,
    ) -> HashMap<String, EngineReportedWorkerLoad> {
        // url -> rank -> (reported load, fresh, timestamp).
        let mut observed: HashMap<String, HashMap<u32, (LoadStat, bool, Instant)>> = HashMap::new();
        for entry in self.by_rank.iter() {
            let at = entry.value().at;
            let fresh = now.saturating_duration_since(at) <= self.freshness;
            observed
                .entry(entry.key().0.clone())
                .or_default()
                .insert(entry.key().1, (entry.value().load.clone(), fresh, at));
        }
        let mut expected: HashMap<String, HashSet<u32>> = HashMap::new();
        for entry in self.expected.iter() {
            expected
                .entry(entry.key().0.clone())
                .or_default()
                .insert(entry.key().1);
        }

        let workers: HashSet<String> = observed.keys().chain(expected.keys()).cloned().collect();
        workers
            .into_iter()
            .filter_map(|url| {
                let ranks = observed.get(&url)?;
                let required: Vec<u32> = match expected.get(&url) {
                    Some(expected_ranks) => expected_ranks.iter().copied().collect(),
                    None => ranks.keys().copied().collect(),
                };
                let mut num_running_reqs = 0u64;
                let mut num_waiting_reqs = 0u64;
                let mut num_tokens = 0u64;
                let mut max_total_num_tokens = 0u64;
                let mut min_pending = u64::MAX;
                let mut oldest_at = None;
                for rank in required {
                    let (load, fresh, at) = ranks.get(&rank)?;
                    if !fresh {
                        return None;
                    }
                    num_running_reqs = num_running_reqs.saturating_add(load.num_running_reqs);
                    num_waiting_reqs = num_waiting_reqs.saturating_add(load.num_waiting_reqs);
                    num_tokens = num_tokens.saturating_add(load.num_tokens);
                    max_total_num_tokens =
                        max_total_num_tokens.saturating_add(load.max_total_num_tokens);
                    let uncached = load.native_cache.as_ref();
                    let uncached = uncached.map_or(0, |n| n.num_waiting_uncached_tokens);
                    min_pending = min_pending.min(load.num_waiting_reqs.saturating_add(uncached));
                    oldest_at = Some(oldest_at.map_or(*at, |oldest: Instant| oldest.min(*at)));
                }
                oldest_at.map(|captured_at| {
                    min_rank_pending.insert(url.clone(), min_pending);
                    (
                        url,
                        EngineReportedWorkerLoad {
                            num_running_reqs,
                            num_waiting_reqs,
                            num_tokens,
                            max_total_num_tokens,
                            captured_at,
                        },
                    )
                })
            })
            .collect()
    }

    /// Aggregates native Cache-Aware monitor data into `(fresh, stale)` maps.
    ///
    /// A worker enters `fresh` only when every required rank is fresh,
    /// capacity-valid, and carries the #34608 extension. A worker that has
    /// previously reported valid native data but now has at least one stale
    /// rank (> `self.freshness`) enters `stale` with its last-known summed
    /// snapshot so overload admission never degrades a stalled worker to 0 load.
    fn partition_native_cache_worker_loads(
        &self,
        now: Instant,
    ) -> (
        HashMap<String, EngineReportedSchedulingLoad>,
        HashMap<String, EngineReportedSchedulingLoad>,
    ) {
        let mut observed: HashMap<String, NativeWorkerObservations> = HashMap::new();
        for entry in self.by_rank.iter() {
            let at = entry.value().at;
            let fresh = now.saturating_duration_since(at) <= self.freshness;
            observed.entry(entry.key().0.clone()).or_default().insert(
                entry.key().1,
                (
                    entry.value().load.clone(),
                    entry.value().smoothed_prefill_tps,
                    fresh,
                    at,
                ),
            );
        }
        let mut expected: HashMap<String, HashSet<u32>> = HashMap::new();
        for entry in self.expected.iter() {
            expected
                .entry(entry.key().0.clone())
                .or_default()
                .insert(entry.key().1);
        }
        let workers: HashSet<String> = observed.keys().chain(expected.keys()).cloned().collect();
        let mut fresh_workers = HashMap::new();
        let mut stale_workers = HashMap::new();

        for url in workers {
            let Some(ranks) = observed.get(&url) else {
                continue;
            };
            let required: Vec<u32> = match expected.get(&url) {
                Some(expected_ranks) => expected_ranks.iter().copied().collect(),
                None => ranks.keys().copied().collect(),
            };
            let mut num_running_reqs = 0u64;
            let mut num_waiting_reqs = 0u64;
            let mut num_waiting_uncached_tokens = 0u64;
            let mut num_used_tokens = 0u64;
            let mut num_total_tokens = 0u64;
            let mut max_total_num_tokens = 0u64;
            let mut max_running_requests = 0u64;
            let mut total_prefill_uncached_tokens = 0u64;
            let mut total_prefill_input_tokens = Some(0u64);
            let mut oldest_at = None;
            let mut prefill_throughput_tokens_per_s = 0.0f64;
            let mut complete_prefill_sample = !required.is_empty();
            let mut any_stale = false;
            let mut any_incomplete = false;

            for rank in required {
                let Some((load, smoothed_tps, fresh, at)) = ranks.get(&rank) else {
                    any_incomplete = true;
                    complete_prefill_sample = false;
                    continue;
                };
                let Some(native) = load.native_cache.as_ref() else {
                    any_incomplete = true;
                    complete_prefill_sample = false;
                    continue;
                };
                if load.max_total_num_tokens == 0 || native.max_running_requests == 0 {
                    any_incomplete = true;
                    complete_prefill_sample = false;
                    continue;
                }
                any_stale |= !*fresh;
                num_running_reqs = num_running_reqs.saturating_add(load.num_running_reqs);
                num_waiting_reqs = num_waiting_reqs.saturating_add(load.num_waiting_reqs);
                num_waiting_uncached_tokens = num_waiting_uncached_tokens
                    .saturating_add(native.num_waiting_uncached_tokens);
                num_used_tokens = num_used_tokens.saturating_add(load.num_tokens);
                num_total_tokens = num_total_tokens.saturating_add(native.num_total_tokens);
                max_total_num_tokens =
                    max_total_num_tokens.saturating_add(load.max_total_num_tokens);
                max_running_requests =
                    max_running_requests.saturating_add(native.max_running_requests);
                total_prefill_uncached_tokens = total_prefill_uncached_tokens
                    .saturating_add(native.total_prefill_uncached_tokens);
                total_prefill_input_tokens = total_prefill_input_tokens
                    .zip(native.total_prefill_input_tokens)
                    .map(|(sum, rank)| sum.saturating_add(rank));
                oldest_at = Some(oldest_at.map_or(*at, |oldest: Instant| oldest.min(*at)));

                match smoothed_tps {
                    Some(rate) if rate.is_finite() && *rate > 0.0 => {
                        prefill_throughput_tokens_per_s += rate;
                    }
                    _ => complete_prefill_sample = false,
                }
            }

            let Some(captured_at) = oldest_at else {
                continue;
            };
            let prefill_throughput_tokens_per_s =
                complete_prefill_sample.then_some(prefill_throughput_tokens_per_s);
            let estimated_prefill_queue_ms = prefill_throughput_tokens_per_s
                .map(|rate| 1_000.0 * num_waiting_uncached_tokens as f64 / rate);
            let aggregate = EngineReportedSchedulingLoad {
                num_running_reqs,
                num_waiting_reqs,
                num_waiting_uncached_tokens,
                num_used_tokens,
                num_total_tokens,
                max_total_num_tokens,
                max_running_requests,
                prefill_throughput_tokens_per_s,
                estimated_prefill_queue_ms,
                total_prefill_uncached_tokens,
                total_prefill_input_tokens,
                captured_at,
            };
            if !any_stale && !any_incomplete {
                fresh_workers.insert(url, aggregate);
            } else if any_stale {
                stale_workers.insert(url, aggregate);
            }
        }
        (fresh_workers, stale_workers)
    }

    /// Captures one immutable view for all routing decisions in a request.
    pub fn capture_snapshot(&self, now: Instant) -> EngineReportedLoadSnapshot {
        let mut min_rank_pending = HashMap::new();
        let (native_cache_workers, stale_native_cache_workers) =
            self.partition_native_cache_worker_loads(now);
        EngineReportedLoadSnapshot {
            version: self.version.load(Ordering::Acquire),
            workers: self.fresh_worker_loads(now, &mut min_rank_pending),
            min_rank_pending,
            native_cache_workers,
            stale_native_cache_workers,
        }
    }

    /// Per-worker `num_waiting_uncached_tokens` summed over ranks, keeping the
    /// incomplete workers [`Self::capture_snapshot`] drops; absent until a rank reports.
    pub fn cold_token_readings(&self, now: Instant) -> HashMap<String, ColdTokenReading> {
        let mut observed: HashMap<String, HashMap<u32, (u64, bool)>> = HashMap::new();
        for entry in self.by_rank.iter() {
            let LoadEntry { load, at, .. } = entry.value();
            let Some(native) = load.native_cache.as_ref() else {
                continue;
            };
            if load.max_total_num_tokens == 0 || native.max_running_requests == 0 {
                continue;
            }
            let fresh = now.saturating_duration_since(*at) <= self.freshness;
            observed
                .entry(entry.key().0.clone())
                .or_default()
                .insert(entry.key().1, (native.num_waiting_uncached_tokens, fresh));
        }
        let mut expected: HashMap<String, HashSet<u32>> = HashMap::new();
        for entry in self.expected.iter() {
            expected
                .entry(entry.key().0.clone())
                .or_default()
                .insert(entry.key().1);
        }
        observed
            .into_iter()
            .map(|(url, ranks)| {
                let required: Vec<u32> = match expected.get(&url) {
                    Some(expected_ranks) => expected_ranks.iter().copied().collect(),
                    None => ranks.keys().copied().collect(),
                };
                let mut tokens = 0u64;
                let mut any_stale = false;
                let mut any_missing = false;
                for rank in required {
                    // A missing rank must not discard what the others reported.
                    let Some((rank_tokens, fresh)) = ranks.get(&rank) else {
                        any_missing = true;
                        continue;
                    };
                    tokens = tokens.saturating_add(*rank_tokens);
                    any_stale |= !*fresh;
                }
                let reading = if any_stale {
                    ColdTokenReading::Stale(tokens)
                } else if any_missing {
                    ColdTokenReading::Partial(tokens)
                } else {
                    ColdTokenReading::Fresh(tokens)
                };
                (url, reading)
            })
            .collect()
    }

    /// Drop every rank entry (and the expected mark) for a worker. Called on
    /// worker removal so a re-added worker does not leave stale load behind.
    pub fn forget_worker(&self, url: &str) {
        self.by_rank.retain(|k, _| k.0 != url);
        self.expected.retain(|key| key.0 != url);
        self.version.fetch_add(1, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub fn entry_count(&self) -> usize {
        self.by_rank.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(running: u64, waiting: u64) -> LoadStat {
        LoadStat {
            num_running_reqs: running,
            num_waiting_reqs: waiting,
            num_tokens: 0,
            max_total_num_tokens: 0,
            native_cache: None,
        }
    }

    #[test]
    fn load_wire_rejects_wrong_tag_and_missing_counts() {
        let mut wrong_tag = Vec::new();
        rmp::encode::write_array_len(&mut wrong_tag, 5).unwrap();
        rmp::encode::write_str(&mut wrong_tag, "OtherStat").unwrap();
        for value in [1, 2, 3, 4] {
            rmp::encode::write_u64(&mut wrong_tag, value).unwrap();
        }
        assert!(decode_load_stat(&wrong_tag).is_err());

        let mut missing_count = Vec::new();
        rmp::encode::write_array_len(&mut missing_count, 4).unwrap();
        rmp::encode::write_str(&mut missing_count, "LoadStat").unwrap();
        for value in [1, 2, 3] {
            rmp::encode::write_u64(&mut missing_count, value).unwrap();
        }
        assert!(decode_load_stat(&missing_count).is_err());
    }

    #[test]
    fn load_wire_preserves_the_v3_native_cache_extension_and_accepts_old_short_frames() {
        let mut full = Vec::new();
        rmp::encode::write_array_len(&mut full, 11).unwrap();
        rmp::encode::write_str(&mut full, "LoadStat").unwrap();
        for value in [2, 3, 4, 100] {
            rmp::encode::write_u64(&mut full, value).unwrap();
        }
        rmp::encode::write_nil(&mut full).unwrap();
        for value in [500, 600, 32, 1_000, 2_000] {
            rmp::encode::write_u64(&mut full, value).unwrap();
        }
        let decoded = decode_load_stat(&full).expect("complete extended LoadStat decodes");
        assert_eq!(decoded.num_running_reqs, 2);
        assert_eq!(
            decoded
                .native_cache
                .expect("extension must be retained")
                .num_waiting_uncached_tokens,
            500
        );

        let mut old = Vec::new();
        rmp::encode::write_array_len(&mut old, 6).unwrap();
        rmp::encode::write_str(&mut old, "LoadStat").unwrap();
        for value in [2, 3, 4, 100] {
            rmp::encode::write_u64(&mut old, value).unwrap();
        }
        rmp::encode::write_nil(&mut old).unwrap();
        assert!(
            decode_load_stat(&old)
                .expect("old #34608 four-field frame remains decodable")
                .native_cache
                .is_none(),
            "short frames must never be promoted to complete native monitor data"
        );
    }

    #[test]
    fn sums_queue_depth_across_ranks() {
        let t = EngineReportedLoadTable::new();
        let now = Instant::now();
        t.set("http://w:30000", 0, load(5, 1), now);
        t.set("http://w:30000", 1, load(3, 2), now);
        let fresh = t.capture_snapshot(now);
        // (5+1) + (3+2) = 11
        let load = fresh.fresh_load_for_url("http://w:30000").unwrap();
        assert_eq!(load.num_running_reqs + load.num_waiting_reqs, 11);
    }

    #[test]
    fn stale_entries_are_dropped_from_snapshot() {
        let t = EngineReportedLoadTable::with_freshness(Duration::from_millis(10));
        let old = Instant::now();
        t.set("http://w:30000", 0, load(9, 9), old);
        // A read far in the future sees the entry as stale -> worker absent.
        let later = old + Duration::from_secs(60);
        assert!(t
            .capture_snapshot(later)
            .fresh_load_for_url("http://w:30000")
            .is_none());
    }

    #[test]
    fn forget_worker_clears_all_ranks() {
        let t = EngineReportedLoadTable::new();
        let now = Instant::now();
        t.set("http://w:30000", 0, load(1, 0), now);
        t.set("http://w:30000", 1, load(1, 0), now);
        t.set("http://other:30000", 0, load(1, 0), now);
        t.forget_worker("http://w:30000");
        assert_eq!(t.entry_count(), 1);
        let snapshot = t.capture_snapshot(now);
        assert!(snapshot.fresh_load_for_url("http://w:30000").is_none());
        assert!(snapshot.fresh_load_for_url("http://other:30000").is_some());
    }

    /// A worker with any stale rank is omitted entirely (not summed over only
    /// its fresh ranks), so a partially-silent worker falls back to the
    /// router-side counter instead of looking misleadingly idle.
    #[test]
    fn partial_freshness_excludes_worker() {
        let t = EngineReportedLoadTable::with_freshness(Duration::from_secs(5));
        let now = Instant::now();
        let stale = now - Duration::from_secs(3600);
        t.set("http://w:30000", 0, load(5, 1), now); // fresh
        t.set("http://w:30000", 1, load(9, 9), stale); // stale
        assert!(
            t.capture_snapshot(now)
                .fresh_load_for_url("http://w:30000")
                .is_none(),
            "any stale rank must drop the whole worker from the snapshot"
        );
    }

    #[test]
    fn missing_expected_rank_excludes_worker() {
        let t = EngineReportedLoadTable::new();
        let now = Instant::now();
        t.mark_expected_rank("http://w:30000", 0);
        t.mark_expected_rank("http://w:30000", 1);
        t.set("http://w:30000", 0, load(5, 1), now);
        assert!(
            t.capture_snapshot(now)
                .fresh_load_for_url("http://w:30000")
                .is_none(),
            "an advertised rank without a reading must not produce a partial aggregate"
        );

        t.set("http://w:30000", 1, load(3, 2), now);
        let snapshot = t.capture_snapshot(now);
        let load = snapshot.fresh_load_for_url("http://w:30000").unwrap();
        assert_eq!(load.num_running_reqs + load.num_waiting_reqs, 11);
    }

    #[test]
    fn capture_snapshot_uses_the_earliest_rank_timestamp() {
        let t = EngineReportedLoadTable::new();
        let earlier = Instant::now() - Duration::from_secs(2);
        let later = earlier + Duration::from_secs(1);
        t.set("http://w:30000", 0, load(5, 1), later);
        t.set("http://w:30000", 1, load(3, 2), earlier);
        let now = later + Duration::from_millis(1);
        let snapshot = t.capture_snapshot(now);
        let load = snapshot.fresh_load_for_url("http://w:30000").unwrap();
        assert_eq!(load.num_running_reqs + load.num_waiting_reqs, 11);
        assert_eq!(load.captured_at, earlier);
    }

    #[test]
    fn expected_count_tracks_marked_workers_and_forget() {
        let t = EngineReportedLoadTable::new();
        assert_eq!(t.expected_count(), 0);
        t.mark_expected_rank("http://w:30000", 0);
        t.mark_expected_rank("http://w:30000", 1); // same worker
        t.mark_expected_rank("http://other:30000", 0);
        assert_eq!(t.expected_count(), 2);
        t.forget_worker("http://w:30000");
        assert_eq!(t.expected_count(), 1);
    }

    #[test]
    fn complete_v3_semantic_samples_derive_prefill_queue_time() {
        let t = EngineReportedLoadTable::new();
        let first = Instant::now();
        let second = first + Duration::from_secs(2);
        let mut old = load(2, 3);
        old.num_tokens = 16_000;
        old.max_total_num_tokens = 32_000;
        old.native_cache = Some(NativeCacheRankLoad {
            num_waiting_uncached_tokens: 1_000,
            num_total_tokens: 20_000,
            max_running_requests: 64,
            total_prefill_uncached_tokens: 10_000,
            total_prefill_busy_us: 2_000_000,
            total_prefill_input_tokens: None,
        });
        let mut new = old.clone();
        new.num_tokens = 20_000;
        let native = new
            .native_cache
            .as_mut()
            .expect("test sample has native-cache extension");
        native.num_waiting_uncached_tokens = 4_000;
        native.num_total_tokens = 24_000;
        native.total_prefill_uncached_tokens = 22_000;
        native.total_prefill_busy_us = 4_000_000;

        t.mark_expected_rank("http://w:30000", 0);
        t.set("http://w:30000", 0, old, first);
        t.set("http://w:30000", 0, new, second);

        let snapshot = t.capture_snapshot(second);
        let worker = snapshot
            .fresh_native_cache_load_for_url("http://w:30000")
            .expect("complete fresh rank must be usable");
        assert_eq!(worker.num_waiting_uncached_tokens, 4_000);
        assert_eq!(worker.num_total_tokens, 24_000);
        assert_eq!(worker.max_running_requests, 64);
        assert_eq!(worker.prefill_throughput_tokens_per_s, Some(6_000.0));
        assert_eq!(
            worker.estimated_prefill_queue_ms,
            Some(666.666_666_666_666_6)
        );
    }

    fn native(cold: u64) -> LoadStat {
        let mut stat = load(0, 0);
        stat.max_total_num_tokens = 1;
        stat.native_cache = Some(NativeCacheRankLoad {
            num_waiting_uncached_tokens: cold,
            num_total_tokens: 0,
            max_running_requests: 1,
            total_prefill_uncached_tokens: 0,
            total_prefill_busy_us: 0,
            total_prefill_input_tokens: None,
        });
        stat
    }

    #[test]
    fn cold_token_readings_keep_stale_workers_and_drop_unreported_ones() {
        let t = EngineReportedLoadTable::with_freshness(Duration::from_secs(5));
        let now = Instant::now();
        let stale = now - Duration::from_secs(60);
        for rank in [0, 1] {
            t.mark_expected_rank("http://fresh", rank);
            t.mark_expected_rank("http://stale", rank);
            t.mark_expected_rank("http://partial", rank);
            t.mark_expected_rank("http://stale-partial", rank);
        }
        t.set("http://fresh", 0, native(100), now);
        t.set("http://fresh", 1, native(200), now);
        t.set("http://stale", 0, native(100), now);
        t.set("http://stale", 1, native(900), stale);
        t.set("http://partial", 0, native(100), now);
        t.set("http://stale-partial", 0, native(700), stale);
        t.set("http://legacy", 0, load(1, 1), now);
        let mut warming = native(500);
        warming.max_total_num_tokens = 0;
        t.set("http://warming", 0, warming, now);

        let readings = t.cold_token_readings(now);
        assert_eq!(
            readings.get("http://fresh"),
            Some(&ColdTokenReading::Fresh(300))
        );
        assert_eq!(
            readings.get("http://stale"),
            Some(&ColdTokenReading::Stale(1_000))
        );
        assert_eq!(
            readings.get("http://partial"),
            Some(&ColdTokenReading::Partial(100)),
            "rank 1 never reported; rank 0's backlog must survive"
        );
        assert_eq!(
            readings.get("http://stale-partial"),
            Some(&ColdTokenReading::Stale(700)),
            "a stale rank outranks a missing one"
        );
        assert_eq!(readings.get("http://legacy"), None, "no native extension");
        assert_eq!(readings.get("http://warming"), None, "zero KV capacity");
    }

    #[test]
    fn ema_smooths_prefill_throughput_retains_on_idle_and_resets_on_restart() {
        let t = EngineReportedLoadTable::new();
        let t0 = Instant::now();
        let make = |tokens: u64, busy_us: u64| {
            let mut s = native(50_000);
            let n = s.native_cache.as_mut().unwrap();
            n.total_prefill_uncached_tokens = tokens;
            n.total_prefill_busy_us = busy_us;
            s
        };
        t.mark_expected_rank("http://w:30000", 0);
        // Sample 0: baseline counters (no delta yet).
        t.set("http://w:30000", 0, make(10_000, 1_000_000), t0);
        assert!(t
            .capture_snapshot(t0)
            .fresh_native_cache_load_for_url("http://w:30000")
            .unwrap()
            .prefill_throughput_tokens_per_s
            .is_none());

        // Sample 1: +20,000 tok / 1.0s => seeds EMA at 20,000 tok/s.
        let t1 = t0 + Duration::from_secs(1);
        t.set("http://w:30000", 0, make(30_000, 2_000_000), t1);
        let r1 = t
            .capture_snapshot(t1)
            .fresh_native_cache_load_for_url("http://w:30000")
            .unwrap()
            .prefill_throughput_tokens_per_s
            .unwrap();
        assert!((r1 - 20_000.0).abs() < 1e-6, "got {r1}");

        // Sample 2: 1s short-prompt spike +60,000 tok / 1.0s => EMA = 0.25*60k + 0.75*20k = 30k.
        let t2 = t1 + Duration::from_secs(1);
        t.set("http://w:30000", 0, make(90_000, 3_000_000), t2);
        let r2 = t
            .capture_snapshot(t2)
            .fresh_native_cache_load_for_url("http://w:30000")
            .unwrap()
            .prefill_throughput_tokens_per_s
            .unwrap();
        assert!((r2 - 30_000.0).abs() < 1e-6, "got {r2}");

        // Sample 3: idle tick (counters unchanged) retains EMA 30k instead of dropping to None.
        let t3 = t2 + Duration::from_secs(1);
        t.set("http://w:30000", 0, make(90_000, 3_000_000), t3);
        let r3 = t
            .capture_snapshot(t3)
            .fresh_native_cache_load_for_url("http://w:30000")
            .unwrap()
            .prefill_throughput_tokens_per_s
            .unwrap();
        assert!((r3 - 30_000.0).abs() < 1e-6, "got {r3}");

        // Sample 4: stale snapshot (>5s later) moves worker to stale_native_cache_workers.
        let t_stale = t3 + Duration::from_secs(10);
        let snap_stale = t.capture_snapshot(t_stale);
        assert!(snap_stale
            .fresh_native_cache_load_for_url("http://w:30000")
            .is_none());
        let stale_load = snap_stale
            .stale_native_cache_load_for_url("http://w:30000")
            .expect("stale worker snapshot must be preserved for overload admission");
        assert_eq!(stale_load.num_waiting_uncached_tokens, 50_000);
        assert_eq!(stale_load.captured_at, t3);

        // Sample 5: counters reset (engine restarted) clears stale EMA cleanly.
        let t5 = t_stale + Duration::from_secs(1);
        t.set("http://w:30000", 0, make(1_000, 50_000), t5);
        assert!(t
            .capture_snapshot(t5)
            .fresh_native_cache_load_for_url("http://w:30000")
            .unwrap()
            .prefill_throughput_tokens_per_s
            .is_none());
    }

    #[test]
    fn ema_ignores_micro_sample_jitter_until_min_busy_window_accumulates() {
        let t = EngineReportedLoadTable::new();
        let t0 = Instant::now();
        let make = |tokens: u64, busy_us: u64| {
            let mut s = native(50_000);
            let n = s.native_cache.as_mut().unwrap();
            n.total_prefill_uncached_tokens = tokens;
            n.total_prefill_busy_us = busy_us;
            s
        };
        t.mark_expected_rank("http://w:30000", 0);
        t.set("http://w:30000", 0, make(10_000, 1_000_000), t0);

        // Seed EMA at 20,000 tok/s over a 1.0s busy window.
        let t1 = t0 + Duration::from_secs(1);
        t.set("http://w:30000", 0, make(30_000, 2_000_000), t1);
        let seeded = t
            .capture_snapshot(t1)
            .fresh_native_cache_load_for_url("http://w:30000")
            .unwrap()
            .prefill_throughput_tokens_per_s
            .unwrap();
        assert!((seeded - 20_000.0).abs() < 1e-6, "got {seeded}");

        // 5 ms micro-sample with 1,000 tokens (implied 200,000 tok/s timing jitter)
        // must NOT perturb EMA yet because Δbusy_us < 50,000 us.
        let t2 = t1 + Duration::from_secs(1);
        t.set("http://w:30000", 0, make(31_000, 2_005_000), t2);
        let after_micro = t
            .capture_snapshot(t2)
            .fresh_native_cache_load_for_url("http://w:30000")
            .unwrap()
            .prefill_throughput_tokens_per_s
            .unwrap();
        assert!(
            (after_micro - 20_000.0).abs() < 1e-6,
            "sub-50ms jitter must not perturb EMA, got {after_micro}"
        );

        // Next tick adds 45 ms (+1,000 tokens): cumulative Δbusy_us = 50 ms,
        // Δtokens = 2,000 => combined window rate = 40,000 tok/s,
        // EMA = 0.25 * 40,000 + 0.75 * 20,000 = 25,000 tok/s.
        let t3 = t2 + Duration::from_secs(1);
        t.set("http://w:30000", 0, make(32_000, 2_050_000), t3);
        let after_accum = t
            .capture_snapshot(t3)
            .fresh_native_cache_load_for_url("http://w:30000")
            .unwrap()
            .prefill_throughput_tokens_per_s
            .unwrap();
        assert!(
            (after_accum - 25_000.0).abs() < 1e-6,
            "expected accumulated 50ms window EMA 25,000, got {after_accum}"
        );
    }
}
