// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use crate::config::{LoadBasedMetric, LoadBasedTokenGate};
use crate::policies::admission::CandidateLoads;
use crate::policies::scoring::{EligibilityFilter, ScoringPolicy};
use crate::policies::SelectionContext;
use crate::workers::Worker;
use std::sync::Arc;

/// Prefers the least-loaded candidate; `select()` is the blanket impl's.
#[derive(Debug, Clone, Copy)]
pub struct LoadBasedPolicy {
    metric: LoadBasedMetric,
    token_slack: u64,
    token_tie_band: u64,
}

impl Default for LoadBasedPolicy {
    fn default() -> Self {
        Self::with_metric(LoadBasedMetric::default())
    }
}

impl LoadBasedPolicy {
    /// Ranks by request count (`--load-based-metric requests`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Ranks by the configured load unit, with the default token gate.
    pub fn with_metric(metric: LoadBasedMetric) -> Self {
        let gate = LoadBasedTokenGate::default();
        Self {
            metric,
            token_slack: gate.slack,
            token_tie_band: gate.tie_band,
        }
    }

    /// Sets the request-count gate used by `tokens`.
    pub fn with_token_gate(mut self, gate: LoadBasedTokenGate) -> Self {
        self.token_slack = gate.slack;
        self.token_tie_band = gate.tie_band;
        self
    }

    /// `tokens` ranking: workers whose request count exceeds the minimum by
    /// more than `token_slack` are ineligible; among the rest the fewest
    /// pending tokens wins, and loads within `token_tie_band` tie and rank by
    /// request count. Workers still tied after that are picked at random (see
    /// `selector`).
    fn token_scores(&self, counts: &[u64], tokens: &[u64]) -> Vec<f32> {
        let min_count = counts.iter().copied().min().unwrap_or(0);
        let eligible: Vec<bool> = (counts.iter())
            .map(|&c| c <= min_count.saturating_add(self.token_slack))
            .collect();
        let eligible_tokens = || {
            (0..tokens.len())
                .filter(|&i| eligible[i])
                .map(|i| tokens[i])
        };
        let min_tok = eligible_tokens().min().unwrap_or(0);
        let max_tok = eligible_tokens().max().unwrap_or(0);
        let in_band =
            |i: usize| eligible[i] && tokens[i] <= min_tok.saturating_add(self.token_tie_band);
        let band_min_count = (0..counts.len())
            .filter(|&i| in_band(i))
            .map(|i| counts[i])
            .min()
            .unwrap_or(min_count);
        let count_span = self.token_slack.max(1) as f64;
        let tok_span = (max_tok - min_tok).max(1) as f64;
        (0..counts.len())
            .map(|i| {
                if in_band(i) {
                    let d = (counts[i] - band_min_count) as f64;
                    if d == 0.0 {
                        1.0
                    } else {
                        (0.9 - 0.3 * (d / count_span).min(1.0)) as f32
                    }
                } else if eligible[i] {
                    (0.1 + 0.4 * (1.0 - (tokens[i] - min_tok) as f64 / tok_span)) as f32
                } else {
                    0.0
                }
            })
            .collect()
    }
}

impl ScoringPolicy for LoadBasedPolicy {
    fn needs_load_snapshot(&self) -> bool {
        true
    }

    fn needs_dispatch_timestamps(&self) -> bool {
        true
    }

    fn needs_token_count(&self) -> bool {
        self.metric == LoadBasedMetric::Tokens
    }

    /// `tokens` breaks ties at random: router replicas see the same stale
    /// engine load, and a shared rotation order sent their bursts to one worker.
    fn random_tie_break(&self) -> bool {
        self.metric == LoadBasedMetric::Tokens
    }

    /// Exposes the `tokens` request-count gate to composed policies.
    fn as_filter(&self) -> Option<&dyn EligibilityFilter> {
        (self.metric == LoadBasedMetric::Tokens).then_some(self as &dyn EligibilityFilter)
    }

    /// `1.0` for the least loaded down to `0.0` for the most, min-max scaled to
    /// the CURRENT fleet -- relative, not absolute, so it cannot saturate:
    /// `1 - load/256` reads a busy fleet as all-`0.0`, tied inside
    /// `TIE_EPSILON`, so the term dies exactly when load matters most.
    ///
    /// Purely a preference: "everybody is busy" is not a reason to refuse to
    /// route, so this term never constrains. Capacity is `--filter`'s job.
    fn scores(&self, workers: &[Arc<Worker>], ctx: &SelectionContext<'_>) -> Vec<f32> {
        let lookup = CandidateLoads::new(ctx.load_snapshot(), workers.iter());
        let counts: Vec<u64> = (workers.iter())
            .map(|w| lookup.score_load(w) as u64)
            .collect();
        if self.metric == LoadBasedMetric::Tokens {
            let tokens: Vec<u64> = (workers.iter())
                .map(|w| lookup.pending_prefill_tokens(w))
                .collect();
            return self.token_scores(&counts, &tokens);
        }
        min_max_scores(counts)
    }
}

/// Keeps workers whose request count is within `token_slack` of the minimum.
impl EligibilityFilter for LoadBasedPolicy {
    fn keep(&self, workers: &[Arc<Worker>], ctx: &SelectionContext<'_>) -> Vec<bool> {
        let lookup = CandidateLoads::new(ctx.load_snapshot(), workers.iter());
        let counts: Vec<u64> = (workers.iter())
            .map(|w| lookup.score_load(w) as u64)
            .collect();
        let min_count = counts.iter().copied().min().unwrap_or(0);
        (counts.into_iter())
            .map(|c| c <= min_count.saturating_add(self.token_slack))
            .collect()
    }
}

/// `1.0` for the lowest load down to `0.0` for the highest.
fn min_max_scores(loads: Vec<u64>) -> Vec<f32> {
    let lo = loads.iter().min().copied().unwrap_or(0);
    let span = (loads.iter().max().copied().unwrap_or(0) - lo) as f64;
    // `max(1.0)` is exact: a zero span means every `l - lo` is zero too.
    let score = |l: u64| (1.0 - (l - lo) as f64 / span.max(1.0)) as f32;
    loads.into_iter().map(score).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
    use crate::policies::scoring::argmax::TIE_EPSILON;
    use crate::policies::Policy;
    use crate::state::load_monitor::engine_reported_load::{
        EngineReportedLoadSnapshot, EngineReportedSchedulingLoad, EngineReportedWorkerLoad,
    };
    use std::collections::HashMap;
    use std::time::Instant;

    fn worker(id: &str) -> Arc<Worker> {
        Arc::new(Worker::new(WorkerSpec {
            id: WorkerId(id.into()),
            url: format!("http://{id}:30000"),
            mode: WorkerMode::Plain,
            model_ids: vec![ModelId("tiny".into())],
            ..Default::default()
        }))
    }

    #[test] // upstream's, retargeted from `pick_min_load` onto blanket `select`
    fn empty_returns_none() {
        let m = ModelId("tiny".into());
        let ctx = SelectionContext::new(&m, None);
        assert!(LoadBasedPolicy::new().select(&[], &ctx).is_none());
    }

    /// `select()` alone CANNOT detect a broken score: ARGMAX breaks a tie on
    /// load, so a constant `scores()` still lands on the minimum and that arm
    /// passes for the wrong reason. Ranking is therefore asserted on the vector
    /// itself, strictly outside `TIE_EPSILON` so a saturating curve cannot hide
    /// in the tie band -- what `300,900` is for. NaN needs its own arm because
    /// no ORDERING sees it: it makes every comparison false, which on `0,0` is
    /// the expected answer. Upstream's `picks_lowest_active_load` goes under
    /// rule 4 -- the unique-minimum 2-worker case, which `0,1` subsumes.
    #[test]
    fn scores_rank_strictly_by_load_and_the_choice_lands_on_the_minimum() {
        let model = ModelId("tiny".into());
        let (ctx, p) = (SelectionContext::new(&model, None), LoadBasedPolicy::new());
        for spec in ["0,1", "2,1,0", "1,0,1", "0,0", "5,2,9,2", "300,900"] {
            let loads: Vec<usize> = spec.split(',').map(|s| s.parse().unwrap()).collect();
            let ws: Vec<Arc<Worker>> = (0..loads.len()).map(|i| worker(&format!("w{i}"))).collect();
            let _held: Vec<_> = (ws.iter().zip(&loads))
                .flat_map(|(w, n)| (0..*n).map(move |_| w.load_guard()))
                .collect();
            let scores = p.scores(&ws, &ctx);
            for (i, j) in (0..loads.len()).flat_map(|i| (0..loads.len()).map(move |j| (i, j))) {
                let ok = (scores[i] > scores[j] + TIE_EPSILON, scores[i].is_nan());
                assert_eq!(ok, (loads[i] < loads[j], false), "{spec} scored {scores:?}");
            }
            let got = p
                .select(&ws, &ctx)
                .expect("non-empty")
                .router_inflight_load();
            assert_eq!(got, *loads.iter().min().expect("non-empty"), "{spec}");
        }
    }

    #[test]
    fn request_snapshot_overrides_later_router_active_load() {
        let model = ModelId("tiny".into());
        let w0 = worker("w0");
        let w1 = worker("w1");
        // After the request snapshot, local counters say w0 is lighter.
        // The policy must still preserve the frozen Engine Load ordering.
        let _after_snapshot: Vec<_> = (0..10).map(|_| w1.load_guard()).collect();
        let snapshot = EngineReportedLoadSnapshot::from_workers(
            23,
            HashMap::from([
                (
                    w0.url.clone(),
                    EngineReportedWorkerLoad {
                        num_running_reqs: 50,
                        num_waiting_reqs: 0,
                        num_tokens: 0,
                        max_total_num_tokens: 0,
                        captured_at: Instant::now(),
                    },
                ),
                (
                    w1.url.clone(),
                    EngineReportedWorkerLoad {
                        num_running_reqs: 1,
                        num_waiting_reqs: 0,
                        num_tokens: 0,
                        max_total_num_tokens: 0,
                        captured_at: Instant::now(),
                    },
                ),
            ]),
        );
        let ctx = SelectionContext::new(&model, None).with_load_snapshot(&snapshot);
        let workers = vec![Arc::clone(&w0), Arc::clone(&w1)];

        assert_eq!(
            LoadBasedPolicy::new().select(&workers, &ctx).unwrap().id,
            w1.id,
            "load-based scoring must use the request snapshot before local active-load"
        );
    }

    #[test]
    fn recent_dispatches_after_snapshot_change_load_based_choice() {
        let model = ModelId("tiny".into());
        let w0 = worker("w0");
        let w1 = worker("w1");
        let captured_at = Instant::now();
        let snapshot = EngineReportedLoadSnapshot::from_workers(
            37,
            HashMap::from([
                (
                    w0.url.clone(),
                    EngineReportedWorkerLoad {
                        num_running_reqs: 0,
                        num_waiting_reqs: 0,
                        num_tokens: 0,
                        max_total_num_tokens: 0,
                        captured_at,
                    },
                ),
                (
                    w1.url.clone(),
                    EngineReportedWorkerLoad {
                        num_running_reqs: 1,
                        num_waiting_reqs: 0,
                        num_tokens: 0,
                        max_total_num_tokens: 0,
                        captured_at,
                    },
                ),
            ]),
        );
        let _after_snapshot = [w0.timestamped_load_guard(1), w0.timestamped_load_guard(1)];
        let ctx = SelectionContext::new(&model, None).with_load_snapshot(&snapshot);
        let workers = vec![Arc::clone(&w0), Arc::clone(&w1)];

        assert_eq!(
            LoadBasedPolicy::new().select(&workers, &ctx).unwrap().id,
            w1.id,
            "dispatches newer than Engine Load must correct its queue depth"
        );
    }

    #[test]
    fn dispatches_before_snapshot_are_not_double_counted() {
        let model = ModelId("tiny".into());
        let w0 = worker("w0");
        let w1 = worker("w1");
        // w0 has 2 in-flight requests already reflected in its snapshot (running=2);
        // they must not be added on top of running=2 (which would make w0 look
        // like 4 and beat w1's 3).
        let _before_snapshot = [w0.timestamped_load_guard(1), w0.timestamped_load_guard(1)];
        std::thread::sleep(std::time::Duration::from_millis(5));
        let captured_at = Instant::now();
        let snapshot = EngineReportedLoadSnapshot::from_workers(
            41,
            HashMap::from([
                (
                    w0.url.clone(),
                    EngineReportedWorkerLoad {
                        num_running_reqs: 2,
                        num_waiting_reqs: 0,
                        num_tokens: 0,
                        max_total_num_tokens: 0,
                        captured_at,
                    },
                ),
                (
                    w1.url.clone(),
                    EngineReportedWorkerLoad {
                        num_running_reqs: 3,
                        num_waiting_reqs: 0,
                        num_tokens: 0,
                        max_total_num_tokens: 0,
                        captured_at,
                    },
                ),
            ]),
        );
        let ctx = SelectionContext::new(&model, None).with_load_snapshot(&snapshot);
        let workers = vec![Arc::clone(&w0), Arc::clone(&w1)];

        assert_eq!(
            LoadBasedPolicy::new().select(&workers, &ctx).unwrap().id,
            w0.id,
            "slots already covered by the snapshot must not be added again"
        );
    }

    /// When a worker's HTTP/tokenizer layer stalls before requests enter its
    /// scheduler, the scheduler keeps publishing 0 waiting / 0 running and
    /// advancing `captured_at` (which clears `slots_acquired_since`). Flooring
    /// `score_load` by this router's own in-flight count stops the stalled
    /// worker from bypassing the request-count gate and becoming a traffic
    /// black hole.
    #[test]
    fn stalled_frontend_worker_reporting_zero_load_is_gated_by_router_inflight_floor() {
        let model = ModelId("tiny".into());
        let stalled = worker("w0");
        let healthy = worker("w1");
        // Router already has 20 in-flight requests stuck before w0's scheduler.
        let _stuck: Vec<_> = (0..20)
            .map(|_| stalled.timestamped_load_guard(10_000))
            .collect();
        std::thread::sleep(std::time::Duration::from_millis(5));
        // A fresh heartbeat arrives after those dispatches: w0's scheduler still
        // reports 0 reqs / 0 tokens while w1 has 5 reqs / 100K tokens.
        let fresh_at = Instant::now();
        let snapshot = EngineReportedLoadSnapshot::from_native_cache_workers(
            73,
            HashMap::from([
                (stalled.url.clone(), native(0, 0, fresh_at)),
                (healthy.url.clone(), native(5, 100_000, fresh_at)),
            ]),
        );
        let ctx = SelectionContext::new(&model, None).with_load_snapshot(&snapshot);
        let ws = vec![Arc::clone(&stalled), Arc::clone(&healthy)];

        // Token metric: 20 > 5 + slack(8), so w0 is excluded despite 0 reported tokens.
        assert_eq!(
            pick_gated(8, 16_384, &ws, &ctx),
            healthy.id,
            "router in-flight floor must exclude a stalled worker reporting 0"
        );
        // Request metric: w0's floored count (20) exceeds w1's (5).
        assert_eq!(
            LoadBasedPolicy::new().select(&ws, &ctx).unwrap().id,
            healthy.id
        );
    }

    #[test]
    fn incomplete_snapshot_uses_frozen_local_active_fallback() {
        let model = ModelId("tiny".into());
        let w0 = worker("w0");
        let w1 = worker("w1");
        let _local_load = [w0.load_guard(), w0.load_guard()];
        let snapshot = EngineReportedLoadSnapshot::from_workers(
            43,
            HashMap::from([(
                w0.url.clone(),
                EngineReportedWorkerLoad {
                    num_running_reqs: 0,
                    num_waiting_reqs: 0,
                    num_tokens: 0,
                    max_total_num_tokens: 0,
                    captured_at: Instant::now(),
                },
            )]),
        );
        let ctx = SelectionContext::new(&model, None).with_load_snapshot(&snapshot);
        let workers = vec![Arc::clone(&w0), Arc::clone(&w1)];

        assert_eq!(
            LoadBasedPolicy::new().select(&workers, &ctx).unwrap().id,
            w1.id,
            "a partial Engine Load set must not mix engine and local gauges"
        );
    }

    fn native(waiting_reqs: u64, waiting_tokens: u64, at: Instant) -> EngineReportedSchedulingLoad {
        EngineReportedSchedulingLoad {
            num_running_reqs: 0,
            num_waiting_reqs: waiting_reqs,
            num_waiting_uncached_tokens: waiting_tokens,
            num_used_tokens: 0,
            num_total_tokens: 0,
            max_total_num_tokens: 1_000_000,
            max_running_requests: 64,
            prefill_throughput_tokens_per_s: None,
            estimated_prefill_queue_ms: None,
            total_prefill_uncached_tokens: 0,
            total_prefill_input_tokens: None,
            captured_at: at,
        }
    }

    fn pick(metric: LoadBasedMetric, ws: &[Arc<Worker>], ctx: &SelectionContext<'_>) -> WorkerId {
        LoadBasedPolicy::with_metric(metric)
            .select(ws, ctx)
            .expect("non-empty")
            .id
            .clone()
    }

    /// Router-local path: two 20K prompts outweigh five 3K prompts under
    /// `tokens`, but not under `requests`.
    #[test]
    fn tokens_metric_ranks_local_inflight_by_prompt_tokens() {
        let model = ModelId("tiny".into());
        let ctx = SelectionContext::new(&model, None);
        let ws = vec![worker("w0"), worker("w1")];
        let _heavy: Vec<_> = (0..2)
            .map(|_| ws[0].timestamped_load_guard(20_000))
            .collect();
        let _light: Vec<_> = (0..5)
            .map(|_| ws[1].timestamped_load_guard(3_000))
            .collect();

        assert_eq!(pick(LoadBasedMetric::Tokens, &ws, &ctx), ws[1].id);
        assert_eq!(pick(LoadBasedMetric::Requests, &ws, &ctx), ws[0].id);
    }

    /// The same example on the engine path: `num_waiting_uncached_tokens`
    /// decides under `tokens`, the request count under `requests`.
    #[test]
    fn tokens_metric_ranks_native_samples_by_waiting_uncached_tokens() {
        let model = ModelId("tiny".into());
        let ws = vec![worker("w0"), worker("w1")];
        let at = Instant::now();
        let snapshot = EngineReportedLoadSnapshot::from_native_cache_workers(
            51,
            HashMap::from([
                (ws[0].url.clone(), native(2, 40_000, at)),
                (ws[1].url.clone(), native(5, 15_000, at)),
            ]),
        );
        let ctx = SelectionContext::new(&model, None).with_load_snapshot(&snapshot);

        assert_eq!(pick(LoadBasedMetric::Tokens, &ws, &ctx), ws[1].id);
        assert_eq!(pick(LoadBasedMetric::Requests, &ws, &ctx), ws[0].id);
    }

    #[test]
    fn tokens_dispatched_after_the_sample_are_added_to_it() {
        let model = ModelId("tiny".into());
        let ws = vec![worker("w0"), worker("w1")];
        let snapshot = EngineReportedLoadSnapshot::from_native_cache_workers(
            53,
            HashMap::from([
                (ws[0].url.clone(), native(0, 10_000, Instant::now())),
                (ws[1].url.clone(), native(0, 40_000, Instant::now())),
            ]),
        );
        let _after = ws[0].timestamped_load_guard(50_000);
        let ctx = SelectionContext::new(&model, None).with_load_snapshot(&snapshot);

        assert_eq!(
            pick(LoadBasedMetric::Tokens, &ws, &ctx),
            ws[1].id,
            "10_000 reported + 50_000 unreported outweighs 40_000"
        );
    }

    /// Snapshot whose engine counters put `ws[0]` at a 6.4% cold ratio.
    fn snapshot_with_cold_ratio(
        ws: &[Arc<Worker>],
        input_tokens: Option<u64>,
    ) -> EngineReportedLoadSnapshot {
        use crate::workers::cold_ratio::COLD_RATIO_WINDOW_TOKENS;
        let engine_uncached = COLD_RATIO_WINDOW_TOKENS * 64 / 1000;
        ws[0].prefill_cold_ratio(0, input_tokens.map(|_| 0));
        ws[0].prefill_cold_ratio(engine_uncached, input_tokens);
        let at = Instant::now();
        EngineReportedLoadSnapshot::from_native_cache_workers(
            57,
            HashMap::from([
                (
                    ws[0].url.clone(),
                    EngineReportedSchedulingLoad {
                        total_prefill_uncached_tokens: engine_uncached,
                        total_prefill_input_tokens: input_tokens,
                        ..native(0, 0, at)
                    },
                ),
                (ws[1].url.clone(), native(2, 0, at)),
            ]),
        )
    }

    /// Low load: a fresh 100K prompt on a 93.6%-hit worker is ~6.4K cold
    /// tokens, inside the tie band, so the request count decides.
    #[test]
    fn tokens_dispatched_after_the_sample_are_scaled_by_the_cold_ratio() {
        use crate::workers::cold_ratio::COLD_RATIO_WINDOW_TOKENS;
        let model = ModelId("tiny".into());
        let ws = vec![worker("w0"), worker("w1")];
        let snapshot = snapshot_with_cold_ratio(&ws, Some(COLD_RATIO_WINDOW_TOKENS));
        let _after = ws[0].timestamped_load_guard(100_000);
        let ctx = SelectionContext::new(&model, None).with_load_snapshot(&snapshot);

        assert_eq!(
            pick(LoadBasedMetric::Tokens, &ws, &ctx),
            ws[0].id,
            "6_400 cold tokens tie with 0 inside the band; 1 request beats 2"
        );
    }

    /// The ratio comes from engine counters alone, so traffic this replica
    /// never dispatched (other router replicas) cannot inflate it.
    #[test]
    fn cold_ratio_ignores_this_replicas_dispatch_volume() {
        use crate::workers::cold_ratio::COLD_RATIO_WINDOW_TOKENS;
        let ws = vec![worker("w0"), worker("w1")];
        snapshot_with_cold_ratio(&ws, Some(COLD_RATIO_WINDOW_TOKENS));
        drop(ws[0].timestamped_load_guard(1_000));
        let engine_uncached = COLD_RATIO_WINDOW_TOKENS * 64 / 1000;
        let ratio = ws[0].prefill_cold_ratio(engine_uncached, Some(COLD_RATIO_WINDOW_TOKENS));
        assert!((ratio - 0.064).abs() < 1e-9, "{ratio}");
    }

    /// An engine without the input counter leaves in-flight tokens raw.
    #[test]
    fn engine_without_the_input_counter_keeps_raw_inflight_tokens() {
        let model = ModelId("tiny".into());
        let ws = vec![worker("w0"), worker("w1")];
        let snapshot = snapshot_with_cold_ratio(&ws, None);
        let _after = ws[0].timestamped_load_guard(100_000);
        let ctx = SelectionContext::new(&model, None).with_load_snapshot(&snapshot);

        assert_eq!(
            pick(LoadBasedMetric::Tokens, &ws, &ctx),
            ws[1].id,
            "100_000 raw tokens fall outside the band, so the idle worker wins"
        );
    }

    #[test]
    fn tokens_dispatched_before_the_sample_are_not_double_counted() {
        let model = ModelId("tiny".into());
        let ws = vec![worker("w0"), worker("w1")];
        let _before = ws[0].timestamped_load_guard(50_000);
        std::thread::sleep(std::time::Duration::from_millis(5));
        let at = Instant::now();
        let snapshot = EngineReportedLoadSnapshot::from_native_cache_workers(
            55,
            HashMap::from([
                (ws[0].url.clone(), native(0, 10_000, at)),
                (ws[1].url.clone(), native(0, 40_000, at)),
            ]),
        );
        let ctx = SelectionContext::new(&model, None).with_load_snapshot(&snapshot);

        assert_eq!(
            pick(LoadBasedMetric::Tokens, &ws, &ctx),
            ws[0].id,
            "the sample already covers the earlier dispatch"
        );
    }

    #[test]
    fn partial_native_coverage_ranks_every_candidate_by_local_tokens() {
        let model = ModelId("tiny".into());
        let ws = vec![worker("w0"), worker("w1")];
        // Only w0 has a sample, and it says w0 is idle; mixing it with w1's
        // local count would prefer w0. Both must use local tokens instead.
        let snapshot = EngineReportedLoadSnapshot::from_native_cache_workers(
            57,
            HashMap::from([(ws[0].url.clone(), native(0, 0, Instant::now()))]),
        );
        let _w0 = ws[0].timestamped_load_guard(90_000);
        let _w1 = ws[1].timestamped_load_guard(10_000);
        let ctx = SelectionContext::new(&model, None).with_load_snapshot(&snapshot);

        assert_eq!(pick(LoadBasedMetric::Tokens, &ws, &ctx), ws[1].id);
    }

    fn pick_gated(
        slack: u64,
        tie_band: u64,
        ws: &[Arc<Worker>],
        ctx: &SelectionContext<'_>,
    ) -> WorkerId {
        LoadBasedPolicy::with_metric(LoadBasedMetric::Tokens)
            .with_token_gate(LoadBasedTokenGate { slack, tie_band })
            .select(ws, ctx)
            .expect("non-empty")
            .id
            .clone()
    }

    /// A worker with hundreds of requests parked in bootstrap can report few
    /// tokens; the request-count gate must keep it from winning on tokens alone.
    #[test]
    fn a_congested_worker_is_not_picked_for_reporting_few_tokens() {
        let model = ModelId("tiny".into());
        let ws = vec![worker("w0"), worker("w1")];
        let at = Instant::now();
        let snapshot = EngineReportedLoadSnapshot::from_native_cache_workers(
            59,
            HashMap::from([
                (ws[0].url.clone(), native(500, 1_000, at)), // stuck: many requests, few tokens
                (ws[1].url.clone(), native(2, 100_000, at)),
            ]),
        );
        let ctx = SelectionContext::new(&model, None).with_load_snapshot(&snapshot);

        assert_eq!(
            pick_gated(8, 16_384, &ws, &ctx),
            ws[1].id,
            "gate excludes w0"
        );
        assert_eq!(
            pick_gated(u64::MAX, 16_384, &ws, &ctx),
            ws[0].id,
            "without the gate tokens alone pick the congested worker"
        );
    }

    /// A fused term preferring the gated worker cannot score it back in.
    #[test]
    fn fused_terms_cannot_revive_a_gated_worker() {
        use crate::policies::scoring::FusedScorePolicy;

        #[derive(Debug)]
        struct PreferFirst;
        impl ScoringPolicy for PreferFirst {
            fn scores(&self, workers: &[Arc<Worker>], _: &SelectionContext<'_>) -> Vec<f32> {
                (0..workers.len())
                    .map(|i| if i == 0 { 100.0 } else { 0.0 })
                    .collect()
            }
        }

        let model = ModelId("tiny".into());
        let ws = vec![worker("w0"), worker("w1")];
        let at = Instant::now();
        let snapshot = EngineReportedLoadSnapshot::from_native_cache_workers(
            65,
            HashMap::from([
                (ws[0].url.clone(), native(500, 1_000, at)),
                (ws[1].url.clone(), native(2, 100_000, at)),
            ]),
        );
        let ctx = SelectionContext::new(&model, None).with_load_snapshot(&snapshot);
        let fused = FusedScorePolicy::new(vec![
            (
                Arc::new(LoadBasedPolicy::with_metric(LoadBasedMetric::Tokens)),
                None,
            ),
            (Arc::new(PreferFirst), None),
        ])
        .unwrap();
        assert_eq!(fused.select(&ws, &ctx).unwrap().id, ws[1].id);

        // Without a gating term the other term's preference wins as before.
        let ungated = FusedScorePolicy::new(vec![
            (Arc::new(LoadBasedPolicy::new()), None),
            (Arc::new(PreferFirst), None),
        ])
        .unwrap();
        assert_eq!(ungated.select(&ws, &ctx).unwrap().id, ws[0].id);
    }

    /// Token loads inside the band tie and rank by request count, so a burst
    /// of short requests spreads instead of following one exact minimum.
    #[test]
    fn token_loads_inside_the_tie_band_rank_by_request_count() {
        let model = ModelId("tiny".into());
        let ws = vec![worker("w0"), worker("w1")];
        let at = Instant::now();
        let snapshot = EngineReportedLoadSnapshot::from_native_cache_workers(
            61,
            HashMap::from([
                (ws[0].url.clone(), native(4, 10_000, at)),
                (ws[1].url.clone(), native(0, 20_000, at)),
            ]),
        );
        let ctx = SelectionContext::new(&model, None).with_load_snapshot(&snapshot);

        assert_eq!(
            pick_gated(8, 16_384, &ws, &ctx),
            ws[1].id,
            "10K vs 20K tie; fewer requests win"
        );
        assert_eq!(
            pick_gated(8, 0, &ws, &ctx),
            ws[0].id,
            "no band: fewest tokens win"
        );
    }

    /// `tokens` must break ties at random; the shared `ARGMAX` rotor makes
    /// router replicas walk a tie in the same order.
    #[test]
    fn only_the_tokens_metric_breaks_ties_at_random() {
        let tokens = LoadBasedPolicy::with_metric(LoadBasedMetric::Tokens);
        let requests = LoadBasedPolicy::with_metric(LoadBasedMetric::Requests);
        assert_eq!(
            format!("{:?}", ScoringPolicy::selector(&tokens)),
            "RandomTie"
        );
        assert!(format!("{:?}", ScoringPolicy::selector(&requests)).starts_with("Argmax"));
    }

    /// Randomness stays inside the band: a worker with a clearly larger
    /// backlog is never picked while a lighter one is eligible.
    #[test]
    fn a_worker_outside_the_tie_band_is_never_picked() {
        let model = ModelId("tiny".into());
        let ws = vec![worker("w0"), worker("w1"), worker("w2")];
        let at = Instant::now();
        let snapshot = EngineReportedLoadSnapshot::from_native_cache_workers(
            69,
            HashMap::from([
                (ws[0].url.clone(), native(2, 2_000, at)),
                (ws[1].url.clone(), native(2, 10_000, at)),
                (ws[2].url.clone(), native(2, 120_000, at)),
            ]),
        );
        let ctx = SelectionContext::new(&model, None).with_load_snapshot(&snapshot);
        let picked: std::collections::HashSet<_> =
            (0..200).map(|_| pick_gated(8, 16_384, &ws, &ctx)).collect();
        assert_eq!(
            picked,
            std::collections::HashSet::from([ws[0].id.clone(), ws[1].id.clone()])
        );
    }

    #[test]
    fn zero_slack_ranks_by_request_count() {
        let model = ModelId("tiny".into());
        let ws = vec![worker("w0"), worker("w1")];
        let at = Instant::now();
        let snapshot = EngineReportedLoadSnapshot::from_native_cache_workers(
            63,
            HashMap::from([
                (ws[0].url.clone(), native(1, 500_000, at)),
                (ws[1].url.clone(), native(3, 1_000, at)),
            ]),
        );
        let ctx = SelectionContext::new(&model, None).with_load_snapshot(&snapshot);

        assert_eq!(pick_gated(0, 16_384, &ws, &ctx), ws[0].id);
        assert_eq!(pick(LoadBasedMetric::Requests, &ws, &ctx), ws[0].id);
    }

    /// `tokens` needs a token count, never the ids: asking for request tokens
    /// would force a full chat render + encode on every request.
    #[test]
    fn only_the_tokens_metric_asks_for_a_token_count() {
        let tokens = LoadBasedPolicy::with_metric(LoadBasedMetric::Tokens);
        assert!(Policy::needs_token_count(&tokens));
        assert!(!tokens.needs_request_tokens());
        let requests = LoadBasedPolicy::with_metric(LoadBasedMetric::Requests);
        assert!(!Policy::needs_token_count(&requests));
        assert!(!Policy::needs_token_count(&LoadBasedPolicy::new()));
    }

    #[test]
    fn equal_token_load_falls_back_to_request_count() {
        let model = ModelId("tiny".into());
        let ctx = SelectionContext::new(&model, None);
        let ws = vec![worker("w0"), worker("w1")];
        // Plain guards carry no tokens: both workers read 0 tokens.
        let _held = [ws[0].load_guard(), ws[0].load_guard()];

        assert_eq!(pick(LoadBasedMetric::Tokens, &ws, &ctx), ws[1].id);
    }
}
