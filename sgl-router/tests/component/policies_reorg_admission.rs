// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::time::Instant;

use serde_json::json;
use sgl_router::discovery::{ModelId, WorkerId, WorkerSpec};
use sgl_router::policies_reorg::admission::{
    AdmissionLimits, Decision, EngineAdmission, EngineMetrics,
};
use sgl_router::policies_reorg::power_of_two::PowerOfTwoPolicy;
use sgl_router::policies_reorg::{PickError, PickRequest, Policy, Stage};
use sgl_router::state::load_monitor::engine_reported_load::{
    EngineReportedLoadTable, LoadStat, NativeCacheRankLoad,
};
use sgl_router::workers::Worker;

fn engine() -> Arc<Worker> {
    Arc::new(Worker::new(WorkerSpec {
        id: WorkerId("w".into()),
        url: "http://w".into(),
        mode: Stage::Plain,
        model_ids: vec![ModelId("m".into())],
        ..Default::default()
    }))
}

fn report(running: u64, waiting: u64, kv_tokens: u64, pending: u64) -> LoadStat {
    LoadStat {
        num_running_reqs: running,
        num_waiting_reqs: waiting,
        num_tokens: kv_tokens,
        max_total_num_tokens: 1000,
        native_cache: Some(NativeCacheRankLoad {
            num_waiting_uncached_tokens: pending,
            num_total_tokens: kv_tokens,
            max_running_requests: 100,
            total_prefill_uncached_tokens: 0,
            total_prefill_busy_us: 0,
            total_prefill_input_tokens: None,
        }),
    }
}

fn reject(name: &str) -> Decision {
    Decision::Reject(name.into())
}

#[test]
fn limits_are_flat_optional_fields() {
    let limits: AdmissionLimits =
        serde_json::from_value(json!({"max_inflight_requests": 4, "max_kv_usage": 0.9})).unwrap();
    assert_eq!(
        limits,
        AdmissionLimits {
            max_inflight_requests: Some(4),
            max_kv_usage: Some(0.9),
            ..Default::default()
        }
    );
    assert_eq!(
        serde_json::from_value::<AdmissionLimits>(json!({})).unwrap(),
        AdmissionLimits::default()
    );
    assert!(serde_json::from_value::<AdmissionLimits>(json!({"max_in_flight": 4})).is_err());
}

#[test]
fn each_count_caps_its_metric_and_fails_open_when_unknown() {
    let engine = engine();
    let known = EngineMetrics {
        waiting_requests: Some(1),
        pending_prefill_tokens: Some(90),
        inflight_requests: 2,
        ..Default::default()
    };
    let unknown = EngineMetrics {
        inflight_requests: 2,
        ..Default::default()
    };
    let limit = |field: &str, max| {
        let mut limits = AdmissionLimits::default();
        *match field {
            "max_waiting_requests" => &mut limits.max_waiting_requests,
            "max_pending_prefill_tokens" => &mut limits.max_pending_prefill_tokens,
            "max_inflight_requests" => &mut limits.max_inflight_requests,
            _ => unreachable!(),
        } = Some(max);
        limits
    };
    assert_eq!(
        AdmissionLimits::default().check(&engine, &known).unwrap(),
        Decision::Allow
    );
    for (field, below, at) in [
        ("max_waiting_requests", 2, 1),
        ("max_pending_prefill_tokens", 91, 90),
        ("max_inflight_requests", 3, 2),
    ] {
        let (below, at) = (limit(field, below), limit(field, at));
        assert_eq!(below.check(&engine, &known).unwrap(), Decision::Allow);
        assert_eq!(at.check(&engine, &known).unwrap(), reject(field));
        // Without a report only the router-local in-flight count applies.
        let expected = if field == "max_inflight_requests" {
            reject(field)
        } else {
            Decision::Allow
        };
        assert_eq!(at.check(&engine, &unknown).unwrap(), expected);
    }
}

#[tokio::test]
async fn metrics_come_from_the_selection_snapshot_and_live_inflight_count() {
    let engine = engine();
    let table = EngineReportedLoadTable::new();
    table.set(&engine.url, 0, report(1, 2, 80, 5), Instant::now());
    let guard = engine.load_guard();
    assert_eq!(
        EngineMetrics::observe(&engine, &table.capture_snapshot(Instant::now())),
        EngineMetrics {
            stage: Stage::Plain,
            running_requests: Some(1),
            running_capacity: Some(100),
            waiting_requests: Some(2),
            kv_tokens: Some(80),
            kv_capacity: Some(1000),
            pending_prefill_tokens: Some(5),
            effective_pending_prefill_tokens: Some(5),
            prefill_throughput_tps: None,
            effective_kv_usage: Some(0.08),
            load_stale: false,
            inflight_requests: 1,
            heavy_inflight: 0,
        }
    );
    drop(guard);
    // Basic reports carry request counts but no KV or pending-prefill tokens.
    let basic = LoadStat {
        native_cache: None,
        ..report(1, 2, 80, 5)
    };
    table.set(&engine.url, 0, basic, Instant::now());
    let metrics = EngineMetrics::observe(&engine, &table.capture_snapshot(Instant::now()));
    assert_eq!(
        (
            metrics.running_requests,
            metrics.kv_tokens,
            metrics.pending_prefill_tokens
        ),
        (Some(1), None, None)
    );

    let mut policy = PowerOfTwoPolicy::new(table.clone());
    policy.admission = Arc::new(AdmissionLimits {
        max_running_usage: Some(0.02),
        max_kv_usage: Some(0.1),
        ..Default::default()
    });
    let engines = [engine];
    let model = ModelId("m".into());
    let request = PickRequest::new(&model, Stage::Plain, 10);
    // Capacities are 100 running requests and 1000 KV tokens.
    for (running, kv_tokens, rejection) in [
        (1, 100, Some("max_kv_usage")),
        (1, 99, None),
        (2, 0, Some("max_running_usage")),
    ] {
        table.set(
            &engines[0].url,
            0,
            report(running, 0, kv_tokens, 0),
            Instant::now(),
        );
        let result = policy.pick(&engines, &request).await;
        match rejection {
            None => assert!(result.is_ok()),
            Some(reason) => assert!(matches!(
                result,
                Err(PickError::NoAdmissibleEngine(rejected))
                    if rejected.len() == 1 && rejected[0].reason == reason
            )),
        }
    }
}

#[test]
fn usages_admit_below_the_share_and_fail_open_without_capacity() {
    let limits = AdmissionLimits {
        max_running_usage: Some(0.9),
        max_kv_usage: Some(0.9),
        ..Default::default()
    };
    let metrics = |running, kv_tokens, capacity: Option<u64>| EngineMetrics {
        running_requests: Some(running),
        running_capacity: capacity.map(|_| 10),
        kv_tokens: Some(kv_tokens),
        kv_capacity: capacity,
        ..Default::default()
    };
    let check = |m| limits.check(&engine(), &m).unwrap();
    assert_eq!(check(metrics(8, 899, Some(1000))), Decision::Allow);
    assert_eq!(
        check(metrics(9, 0, Some(1000))),
        reject("max_running_usage")
    );
    assert_eq!(check(metrics(0, 900, Some(1000))), reject("max_kv_usage"));
    assert_eq!(check(metrics(9, 900, None)), Decision::Allow);
    let kv = |share, kv_tokens| {
        let limits = AdmissionLimits {
            max_kv_usage: Some(share),
            ..Default::default()
        };
        let metrics = EngineMetrics {
            kv_tokens: Some(kv_tokens),
            kv_capacity: Some(100),
            ..Default::default()
        };
        limits.check(&engine(), &metrics).unwrap()
    };
    // A full share still admits one more request below it, whatever its size.
    assert_eq!(kv(1.0, 99), Decision::Allow);
    assert_eq!(kv(1.0, 100), reject("max_kv_usage"));
    // `0.07 * 100.0` rounds above 7; the boundary still rejects exactly at the share.
    assert_eq!(kv(0.07, 6), Decision::Allow);
    assert_eq!(kv(0.07, 7), reject("max_kv_usage"));
}

#[test]
fn validation_rejects_out_of_range_usages_and_zero_counts() {
    for bad in [
        json!({"max_kv_usage": 1.5}),
        json!({"max_running_usage": 0.0}),
        json!({"max_waiting_requests": 0}),
        json!({"max_pending_prefill_tokens": 0}),
        json!({"max_inflight_requests": 0}),
    ] {
        let limits: AdmissionLimits = serde_json::from_value(bad.clone()).unwrap();
        assert!(limits.validate().is_err(), "accepted {bad}");
    }
    let ok: AdmissionLimits =
        serde_json::from_value(json!({"max_kv_usage": 1.0, "max_inflight_requests": 1})).unwrap();
    assert!(ok.validate().is_ok());
}

#[test]
fn group_limits_override_defaults_field_by_field() {
    let defaults = AdmissionLimits {
        max_inflight_requests: Some(64),
        max_kv_usage: Some(0.95),
        ..Default::default()
    };
    let group = AdmissionLimits {
        max_kv_usage: Some(0.9),
        max_waiting_requests: Some(8),
        ..Default::default()
    };
    assert_eq!(
        group.or(&defaults),
        AdmissionLimits {
            max_inflight_requests: Some(64),
            max_kv_usage: Some(0.9),
            max_waiting_requests: Some(8),
            ..Default::default()
        }
    );
}

#[test]
fn prefill_queue_ms_uses_measured_throughput_or_cold_floor_and_inflight_overlay() {
    let engine = Arc::new(Worker::new(WorkerSpec {
        id: WorkerId("p1".into()),
        url: "http://p1".into(),
        mode: Stage::Prefill,
        model_ids: vec![ModelId("m".into())],
        bootstrap_port: Some(8998),
        ..Default::default()
    }));
    let table = EngineReportedLoadTable::new();

    // Without any fresh LoadStat, queue time is unknown (fails open).
    let empty_metrics = EngineMetrics::observe(&engine, &table.capture_snapshot(Instant::now()));
    assert_eq!(empty_metrics.effective_prefill_queue_ms(23_000.0, None), None);

    // Cold state (no measured throughput yet): 69_000 waiting tokens / 23_000 tok/s = 3000 ms.
    let t0 = Instant::now();
    table.set(&engine.url, 0, report(1, 2, 100, 69_000), t0);
    let cold_metrics = EngineMetrics::observe(&engine, &table.capture_snapshot(t0));
    assert_eq!(
        cold_metrics.effective_prefill_queue_ms(23_000.0, None),
        Some(3_000.0)
    );

    // Measured throughput above floor (46_000 tok/s): 69_000 / 46_000 = 1500 ms.
    let t1 = t0 + std::time::Duration::from_secs(1);
    let mut s1 = report(1, 2, 100, 69_000);
    s1.native_cache
        .as_mut()
        .unwrap()
        .total_prefill_uncached_tokens = 46_000;
    s1.native_cache.as_mut().unwrap().total_prefill_busy_us = 1_000_000;
    table.set(&engine.url, 0, s1, t1);
    let measured = EngineMetrics::observe(&engine, &table.capture_snapshot(t1));
    assert_eq!(measured.prefill_throughput_tps, Some(46_000.0));
    assert_eq!(
        measured.effective_prefill_queue_ms(23_000.0, None),
        Some(1_500.0)
    );
}

#[test]
fn two_tier_prefill_queue_cuts_cold_and_preserves_warm_cache_hits() {
    use sgl_router::policies_reorg::admission::RequestAdmissionContext;

    let prefill = Arc::new(Worker::new(WorkerSpec {
        id: WorkerId("p1".into()),
        url: "http://p1".into(),
        mode: Stage::Prefill,
        model_ids: vec![ModelId("m".into())],
        bootstrap_port: Some(8998),
        ..Default::default()
    }));
    let limits = AdmissionLimits {
        spillover_prefill_queue_ms: Some(2_500.0),
        max_prefill_queue_ms: Some(6_000.0),
        min_prefill_throughput_tps: Some(23_000.0),
        ..Default::default()
    };
    let metrics = |pending: u64| EngineMetrics {
        stage: Stage::Prefill,
        effective_pending_prefill_tokens: Some(pending),
        ..Default::default()
    };
    let cold = RequestAdmissionContext {
        is_warm_cache_hit: false,
        is_heavy: false,
    };
    let warm = RequestAdmissionContext {
        is_warm_cache_hit: true,
        is_heavy: false,
    };

    // 46_000 / 23_000 = 2000 ms (< spillover): both cold and warm admitted.
    assert_eq!(
        limits
            .check_with_request(&prefill, &metrics(46_000), cold)
            .unwrap(),
        Decision::Allow
    );
    assert_eq!(
        limits
            .check_with_request(&prefill, &metrics(46_000), warm)
            .unwrap(),
        Decision::Allow
    );

    // 69_000 / 23_000 = 3000 ms (in [spillover, hard)): cold rejected, warm preserved.
    assert_eq!(
        limits
            .check_with_request(&prefill, &metrics(69_000), cold)
            .unwrap(),
        reject("prefill_queue_spillover")
    );
    assert_eq!(
        limits
            .check_with_request(&prefill, &metrics(69_000), warm)
            .unwrap(),
        Decision::Allow
    );

    // 138_000 / 23_000 = 6000 ms (>= hard): both rejected with hard overload.
    assert_eq!(
        limits
            .check_with_request(&prefill, &metrics(138_000), cold)
            .unwrap(),
        reject("prefill_queue_hard")
    );
    assert_eq!(
        limits
            .check_with_request(&prefill, &metrics(138_000), warm)
            .unwrap(),
        reject("prefill_queue_hard")
    );
}

#[test]
fn decode_kv_usage_interlock_gates_only_decode_stage() {
    let prefill = Arc::new(Worker::new(WorkerSpec {
        id: WorkerId("p1".into()),
        url: "http://p1".into(),
        mode: Stage::Prefill,
        model_ids: vec![ModelId("m".into())],
        bootstrap_port: Some(8998),
        ..Default::default()
    }));
    let decode = Arc::new(Worker::new(WorkerSpec {
        id: WorkerId("d1".into()),
        url: "http://d1".into(),
        mode: Stage::Decode,
        model_ids: vec![ModelId("m".into())],
        ..Default::default()
    }));
    let limits = AdmissionLimits {
        max_decode_kv_usage: Some(0.80),
        ..Default::default()
    };

    let prefill_high_kv = EngineMetrics {
        stage: Stage::Prefill,
        kv_tokens: Some(950),
        kv_capacity: Some(1_000),
        ..Default::default()
    };
    assert_eq!(
        limits.check(&prefill, &prefill_high_kv).unwrap(),
        Decision::Allow
    );

    let decode_below = EngineMetrics {
        stage: Stage::Decode,
        kv_tokens: Some(799),
        kv_capacity: Some(1_000),
        ..Default::default()
    };
    assert_eq!(
        limits.check(&decode, &decode_below).unwrap(),
        Decision::Allow
    );

    let decode_at = EngineMetrics {
        stage: Stage::Decode,
        kv_tokens: Some(800),
        kv_capacity: Some(1_000),
        ..Default::default()
    };
    assert_eq!(
        limits.check(&decode, &decode_at).unwrap(),
        reject("decode_kv_usage")
    );
}

#[tokio::test]
async fn cache_aware_spillover_preserves_warm_prefix_owner_and_rejects_cold_miss() {
    use sgl_router::config::{AffinityConfig, AffinityMode};
    use sgl_router::policies_reorg::cache_aware::{CacheAwarePolicy, CacheSource};
    use sgl_router::state::kv_events::{
        compute_block_hashes, BlockSizeOracle, HashTree, KvWorkerId, RadixTreePrefixProvider,
    };

    let w1 = Arc::new(Worker::new(WorkerSpec {
        id: WorkerId("p1".into()),
        url: "http://p1".into(),
        mode: Stage::Prefill,
        model_ids: vec![ModelId("m".into())],
        bootstrap_port: Some(8998),
        ..Default::default()
    }));
    let warm_tokens: [u32; 4] = [10, 20, 30, 40];
    let cold_tokens: [u32; 4] = [99, 98, 97, 96];

    let tree = Arc::new(HashTree::new());
    let oracle = BlockSizeOracle::new();
    oracle.try_set(1).unwrap();
    let hashes = compute_block_hashes(&warm_tokens, 1);
    tree.insert(&KvWorkerId::new(w1.url.clone(), 0), None, &hashes);
    let cache = Arc::new(CacheSource::Local(RadixTreePrefixProvider::new(
        tree, oracle,
    )));

    let table = EngineReportedLoadTable::new();
    // 69_000 / 23_000 = 3000 ms -> between spillover (2500 ms) and hard (6000 ms).
    table.set(&w1.url, 0, report(1, 1, 100, 69_000), Instant::now());

    let mut policy = CacheAwarePolicy::new(
        cache,
        table.clone(),
        AffinityConfig {
            mode: AffinityMode::Prefer,
            cache_affinity_min_matched_tokens: Some(1),
            ..Default::default()
        },
    )
    .unwrap();
    policy.admission = Arc::new(AdmissionLimits {
        spillover_prefill_queue_ms: Some(2_500.0),
        max_prefill_queue_ms: Some(6_000.0),
        min_prefill_throughput_tps: Some(23_000.0),
        ..Default::default()
    });

    let model = ModelId("m".into());
    let engines = [Arc::clone(&w1)];

    // Warm prefix hit bypasses the cold spillover tier.
    let warm_req = PickRequest {
        token_ids: Some(&warm_tokens),
        ..PickRequest::new(&model, Stage::Prefill, 4)
    };
    let warm_pick = policy.pick(&engines, &warm_req).await.unwrap();
    assert_eq!(warm_pick.engine.id, w1.id);

    // Cold request (no prefix hit) is shed at the spillover tier.
    let cold_req = PickRequest {
        token_ids: Some(&cold_tokens),
        ..PickRequest::new(&model, Stage::Prefill, 4)
    };
    let cold_err = policy.pick(&engines, &cold_req).await.unwrap_err();
    assert!(
        matches!(
            cold_err,
            PickError::NoAdmissibleEngine(ref reasons)
                if reasons.iter().any(|r| r.reason == "prefill_queue_spillover")
        ),
        "expected prefill_queue_spillover, got {cold_err:?}"
    );

    // Once queue hits 6000 ms (138_000 tokens), even warm requests hit the hard tier.
    table.set(&w1.url, 0, report(1, 2, 100, 138_000), Instant::now());
    let hard_err = policy.pick(&engines, &warm_req).await.unwrap_err();
    assert!(
        matches!(
            hard_err,
            PickError::NoAdmissibleEngine(ref reasons)
                if reasons.iter().any(|r| r.reason == "prefill_queue_hard")
        ),
        "expected prefill_queue_hard, got {hard_err:?}"
    );
}

#[test]
fn validation_rejects_invalid_queue_ms_decode_kv_and_heavy_limits() {
    for bad in [
        json!({"max_decode_kv_usage": 0.0}),
        json!({"max_decode_kv_usage": 1.2}),
        json!({"spillover_prefill_queue_ms": 0.0}),
        json!({"max_prefill_queue_ms": -100.0}),
        json!({"min_prefill_throughput_tps": 0.0}),
        json!({"spillover_prefill_queue_ms": 6000.0, "max_prefill_queue_ms": 6000.0}),
        json!({"spillover_prefill_queue_ms": 7000.0, "max_prefill_queue_ms": 6000.0}),
        json!({"heavy_req_min_tokens": 0}),
        json!({"heavy_req_min_images": 0}),
        json!({"heavy_req_max_per_worker": 0}),
        json!({"heavy_req_max_pool": 0}),
        json!({"overload_retry_after_secs": 0}),
    ] {
        let limits: AdmissionLimits = serde_json::from_value(bad.clone()).unwrap();
        assert!(limits.validate().is_err(), "accepted {bad}");
    }
    let ok: AdmissionLimits = serde_json::from_value(json!({
        "max_decode_kv_usage": 0.80,
        "spillover_prefill_queue_ms": 2500.0,
        "max_prefill_queue_ms": 6000.0,
        "min_prefill_throughput_tps": 23000.0,
        "heavy_req_min_tokens": 300000,
        "heavy_req_min_images": 30,
        "heavy_req_max_per_worker": 1,
        "heavy_req_max_pool": 2,
        "overload_retry_after_secs": 2
    }))
    .unwrap();
    assert!(ok.validate().is_ok());
    assert!(ok.has_heavy_gate());
    assert!(ok.is_heavy_request(300_000, 0));
    assert!(ok.is_heavy_request(100, 30));
    assert!(!ok.is_heavy_request(299_999, 29));
}
