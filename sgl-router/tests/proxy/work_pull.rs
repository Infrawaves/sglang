// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use crate::common::mock_worker::MockWorker;
use axum::{body::Body, http::Request, Router};
use bytes::Bytes;
use clap::Parser;
use http_body_util::BodyExt;
use serde_json::{json, Value};
use sgl_router::{
    buckets_reorg::{Bucket, BucketGroups, BucketResolver, EngineGroup},
    config::Cli,
    discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec},
    health::circuit_breaker::CircuitBreakerConfig,
    policies::factory::build_registry_with_defaults,
    policies_reorg::admission::{Decision, EngineAdmission, EngineMetrics},
    policies_reorg::power_of_two::PowerOfTwoPolicy,
    policies_reorg::PickError,
    proxy::Proxy,
    server::{
        app::build_router,
        app_context::{AppContext, ChatRouting},
    },
    state::kv_events::{
        compute_block_hashes, BlockSizeOracle, HashTree, KvWorkerId, RadixTreePrefixProvider,
    },
    tokenizer::TokenizerRegistry,
    workers::{EngineProfile, Worker, WorkerRegistry},
};
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};
use tower::ServiceExt;

struct Fixture {
    app: Router,
    pull_queue: Arc<sgl_router::state::work_pull::PullQueue>,
    prefill: MockWorker,
    decode: MockWorker,
    registry: Arc<WorkerRegistry>,
    tree: Arc<HashTree>,
    block_size: Arc<BlockSizeOracle>,
}
impl Fixture {
    async fn new(lease_ms: u64, max_requests: usize) -> Self {
        Self::with_decode_admission(lease_ms, max_requests, None).await
    }
    async fn with_decode_admission(
        lease_ms: u64,
        max_requests: usize,
        admission: Option<Arc<dyn EngineAdmission>>,
    ) -> Self {
        Self::configured(lease_ms, max_requests, admission, None).await
    }
    async fn configured(
        lease_ms: u64,
        max_requests: usize,
        admission: Option<Arc<dyn EngineAdmission>>,
        tokenizer: Option<&str>,
    ) -> Self {
        Self::with_decode(
            MockWorker::start(vec![]).await,
            true,
            lease_ms,
            max_requests,
            admission,
            tokenizer,
            CircuitBreakerConfig::default(),
        )
        .await
    }
    async fn with_push_fallback(push_fallback: bool) -> Self {
        Self::build(
            MockWorker::start(vec![]).await,
            true,
            1000,
            10,
            None,
            None,
            CircuitBreakerConfig::default(),
            |cfg| cfg.proxy.pull.push_fallback = push_fallback,
        )
        .await
    }
    async fn with_decode(
        decode: MockWorker,
        stream_after_prefill: bool,
        lease_ms: u64,
        max_requests: usize,
        admission: Option<Arc<dyn EngineAdmission>>,
        tokenizer: Option<&str>,
        prefill_breaker: CircuitBreakerConfig,
    ) -> Self {
        Self::build(
            decode,
            stream_after_prefill,
            lease_ms,
            max_requests,
            admission,
            tokenizer,
            prefill_breaker,
            |_| {},
        )
        .await
    }
    #[allow(clippy::too_many_arguments)]
    async fn build(
        decode: MockWorker,
        stream_after_prefill: bool,
        lease_ms: u64,
        max_requests: usize,
        admission: Option<Arc<dyn EngineAdmission>>,
        tokenizer: Option<&str>,
        prefill_breaker: CircuitBreakerConfig,
        tweak: impl FnOnce(&mut sgl_router::config::Config),
    ) -> Self {
        let prefill = MockWorker::start(vec![]).await;
        let mut cfg = Cli::try_parse_from([
            "sgl-router",
            "--model-id",
            "tiny",
            "--worker-urls",
            &prefill.url,
            &decode.url,
            "--no-tokenizer",
            "--chat-routing",
            "reorg",
            "--prefill-dispatch-mode",
            "pull",
            "--pull-control-api-key",
            "pull-test-secret",
        ])
        .unwrap()
        .into_config()
        .unwrap();
        cfg.proxy.pull.offer_timeout_ms = lease_ms;
        cfg.proxy.pull.max_requests = max_requests;
        cfg.proxy.stream_after_prefill = stream_after_prefill;
        cfg.proxy.request_timeout_secs = 3;
        cfg.router_inflight_load.stale_request_timeout_secs = 3;
        if let Some(path) = tokenizer {
            cfg.model.tokenizer_path = Some(path.to_owned());
            // Pull must forward ids even when text forwarding is disabled.
            cfg.model.disable_input_ids_forwarding = true;
        }
        tweak(&mut cfg);
        let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
        let registry = Arc::new(WorkerRegistry::default());
        for (id, url, mode) in [
            ("p", &prefill.url, WorkerMode::Prefill),
            ("d", &decode.url, WorkerMode::Decode),
        ] {
            registry
                .add_with_cb(
                    WorkerSpec {
                        id: WorkerId(id.into()),
                        url: url.clone(),
                        mode,
                        model_ids: vec![ModelId("tiny".into())],
                        bootstrap_port: Some(8997),
                        ..Default::default()
                    },
                    Some(if mode == WorkerMode::Prefill {
                        prefill_breaker.clone()
                    } else {
                        CircuitBreakerConfig::default()
                    }),
                    sgl_router::workers::WireProtocol::default(),
                )
                .unwrap();
        }
        let policies = Arc::new(build_registry_with_defaults(&cfg).unwrap());
        let stale_timeout =
            Duration::from_secs(cfg.router_inflight_load.stale_request_timeout_secs);
        let mut ctx = AppContext::with_router_inflight_load(
            cfg,
            tokenizers,
            Arc::new(Proxy::new(Duration::from_secs(3)).unwrap()),
            registry.clone(),
            policies,
            sgl_router::state::load_monitor::router_inflight_load::RouterInflightLoadRegistry::new(
                Arc::new(sgl_router::state::load_monitor::router_inflight_load::SystemTimeClock),
                stale_timeout,
            ),
        );
        let policy = Arc::new(PowerOfTwoPolicy::new(ctx.engine_reported_load.clone()));
        let mut decode_policy = PowerOfTwoPolicy::new(ctx.engine_reported_load.clone());
        if let Some(admission) = admission {
            decode_policy.admission = admission;
        }
        ctx.chat_routing = ChatRouting::Reorg(HashMap::from([(
            ModelId("tiny".into()),
            BucketResolver::new(vec![Bucket::new(
                "pd",
                BucketGroups::Pd {
                    prefill: EngineGroup::new(policy.clone()),
                    decode: EngineGroup::new(Arc::new(decode_policy)),
                },
            )])
            .unwrap(),
        )]));
        let tree = Arc::new(HashTree::new());
        ctx.radix_tree_prefix_provider = Some(RadixTreePrefixProvider::new(
            tree.clone(),
            ctx.block_size_oracle.clone(),
        ));
        let fixture = Self {
            tree,
            block_size: ctx.block_size_oracle.clone(),
            pull_queue: ctx.pull_queue.clone(),
            app: build_router(Arc::new(ctx)),
            prefill,
            decode,
            registry,
        };
        fixture
            .post(
                "acquire",
                json!({
                    "worker_url": fixture.prefill.url, "worker_epoch": "epoch-1", "dp_rank": 0,
                    "poll_id": "heartbeat", "max_tokens": 0, "max_requests": 1, "wait_ms": 0,
                }),
            )
            .await;
        fixture
    }
    async fn with_cached_peer() -> Self {
        let f = Self::build(
            MockWorker::start(vec![]).await,
            true,
            1000,
            10,
            None,
            None,
            CircuitBreakerConfig::default(),
            |cfg| {
                cfg.proxy.pull.affinity_max_wait_ms = 60_000;
                cfg.proxy.request_timeout_secs = 120;
                cfg.router_inflight_load.stale_request_timeout_secs = 120;
            },
        )
        .await;
        f.block_size.try_set(1).unwrap();
        let url = "http://cached:30000";
        f.registry
            .add(prefill_spec("cached", url, WorkerMode::Prefill))
            .unwrap();
        f.post(
            "acquire",
            json!({
                "worker_url": url, "worker_epoch": "cached-epoch", "dp_rank": 0,
                "poll_id": "hb", "max_tokens": 0, "max_requests": 1, "wait_ms": 0
            }),
        )
        .await;
        f.tree.insert(
            &KvWorkerId::new(url.into(), 0),
            None,
            &compute_block_hashes(&[1, 2, 3], 1),
        );
        f
    }

    async fn poll_uncached(&self, wait_ms: u64) -> Value {
        self.post(
            "acquire",
            json!({
                "worker_url": self.prefill.url, "worker_epoch": "epoch-1", "dp_rank": 0,
                "poll_id": "uncached", "max_tokens": 100, "max_requests": 1, "wait_ms": wait_ms
            }),
        )
        .await
    }

    async fn restart_cached_peer(&self) {
        let heartbeat = self
            .post(
                "acquire",
                json!({
                    "worker_url": "http://cached:30000", "worker_epoch": "new-epoch", "dp_rank": 0,
                    "poll_id": "hb", "max_tokens": 0, "max_requests": 1, "wait_ms": 0
                }),
            )
            .await;
        assert_eq!(heartbeat["status"], "empty");
    }

    fn generate(&self) -> tokio::task::JoinHandle<axum::response::Response> {
        let app = self.app.clone();
        tokio::spawn(async move {
            app.oneshot(request("/generate", json!({"input_ids":[1,2,3], "sampling_params":{"max_new_tokens":1}, "stream":false}))).await.unwrap()
        })
    }
    async fn acquire(&self, poll: &str) -> Value {
        self.acquire_with_limit(poll, 1).await
    }
    async fn acquire_with_limit(&self, poll: &str, max_offered: usize) -> Value {
        self.post(
            "acquire",
            json!({
                "worker_url": self.prefill.url, "worker_epoch": "epoch-1", "dp_rank": 0,
                "poll_id": poll, "max_tokens": 100, "max_requests": 1,
                "max_offered": max_offered, "wait_ms": 500
            }),
        )
        .await
    }
    async fn post(&self, route: &str, body: Value) -> Value {
        let response = self
            .app
            .clone()
            .oneshot(request(&format!("/internal/pull/{route}"), body))
            .await
            .unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 16 * 1024 * 1024)
            .await
            .unwrap();
        assert!(
            status.is_success(),
            "{status}: {}",
            String::from_utf8_lossy(&bytes)
        );
        serde_json::from_slice(&bytes).unwrap()
    }
    fn action(offer: &Value) -> Value {
        json!({"assignment_id":offer["assignment_id"],"worker_epoch":"epoch-1"})
    }
    async fn outcome(&self, offer: &Value, status: u16, body: &str) -> Value {
        let mut value = Self::action(offer);
        value["status_code"] = json!(status);
        value["body"] = json!(body);
        self.post("outcome", value).await
    }
}

#[derive(Debug)]
struct DecodeAdmission(AtomicBool);

impl EngineAdmission for DecodeAdmission {
    fn check(&self, _: &Worker, _: &EngineMetrics) -> Result<Decision, PickError> {
        Ok(if self.0.load(Ordering::Relaxed) {
            Decision::Allow
        } else {
            Decision::Reject("decode full".into())
        })
    }
}

#[tokio::test]
async fn held_reply_limits_cross_router_pause_to_current_window() {
    let f = Fixture::build(
        MockWorker::start(vec![]).await,
        true,
        1000,
        10,
        None,
        None,
        CircuitBreakerConfig::default(),
        |cfg| cfg.proxy.pull.starvation_ms = 500,
    )
    .await;
    let mut poll = json!({
        "worker_url": f.prefill.url, "worker_epoch": "epoch-1", "dp_rank": 0,
        "poll_id": "idle", "max_tokens": 10, "max_requests": 1, "wait_ms": 0
    });
    assert_eq!(f.post("acquire", poll.clone()).await["status"], "empty");
    let client = f.generate();
    poll["poll_id"] = json!("busy");
    poll["max_tokens"] = json!(2);
    poll["wait_ms"] = json!(2000);
    let held = f.post("acquire", poll).await;
    assert_eq!(held["held"], true);
    assert_eq!(held["hold_window_ms"], 500);
    assert!(held["hold_remaining_ms"].as_u64().unwrap() <= 500);
    client.abort();
}

/// Submit two prompts in order with lengths expressed in cache positions.
/// An EAGLE prompt needs one extra token to form its first bigram.
async fn first_cached_offer(bigram: bool, first_len: usize, second_len: usize) -> usize {
    let f = Fixture::new(1000, 10).await;
    f.block_size.try_set(128).unwrap();
    f.block_size.set_bigram(bigram);
    let prompt = |positions| vec![7; positions + usize::from(bigram)];
    let worker = KvWorkerId::new(f.prefill.url.clone(), 0);
    for positions in [100, 128] {
        let hashes = f
            .block_size
            .block_hashes(&prompt(positions), &Default::default())
            .unwrap();
        f.tree.insert(&worker, None, &hashes);
    }
    let submit = |len| {
        f.app.clone().oneshot(request(
            "/generate",
            json!({"input_ids": prompt(len), "stream": false}),
        ))
    };
    let first = submit(first_len);
    let second = submit(second_len);
    tokio::pin!(first, second);
    assert!(futures::poll!(first.as_mut()).is_pending());
    assert!(futures::poll!(second.as_mut()).is_pending());
    let offer = f.post(
        "acquire",
        json!({
            "worker_url": f.prefill.url, "worker_epoch": "epoch-1", "dp_rank": 0,
            "poll_id": "first", "max_tokens": 256, "max_requests": 1, "wait_ms": 0
        }),
    );
    tokio::select! {
        result = offer => result["input_tokens"].as_u64().unwrap() as usize,
        _ = &mut first => panic!("first request ended before commit"),
        _ = &mut second => panic!("second request ended before commit"),
    }
}

#[tokio::test]
async fn equally_cached_prompts_stay_fifo_regardless_of_tail_length() {
    // Both match exactly the first page. Averaging across query blocks
    // scored them as 64 and 127, letting the longer tail jump the queue.
    for bigram in [false, true] {
        assert_eq!(
            first_cached_offer(bigram, 129, 255).await,
            129 + usize::from(bigram)
        );
    }
}

#[tokio::test]
async fn cached_full_page_outranks_a_shorter_partial_match() {
    // Only the 128-position hit can be reused. The earlier 100 positions
    // do not fill a page, even if the cache reports their hash.
    for bigram in [false, true] {
        assert_eq!(
            first_cached_offer(bigram, 100, 129).await,
            129 + usize::from(bigram)
        );
    }
}

#[tokio::test(start_paused = true)]
async fn fitting_poll_deferred_for_affinity_survives_the_no_claim_timeout() {
    let f = Fixture::with_cached_peer().await;
    let client = f.generate();
    tokio::task::yield_now().await;
    assert_eq!(f.poll_uncached(0).await["status"], "empty");
    // Only the request timer advances; the queue's real clock keeps the hit live.
    tokio::time::advance(Duration::from_secs(31)).await;
    tokio::task::yield_now().await;
    assert!(!client.is_finished());
    tokio::time::advance(Duration::from_secs(29)).await;
    tokio::task::yield_now().await;
    assert!(!client.is_finished());
    let response = tokio::time::timeout(Duration::from_secs(31), client)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(response.status(), 503);
    assert_eq!(
        response.headers()["x-router-error-code"],
        "no_prefill_workers_available"
    );
}

#[tokio::test]
async fn new_epoch_at_same_worker_id_refreshes_queued_prefix_hits() {
    let f = Fixture::with_cached_peer().await;
    let client = f.generate();
    tokio::task::yield_now().await;
    assert_eq!(f.poll_uncached(0).await["status"], "empty");

    // A static prefill restarts without a registry or liveness change.
    let url = "http://cached:30000";
    f.tree.clear_worker(&KvWorkerId::new(url.into(), 0));
    f.restart_cached_peer().await;
    assert_eq!(f.poll_uncached(3000).await["status"], "offer");
    client.abort();
}

#[tokio::test(start_paused = true)]
async fn replacement_preserves_time_already_spent_waiting_for_affinity() {
    let f = Fixture::with_cached_peer().await;
    let client = f.generate();
    tokio::task::yield_now().await;
    assert_eq!(f.poll_uncached(0).await["status"], "empty");

    // The refresh after the reset settles the elapsed credit. More than
    // 30 s have passed, but most of that time was spent waiting for cache.
    tokio::time::sleep(Duration::from_secs(24)).await;
    f.tree
        .clear_worker(&KvWorkerId::new("http://cached:30000".into(), 0));
    tokio::time::sleep(Duration::from_secs(7)).await;
    let old = f.poll_uncached(0).await;
    assert_eq!(old["status"], "offer");
    let new = f
        .post(
            "acquire",
            json!({
                "worker_url": f.prefill.url, "worker_epoch": "new", "dp_rank": 0,
                "poll_id": "restarted", "max_tokens": 0, "max_requests": 1, "wait_ms": 0
            }),
        )
        .await;
    assert_eq!(new["status"], "empty");
    tokio::task::yield_now().await;
    assert!(
        !client.is_finished(),
        "rotation discarded elapsed affinity credit"
    );
    let retry = f
        .post(
            "acquire",
            json!({
                "worker_url": f.prefill.url, "worker_epoch": "new", "dp_rank": 0,
                "poll_id": "next", "max_tokens": 100, "max_requests": 1, "wait_ms": 0
            }),
        )
        .await;
    assert_eq!(retry["status"], "offer");
    assert_ne!(retry["request_id"], old["request_id"]);
    client.abort();
}

#[tokio::test(start_paused = true)]
async fn prefix_reset_before_timeout_limits_affinity_credit() {
    check_affinity_credit_after_reset(2).await;
}

#[tokio::test(start_paused = true)]
async fn prefix_reset_after_timeout_retracts_the_unused_extension() {
    check_affinity_credit_after_reset(35).await;
}

async fn check_affinity_credit_after_reset(clear_at: u64) {
    let f = Fixture::with_cached_peer().await;
    let start = tokio::time::Instant::now();
    let client = f.generate();
    tokio::task::yield_now().await;
    assert_eq!(f.poll_uncached(0).await["status"], "empty");
    // No further polls. Once the next 5 s refresh observes a reset, only
    // the wait through that refresh should count toward the extension.
    tokio::time::sleep(Duration::from_secs(clear_at)).await;
    assert!(!client.is_finished());
    f.tree
        .clear_worker(&KvWorkerId::new("http://cached:30000".into(), 0));
    let response = client.await.unwrap();
    let elapsed = start.elapsed();
    assert_eq!(response.status(), 503, "after {elapsed:?}");
    assert_eq!(
        response.headers()["x-router-error-code"],
        "no_prefill_workers_available"
    );
    assert!(
        (30 + clear_at - 1..=30 + clear_at + 6).contains(&elapsed.as_secs()),
        "after {elapsed:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn delayed_kv_reset_drops_stale_affinity_after_epoch_change() {
    let f = Fixture::with_cached_peer().await;
    let client = f.generate();
    tokio::task::yield_now().await;
    assert_eq!(f.poll_uncached(0).await["status"], "empty");

    // The agent heartbeat beats the KV subscriber's reset. The first
    // refresh still sees the old tree, then membership stays unchanged.
    f.restart_cached_peer().await;
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(f.poll_uncached(0).await["status"], "empty");
    f.tree
        .clear_worker(&KvWorkerId::new("http://cached:30000".into(), 0));
    tokio::time::sleep(Duration::from_secs(6)).await;
    assert_eq!(f.poll_uncached(0).await["status"], "offer");
    client.abort();
}

#[tokio::test]
async fn replacement_at_same_url_drops_stale_prefix_affinity() {
    let f = Fixture::with_cached_peer().await;
    let client = f.generate();
    tokio::task::yield_now().await;
    assert_eq!(f.poll_uncached(0).await["status"], "empty");
    let url = "http://cached:30000";
    f.registry.remove(&WorkerId("cached".into()));
    f.tree.clear_worker(&KvWorkerId::new(url.into(), 0));
    f.registry
        .add(prefill_spec("replacement", url, WorkerMode::Prefill))
        .unwrap();
    assert_eq!(f.poll_uncached(3000).await["status"], "offer");
    client.abort();
}

#[tokio::test(start_paused = true)]
async fn insufficient_live_grants_time_out_and_return_quota() {
    let f = Fixture::build(
        MockWorker::start(vec![]).await,
        true,
        1000,
        1,
        None,
        None,
        CircuitBreakerConfig::default(),
        |cfg| {
            cfg.proxy.request_timeout_secs = 120;
            cfg.router_inflight_load.stale_request_timeout_secs = 120;
        },
    )
    .await;
    let client = f.generate();
    tokio::task::yield_now().await;
    for i in 0..3 {
        let reply = f.post("acquire", json!({
            "worker_url": f.prefill.url, "worker_epoch": "epoch-1", "dp_rank": 0,
            "poll_id": format!("small-{i}"), "max_tokens": 2, "max_requests": 1, "wait_ms": 0
        })).await;
        assert_eq!(reply["status"], "empty");
        assert!(!client.is_finished());
        tokio::time::advance(Duration::from_secs(10)).await;
    }
    let response = tokio::time::timeout(Duration::from_secs(1), client)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(response.status(), 503);
    assert_eq!(
        response.headers()["x-router-error-code"],
        "no_prefill_workers_available"
    );
    let next = f.generate();
    assert_eq!(f.acquire("fits").await["status"], "offer");
    next.abort();
}

#[tokio::test]
async fn draining_rejects_fallback_but_keeps_control_plane_open() {
    let f = Fixture::with_push_fallback(true).await;
    let client = f.generate();
    let offer = f.acquire("before-drain").await;
    f.pull_queue.close();
    let response = f.app.clone().oneshot(chat_request()).await.unwrap();
    assert_eq!(response.status(), 503);
    assert_eq!(response.headers()["x-router-error-code"], "pull_draining");
    assert!(f.prefill.captured.lock().unwrap().last_body.is_none());
    let accepted = f.post("accept", Fixture::action(&offer)).await;
    assert_eq!(accepted["status"], "committed");
    assert!(offer["router_instance_id"].is_string());
    assert_eq!(accepted["router_instance_id"], offer["router_instance_id"]);
    let outcome = f.outcome(&offer, 200, "{}").await;
    assert_eq!(outcome["router_instance_id"], offer["router_instance_id"]);
    assert_eq!(client.await.unwrap().status(), 200);
}

#[tokio::test]
async fn large_fleet_pairs_only_matching_versions_before_claim() {
    for size in [32, 64] {
        let f = Fixture::new(1000, 10).await;
        let mut polls = Vec::new();
        for index in 1..size {
            let id = format!("p{index}");
            let url = format!("http://{id}:30000");
            let mut spec = prefill_spec(&id, &url, WorkerMode::Prefill);
            if index != size - 1 {
                spec.version_group = Some("no-peer".into());
            }
            f.registry.add(spec).unwrap();
            let mut poll = json!({
                "worker_url": url, "worker_epoch": "epoch-1", "dp_rank": 0,
                "poll_id": "heartbeat", "max_tokens": 0, "max_requests": 1, "wait_ms": 0
            });
            f.post("acquire", poll.clone()).await;
            poll["max_tokens"] = json!(100);
            poll["poll_id"] = json!("claim");
            polls.push(poll);
        }
        let client = f.generate();
        tokio::task::yield_now().await;
        let mut paired = polls.pop().unwrap();
        for poll in polls {
            assert_eq!(f.post("acquire", poll).await["status"], "empty");
        }
        paired["wait_ms"] = json!(500);
        assert_eq!(f.post("acquire", paired).await["status"], "offer");
        client.abort();
    }
}

#[tokio::test]
async fn restored_prefill_inside_fingerprint_ttl_can_claim_queued_work() {
    let f = Fixture::new(1000, 10).await;
    let second = MockWorker::start(vec![]).await;
    let spec = prefill_spec("p2", &second.url, WorkerMode::Prefill);
    f.registry.add(spec.clone()).unwrap();
    let mut poll = json!({
        "worker_url": second.url, "worker_epoch": "epoch-1", "dp_rank": 0,
        "poll_id": "heartbeat", "max_tokens": 0, "max_requests": 1, "wait_ms": 0
    });
    f.post("acquire", poll.clone()).await;
    // Cache the two-worker fingerprint, then enqueue while only P1 is registered.
    let first = f.generate();
    let probe = f.acquire("seed").await;
    assert_eq!(probe["status"], "offer");
    first.abort();
    let _ = first.await;
    f.registry.remove(&WorkerId("p2".into()));
    let queued = f.generate();
    tokio::time::timeout(Duration::from_millis(500), async {
        while !f
            .pull_queue
            .render_metrics()
            .contains("sgl_router_pull_requests{state=\"waiting\"} 1\n")
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    f.registry.add(spec).unwrap();
    poll["max_tokens"] = json!(100);
    poll["wait_ms"] = json!(2000);
    poll["poll_id"] = json!("restored");
    let offer = f.post("acquire", poll).await;
    assert_eq!(offer["status"], "offer");
    queued.abort();
}

#[tokio::test]
async fn decode_full_does_not_back_off_another_version_group() {
    #[derive(Debug)]
    struct FullPrimary;
    impl EngineAdmission for FullPrimary {
        fn check(&self, worker: &Worker, _: &EngineMetrics) -> Result<Decision, PickError> {
            Ok(if worker.version_group() == Some("spare") {
                Decision::Allow
            } else {
                Decision::Reject("primary decode full".into())
            })
        }
    }

    let f = Fixture::with_decode_admission(1000, 10, Some(Arc::new(FullPrimary))).await;
    let spare = "http://spare:30000";
    for (id, url, mode) in [
        ("p2", spare, WorkerMode::Prefill),
        ("d2", "http://spare:30001", WorkerMode::Decode),
    ] {
        let mut spec = prefill_spec(id, url, mode);
        spec.version_group = Some("spare".into());
        f.registry.add(spec).unwrap();
    }
    let poll = |id: &str, tokens: usize| {
        json!({
            "worker_url": spare, "worker_epoch": "spare", "dp_rank": 0,
            "poll_id": id, "max_tokens": tokens, "max_requests": 1, "wait_ms": 0
        })
    };
    f.post("acquire", poll("heartbeat", 0)).await;
    let client = f.generate();
    assert_eq!(f.acquire("primary").await["retry"], true);
    assert_eq!(f.poll_uncached(0).await["status"], "empty");
    assert_eq!(
        f.post("acquire", poll("spare", 10)).await["status"],
        "offer"
    );
    client.abort();
}

#[tokio::test(start_paused = true)]
async fn admission_failure_does_not_reset_the_no_claim_timeout() {
    let f = Fixture::build(
        MockWorker::start(vec![]).await,
        true,
        1000,
        1,
        Some(Arc::new(DecodeAdmission(AtomicBool::new(false)))),
        None,
        CircuitBreakerConfig::default(),
        |cfg| {
            cfg.proxy.request_timeout_secs = 120;
            cfg.router_inflight_load.stale_request_timeout_secs = 120;
        },
    )
    .await;
    let client = f.generate();
    tokio::time::sleep(Duration::from_secs(20)).await;
    assert_eq!(f.poll_uncached(0).await["retry"], true);
    let response = tokio::time::timeout(Duration::from_secs(11), client)
        .await
        .expect("rejection reset the original 30 s budget")
        .unwrap();
    assert_eq!(
        response.headers()["x-router-error-code"],
        "no_prefill_workers_available"
    );
}

#[tokio::test]
async fn pull_waits_in_router_until_decode_can_admit_the_assignment() {
    let admission = Arc::new(DecodeAdmission(AtomicBool::new(false)));
    let f = Fixture::with_decode_admission(1000, 10, Some(admission.clone())).await;
    let mut client = f.generate();
    assert!(tokio::time::timeout(Duration::from_millis(30), &mut client)
        .await
        .is_err());
    // A full D cannot consume the P's offer: acquisition returns empty and the
    // client request remains queued, with no execution on either worker.
    assert_eq!(f.acquire("full").await["status"], "empty");
    assert!(!client.is_finished());
    assert!(f.prefill.captured.lock().unwrap().last_body.is_none());
    assert!(f.decode.captured.lock().unwrap().last_body.is_none());
    admission.0.store(true, Ordering::Relaxed);
    let offer = f.acquire("available").await;
    assert_eq!(offer["status"], "offer");
    f.post("accept", Fixture::action(&offer)).await;
    f.outcome(&offer, 200, "{}").await;
    assert_eq!(client.await.unwrap().status(), 200);
}
fn request(path: &str, value: Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .header("authorization", "Bearer pull-test-secret")
        .body(Body::from(value.to_string()))
        .unwrap()
}

#[tokio::test]
async fn pull_decode_failure_still_cancels_its_committed_prefill() {
    // P may still be waiting for a D that has already failed. Waiting for
    // P's outcome before forwarding D's error pins its reservation until timeout.
    for wait_for_prefill in [false, true] {
        for incomplete_body in [false, true] {
            let decode = if incomplete_body {
                MockWorker::start_returning_partial_body(axum::http::StatusCode::OK, b"{").await
            } else {
                MockWorker::start_returning_error(
                    axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                    json!({"error": "decode failed"}),
                )
                .await
            };
            let f = Fixture::with_decode(
                decode,
                wait_for_prefill,
                1000,
                10,
                None,
                None,
                CircuitBreakerConfig::default(),
            )
            .await;
            let client = f.generate();
            let offer = f.acquire("poll-1").await;
            f.post("accept", Fixture::action(&offer)).await;
            let response = tokio::time::timeout(Duration::from_secs(1), client)
                .await
                .expect("D failure must not wait for P's outcome")
                .unwrap();
            assert_eq!(response.status(), if incomplete_body { 502 } else { 500 });
            assert_eq!(
                f.post("status", Fixture::action(&offer)).await["status"],
                "cancelled",
                "D failure must cancel P before the client reads the error body"
            );
            let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            if !incomplete_body {
                assert_eq!(
                    serde_json::from_slice::<Value>(&body).unwrap(),
                    json!({"error":"decode failed"})
                );
            }
            assert_eq!(
                f.post("status", Fixture::action(&offer)).await["status"],
                "cancelled"
            );
        }
    }
}

#[tokio::test]
async fn pull_prefill_failures_open_its_breaker_and_stop_its_claims() {
    // Pull outcomes bypassed the proxy's breaker accounting: a P failing
    // every request stayed closed and kept claiming.
    let f = Fixture::new(1000, 10).await;
    for i in 0..3 {
        let client = f.generate();
        let offer = f.acquire(&format!("poll-{i}")).await;
        f.post("accept", Fixture::action(&offer)).await;
        f.outcome(&offer, 502, "{}").await;
        assert_eq!(client.await.unwrap().status(), 502);
    }
    let _queued = f.generate();
    assert_eq!(f.acquire("after").await["status"], "empty");
}

#[tokio::test]
async fn pull_half_open_prefill_replays_its_probe_until_the_outcome() {
    let decode = MockWorker::start(vec![]).await;
    let cooldown = Duration::from_millis(5);
    let f = Fixture::with_decode(
        decode,
        false,
        1000,
        10,
        None,
        None,
        CircuitBreakerConfig {
            cool_down: cooldown,
            ..Default::default()
        },
    )
    .await;
    let prefill = f.registry.get(&WorkerId("p".into())).unwrap();
    let breaker = prefill.breaker.config().unwrap();
    for _ in 0..breaker.threshold.get() {
        prefill.breaker.record_failure();
    }
    tokio::time::sleep(cooldown).await;

    let mut first = f.generate();
    let mut second = f.generate();
    // Both requests must be eligible for P before its probe is in flight.
    tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            let response = f
                .app
                .clone()
                .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
                .await
                .unwrap();
            let metrics = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            if std::str::from_utf8(&metrics)
                .unwrap()
                .contains("sgl_router_pull_requests{state=\"waiting\"} 2\n")
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("both clients should be queued");

    // A half-open P may publish one offer and replay it after a lost response.
    let probe = f.acquire_with_limit("probe", 2).await;
    assert_eq!(probe["status"], "offer");
    let replay = f.acquire_with_limit("probe", 2).await;
    assert_eq!(replay["assignment_id"], probe["assignment_id"]);
    assert_eq!(f.acquire_with_limit("other", 2).await["status"], "empty");
    assert_eq!(
        f.post("accept", Fixture::action(&probe)).await["status"],
        "committed"
    );

    // The permit remains held even after the probe's client reads D's response.
    let (response, queued) = tokio::select! {
        response = &mut first => (response.unwrap(), second),
        response = &mut second => (response.unwrap(), first),
    };
    assert_eq!(response.status(), 200);
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert!(!prefill.breaker.would_allow());
    assert_eq!(f.acquire_with_limit("other", 2).await["status"], "empty");
    assert_eq!(f.outcome(&probe, 200, "{}").await["status"], "completed");
    assert_eq!(prefill.breaker.snapshot().state_code, 0);

    let offer = f.acquire("after-recovery").await;
    assert_eq!(offer["status"], "offer");
    f.post("accept", Fixture::action(&offer)).await;
    f.outcome(&offer, 200, "{}").await;
    assert_eq!(queued.await.unwrap().status(), 200);
}

#[tokio::test]
async fn pull_late_prefill_outcomes_count_once_after_decode_response() {
    let decode = MockWorker::start(vec![]).await;
    let f = Fixture::with_decode(
        decode,
        false,
        1000,
        10,
        None,
        None,
        CircuitBreakerConfig::default(),
    )
    .await;
    let prefill = f.registry.get(&WorkerId("p".into())).unwrap();
    let threshold = prefill.breaker.config().unwrap().threshold.get();
    for count in 1..=threshold {
        let client = f.generate();
        let offer = f.acquire(&format!("poll-{count}")).await;
        assert_eq!(offer["status"], "offer");
        f.post("accept", Fixture::action(&offer)).await;
        let response = client.await.unwrap();
        assert_eq!(response.status(), 200);
        axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();

        // An accepted report still updates health after the client is gone.
        // Retrying it must not count the same upstream failure twice.
        for _ in 0..2 {
            assert_eq!(f.outcome(&offer, 502, "{}").await["status"], "completed");
            assert_eq!(
                prefill.breaker.snapshot().state_code,
                u8::from(count == threshold)
            );
        }
    }
}

#[tokio::test]
async fn pull_late_prefill_outcomes_preserve_worker_metrics() {
    for (status, body, outcome) in [
        (200, "{}", "success"),
        (502, "{}", "error"),
        (429, "{}", "backpressure"),
        (503, "{}", "backpressure"),
        (422, "{}", "client_error"),
        (
            200,
            "data: {\"error\":{\"message\":\"failed\"}}\n\n",
            "error",
        ),
    ] {
        let f = Fixture::with_decode(
            MockWorker::start(vec![]).await,
            false,
            1000,
            10,
            None,
            None,
            CircuitBreakerConfig::default(),
        )
        .await;
        let client = f.generate();
        let offer = f.acquire("late-outcome").await;
        f.post("accept", Fixture::action(&offer)).await;
        let response = client.await.unwrap();
        assert_eq!(response.status(), 200);
        axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        for _ in 0..2 {
            assert_eq!(f.outcome(&offer, status, body).await["status"], "completed");
        }

        // The detached task records one result even after the client body ends.
        // A lost outcome body used to turn every late response into an error.
        let prefix = format!(
            "sgl_router_worker_requests_total{{worker_url=\"{}\",model_id=\"tiny\",mode=\"prefill\",",
            f.prefill.url
        );
        let expected = format!("{prefix}outcome=\"{outcome}\"}} 1");
        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                let response = f
                    .app
                    .clone()
                    .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
                    .await
                    .unwrap();
                let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .unwrap();
                let metrics = std::str::from_utf8(&body).unwrap();
                let recorded: Vec<_> = metrics
                    .lines()
                    .filter(|line| line.starts_with(&prefix))
                    .collect();
                if !recorded.is_empty() {
                    assert_eq!(recorded, vec![expected.as_str()], "P status {status}");
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("the detached prefill task should record its outcome");
    }
}

#[tokio::test]
async fn pull_acquire_from_a_not_yet_registered_worker_is_retryable() {
    // A 400 sent a newly scaled-out prefill into the agent's long 4xx
    // backoff before discovery had registered it.
    let f = Fixture::new(1000, 10).await;
    let response = f
        .app
        .clone()
        .oneshot(request(
            "/internal/pull/acquire",
            json!({"worker_url":"http://unknown:1", "worker_epoch":"epoch-1", "dp_rank":0, "poll_id":"p", "max_tokens":100, "max_requests":1, "wait_ms":0}),
        ))
        .await
        .unwrap();
    assert_eq!(response.status(), 503);
}

#[tokio::test]
async fn pull_dispatches_only_decode_after_commit_and_preserves_pairing() {
    let f = Fixture::new(1000, 10).await;
    let client = f.generate();
    let offer = f.acquire("poll-1").await;
    assert_eq!(offer["status"], "offer");
    let duplicate = f.acquire("poll-1").await;
    assert_eq!(offer["assignment_id"], duplicate["assignment_id"]);
    assert_eq!(offer["body"], duplicate["body"]);
    assert!(f.prefill.captured.lock().unwrap().last_body.is_none());
    assert!(f.decode.captured.lock().unwrap().last_body.is_none());
    assert_eq!(
        f.post("accept", Fixture::action(&offer)).await["status"],
        "committed"
    );
    assert_eq!(
        f.post("accept", Fixture::action(&offer)).await["status"],
        "committed"
    );
    let decode = f.decode.captured_json().await;
    assert_eq!(decode["rid"], offer["request_id"]);
    assert_eq!(decode["bootstrap_room"], offer["body"]["bootstrap_room"]);
    assert_eq!(offer["body"]["stream"], false);
    assert_eq!(offer["body"]["routed_dp_rank"], 0);
    assert_eq!(decode["routed_dp_rank"], 0);
    assert_eq!(decode["disagg_prefill_dp_rank"], 0);
    assert_eq!(f.outcome(&offer, 200, "{}").await["status"], "completed");
    let result = client.await.unwrap();
    assert_eq!(result.status(), 200);
    axum::body::to_bytes(result.into_body(), 1024 * 1024)
        .await
        .unwrap();
    assert_eq!(f.outcome(&offer, 200, "{}").await["status"], "completed");
    assert!(
        f.prefill.captured.lock().unwrap().last_body.is_none(),
        "router must never POST work to P"
    );
}

#[tokio::test]
async fn pull_pairs_a_multi_rank_decode_and_leaves_its_rank_to_decode() {
    // Pull refused every request on an attention-DP decode fleet: such a
    // decode was never a peer, and pinning its rank 0 would bypass decode's
    // own DP balancing.
    let f = Fixture::new(1000, 10).await;
    f.registry.remove(&WorkerId("d".into()));
    f.registry
        .add_with_cb(
            prefill_spec("d", &f.decode.url, WorkerMode::Decode),
            None,
            EngineProfile {
                dp_ranks: 4,
                ..sgl_router::workers::WireProtocol::default().into()
            },
        )
        .unwrap();
    let client = f.generate();
    let offer = f.acquire("poll-1").await;
    assert_eq!(offer["status"], "offer");
    assert_eq!(offer["body"]["routed_dp_rank"], 0);
    f.post("accept", Fixture::action(&offer)).await;
    let decode = f.decode.captured_json().await;
    assert!(decode["routed_dp_rank"].is_null(), "{decode}");
    assert_eq!(decode["disagg_prefill_dp_rank"], 0);
    assert_eq!(decode["bootstrap_room"], offer["body"]["bootstrap_room"]);
    assert!(!f
        .decode
        .captured
        .lock()
        .unwrap()
        .seen
        .contains("x-data-parallel-rank"));
    f.outcome(&offer, 200, "{}").await;
    assert_eq!(client.await.unwrap().status(), 200);
}

#[tokio::test]
async fn pull_prefill_client_error_reaches_client_verbatim() {
    let f = Fixture::new(1000, 10).await;
    let client = f.generate();
    let offer = f.acquire("p").await;
    f.post("accept", Fixture::action(&offer)).await;
    f.outcome(&offer, 422, "{\"error\":\"invalid prompt\"}")
        .await;
    let response = client.await.unwrap();
    assert_eq!(response.status(), 422);
    assert_eq!(
        response.headers()["x-router-error-code"],
        "prefill_request_rejected"
    );
    assert_eq!(
        axum::body::to_bytes(response.into_body(), 1024)
            .await
            .unwrap(),
        "{\"error\":\"invalid prompt\"}"
    );
}

#[tokio::test]
async fn pull_outcome_wire_limit_accounts_for_json_escaping() {
    let f = Fixture::new(1000, 10).await;
    let client = f.generate();
    let offer = f.acquire("escaped").await;
    f.post("accept", Fixture::action(&offer)).await;
    // This valid 3 MiB JSON response becomes >6 MiB when nested in the control
    // message, but still fits the 4 MiB raw outcome contract.
    let body = serde_json::to_string(&"\\".repeat(1500 * 1024)).unwrap();
    assert_eq!(f.outcome(&offer, 200, &body).await["status"], "completed");
    assert_eq!(client.await.unwrap().status(), 200);
}

#[tokio::test(start_paused = true)]
async fn agent_rejections_preserve_the_original_queue_deadline() {
    let f = Fixture::build(
        MockWorker::start(vec![]).await,
        true,
        30_000,
        1,
        None,
        None,
        CircuitBreakerConfig::default(),
        |cfg| {
            cfg.proxy.pull.affinity_max_wait_ms = 0;
            cfg.proxy.request_timeout_secs = 60;
            cfg.router_inflight_load.stale_request_timeout_secs = 60;
        },
    )
    .await;
    let poll = |i, tokens| {
        json!({
            "worker_url": format!("http://peer-{i}:30000"), "worker_epoch": "epoch-1",
            "dp_rank": 0, "poll_id": format!("poll-{i}-{tokens}"), "max_tokens": tokens,
            "max_requests": 1, "wait_ms": 0
        })
    };
    for i in 0..4 {
        f.registry
            .add(prefill_spec(
                &format!("p{i}"),
                &format!("http://peer-{i}:30000"),
                WorkerMode::Prefill,
            ))
            .unwrap();
        f.post("acquire", poll(i, 0)).await;
    }
    let start = tokio::time::Instant::now();
    let client = f.generate();
    tokio::task::yield_now().await;
    // Each peer rejects before commit, e.g. because another router just
    // consumed the capacity it saw when opening the poll.
    for i in 0..4 {
        tokio::time::sleep_until(start + Duration::from_secs(i * 8)).await;
        let offer = f.post("acquire", poll(i, 100)).await;
        assert_eq!(offer["status"], "offer");
        assert_eq!(
            f.post("reject", Fixture::action(&offer)).await["status"],
            "expired"
        );
    }
    let response = tokio::time::timeout_at(start + Duration::from_secs(31), client)
        .await
        .expect("a rejected offer renewed the no-claim budget")
        .unwrap();
    assert!(start.elapsed() >= Duration::from_secs(30));
    assert_eq!(response.status(), 503);
    assert_eq!(
        response.headers()["x-router-error-code"],
        "no_prefill_workers_available"
    );
    // The timed-out request held the only queue slot.
    let next = f.generate();
    assert_eq!(f.acquire("next").await["status"], "offer");
    next.abort();
}

#[tokio::test]
async fn peer_hold_rejection_wakes_the_poll_in_the_next_backfill_window() {
    let f = Fixture::new(1000, 10).await;
    let client = f.generate();
    let first = f.acquire("first").await;
    let mut reject = Fixture::action(&first);
    reject["hold_remaining_ms"] = json!(60);
    let start = std::time::Instant::now();
    assert_eq!(f.post("reject", reject.clone()).await["status"], "expired");
    // A duplicated reject must not replace the original hold with a new backoff.
    reject["hold_remaining_ms"] = json!(500);
    assert_eq!(f.post("reject", reject).await["status"], "expired");
    let second = f
        .post(
            "acquire",
            json!({
                "worker_url": f.prefill.url, "worker_epoch": "epoch-1", "dp_rank": 0,
                "poll_id": "next", "max_tokens": 100, "max_requests": 1, "wait_ms": 160
            }),
        )
        .await;
    assert_eq!(second["status"], "offer");
    assert!(start.elapsed() >= Duration::from_millis(60));
    assert_ne!(second["assignment_id"], first["assignment_id"]);
    client.abort();
}

#[tokio::test]
async fn rejected_offer_backs_off_only_its_claimant() {
    let f = Fixture::with_cached_peer().await;
    let client = f.generate();
    let cached = |id: &str| {
        json!({
            "worker_url": "http://cached:30000", "worker_epoch": "cached-epoch", "dp_rank": 0,
            "poll_id": id, "max_tokens": 100, "max_requests": 1, "wait_ms": 0
        })
    };
    tokio::task::yield_now().await;
    let first = f.post("acquire", cached("first")).await;
    assert_eq!(first["status"], "offer");
    let reject = json!({"assignment_id": first["assignment_id"], "worker_epoch": "cached-epoch"});
    assert_eq!(f.post("reject", reject.clone()).await["status"], "expired");
    tokio::task::yield_now().await;
    assert_eq!(f.post("acquire", cached("retry")).await["status"], "empty");
    let second = f.poll_uncached(0).await;
    assert_eq!(second["status"], "offer");
    assert_ne!(first["assignment_id"], second["assignment_id"]);
    assert_eq!(f.post("accept", reject).await["status"], "expired");
    client.abort();
}

#[tokio::test]
async fn pull_expired_offer_requeues_with_new_request_and_room() {
    let f = Fixture::new(30, 10).await;
    let client = f.generate();
    let first = f.acquire("first").await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(
        f.post("accept", Fixture::action(&first)).await["status"],
        "expired"
    );
    let second = f.acquire("second").await;
    assert_eq!(second["status"], "offer");
    assert_ne!(first["request_id"], second["request_id"]);
    assert_ne!(
        first["body"]["bootstrap_room"],
        second["body"]["bootstrap_room"]
    );
    assert!(f.decode.captured.lock().unwrap().last_body.is_none());
    f.post("accept", Fixture::action(&second)).await;
    f.outcome(&second, 200, "{}").await;
    assert_eq!(client.await.unwrap().status(), 200);
}

#[tokio::test]
async fn pull_epoch_rotation_reassigns_offer_without_failing_the_client() {
    let f = Fixture::new(10_000, 10).await;
    let client = f.generate();
    let first = f.acquire("old-agent").await;
    assert_eq!(first["status"], "offer");
    let second = f
        .post(
            "acquire",
            json!({
                "worker_url": f.prefill.url, "worker_epoch": "epoch-2",
                "dp_rank": 0, "poll_id": "new-agent", "max_tokens": 100,
                "max_requests": 1, "wait_ms": 500
            }),
        )
        .await;
    assert_eq!(second["status"], "offer");
    assert_eq!(
        f.post("accept", Fixture::action(&first)).await["status"],
        "expired"
    );
    assert_ne!(first["assignment_id"], second["assignment_id"]);
    assert_ne!(first["request_id"], second["request_id"]);
    assert_ne!(
        first["body"]["bootstrap_room"],
        second["body"]["bootstrap_room"]
    );
    assert!(!client.is_finished());
    assert!(f.decode.captured.lock().unwrap().last_body.is_none());
    let action = json!({
        "assignment_id": second["assignment_id"], "worker_epoch": "epoch-2"
    });
    assert_eq!(
        f.post("accept", action.clone()).await["status"],
        "committed"
    );
    let decode = f.decode.captured_json().await;
    assert_eq!(decode["rid"], second["request_id"]);
    let mut outcome = action;
    outcome["status_code"] = json!(200);
    outcome["body"] = json!("{}");
    f.post("outcome", outcome).await;
    let response = client.await.unwrap();
    assert_eq!(response.status(), 200);
    axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
}

#[tokio::test]
async fn pull_cancellation_revokes_offer_and_reclaims_queue_budget() {
    let f = Fixture::new(1000, 1).await;
    let client = f.generate();
    let offer = f.acquire("first").await;
    let saturated = f.generate().await.unwrap();
    assert_eq!(saturated.status(), 503);
    assert_eq!(
        saturated.headers()["x-router-error-code"],
        "pull_queue_full"
    );
    let error: Value = serde_json::from_slice(
        &axum::body::to_bytes(saturated.into_body(), 1024)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(error["error"]["message"], "pull queue capacity exhausted");
    client.abort();
    let _ = client.await;
    assert_eq!(
        f.post("accept", Fixture::action(&offer)).await["status"],
        "cancelled"
    );
    let next = f.generate();
    let offer = f.acquire("second").await;
    assert_eq!(offer["status"], "offer");
    next.abort();
}

#[tokio::test]
async fn pull_does_not_replay_committed_work_when_client_is_cancelled() {
    let f = Fixture::new(30, 10).await;
    let client = f.generate();
    let offer = f.acquire("first").await;
    f.post("accept", Fixture::action(&offer)).await;
    client.abort();
    let _ = client.await;
    assert_eq!(
        f.post("status", Fixture::action(&offer)).await["status"],
        "cancelled"
    );
    assert_eq!(f.acquire("second").await["status"], "empty");
}

#[tokio::test]
async fn pull_rejects_unsupported_request_shapes_before_queueing() {
    let f = Fixture::new(1000, 10).await;
    for body in [
        json!({"input_ids":[[1],[2]]}),
        json!({"input_ids":[1],"sampling_params":{"n":2}}),
        json!({"input_ids":[1],"sampling_params":{"n":0}}),
        json!({"input_ids":[1],"sampling_params":{"n":"1"}}),
        json!({"input_ids":[1],"sampling_params":{"beam_width":2}}),
        json!({"input_ids":[1],"sampling_params":{"beam_width":0}}),
        json!({"input_ids":[1],"sampling_params":{"beam_width":"1"}}),
        json!({"input_ids":[1],"sampling_params":[]}),
        json!({"input_ids":[1],"sampling_params":"default"}),
        json!({"input_ids":[1],"session_id":"session"}),
        json!({"input_ids":[1],"session_params":{"id":"session"}}),
        json!({"input_ids":[1],"lora_path":"adapter"}),
        json!({"input_ids":[1],"lora_id":"adapter"}),
        json!({"input_ids":[1],"positional_embed_overrides":{}}),
    ] {
        let response = tokio::time::timeout(
            Duration::from_secs(1),
            f.app.clone().oneshot(request("/generate", body)),
        )
        .await
        .expect("unsupported requests must be rejected before queueing")
        .unwrap();
        assert_eq!(response.status(), 400);
    }
    assert_eq!(f.acquire("empty").await["status"], "empty");
    assert!(f.decode.captured.lock().unwrap().last_body.is_none());

    // Explicit null optional fields are still ordinary single text requests.
    let app = f.app.clone();
    let client = tokio::spawn(async move {
        app.oneshot(request(
            "/generate",
            json!({
                "input_ids":[1], "session_id":null, "session_params":null,
                "lora_path":null, "lora_id":null, "positional_embed_overrides":null,
                "sampling_params":{"n":1, "beam_width":null}, "stream":false,
            }),
        ))
        .await
        .unwrap()
    });
    let offer = f.acquire("null-optionals").await;
    assert_eq!(offer["status"], "offer");
    f.post("accept", Fixture::action(&offer)).await;
    f.outcome(&offer, 200, "{}").await;
    assert_eq!(client.await.unwrap().status(), 200);
}

fn chat_request() -> Request<Body> {
    request(
        "/v1/chat/completions",
        json!({"model":"tiny", "messages":[{"role":"user","content":"hi"}], "stream":false}),
    )
}

#[tokio::test]
async fn scalar_fallback_preserves_push_tokenizer_rules() {
    for disabled in [false, true] {
        let f = Fixture::build(
            MockWorker::start(vec![]).await,
            true,
            1000,
            10,
            None,
            Some("tests/fixtures/tiny_tokenizer.json"),
            CircuitBreakerConfig::default(),
            |cfg| {
                cfg.model.disable_input_ids_forwarding = disabled;
                cfg.proxy.pull.push_fallback = true;
            },
        )
        .await;
        let response = f
            .app
            .clone()
            .oneshot(request(
                "/generate",
                json!({
                    "text":"hello", "sampling_params":{"n":2}
                }),
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        for worker in [&f.prefill, &f.decode] {
            let body = worker.captured_json().await;
            assert_eq!(body["sampling_params"]["n"], 2);
            assert_eq!(body["input_ids"].is_array(), !disabled);
            assert_eq!(body["text"].is_string(), disabled);
        }
    }
}

#[tokio::test]
async fn pull_rewrite_releases_original_body_before_claim() {
    let f = Fixture::build(
        MockWorker::start(vec![]).await,
        true,
        1000,
        10,
        None,
        Some("tests/fixtures/tiny_tokenizer.json"),
        CircuitBreakerConfig::default(),
        |cfg| cfg.model.disable_input_ids_forwarding = false,
    )
    .await;
    let original: Arc<[u8]> = Arc::from(br#"{"text":"hello"}"#.as_slice());
    let owner = Arc::downgrade(&original);
    let req = request("/generate", Value::Null).map(|_| Body::from(Bytes::from_owner(original)));
    let client = tokio::spawn(f.app.clone().oneshot(req));
    tokio::time::timeout(Duration::from_secs(1), async {
        while !f
            .pull_queue
            .render_metrics()
            .contains("sgl_router_pull_requests{state=\"waiting\"} 1\n")
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(
        owner.upgrade().is_none(),
        "queued request retained the text"
    );
    client.abort();
}

#[tokio::test]
async fn pull_push_fallback_serves_what_pull_cannot_through_push() {
    // Pull served only one text /generate prompt: a chat the router did not
    // lower to /generate (always, with --disable-input-ids-forwarding), n>1,
    // multimodal or sessions all failed 400 instead of reaching a prefill.
    let f = Fixture::with_push_fallback(true).await;
    let n2 = json!({"input_ids":[1], "sampling_params":{"n":2}, "stream":false});
    for (name, unservable) in [("chat", chat_request()), ("n=2", request("/generate", n2))] {
        f.prefill.captured.lock().unwrap().last_body = None;
        let response =
            tokio::time::timeout(Duration::from_secs(2), f.app.clone().oneshot(unservable))
                .await
                .expect("a push fallback must not wait for a pull claim")
                .unwrap();
        assert_eq!(response.status(), 200, "{name}");
        assert!(
            f.prefill.captured.lock().unwrap().last_body.is_some(),
            "{name} must reach the prefill through push"
        );
    }
    assert_eq!(f.acquire("nothing-queued").await["status"], "empty");

    // What pull can serve still waits for a claim instead of being pushed.
    f.prefill.captured.lock().unwrap().last_body = None;
    let client = f.generate();
    let offer = f.acquire("pulled").await;
    assert_eq!(offer["status"], "offer");
    assert!(f.prefill.captured.lock().unwrap().last_body.is_none());
    f.post("accept", Fixture::action(&offer)).await;
    f.outcome(&offer, 200, "{}").await;
    assert_eq!(client.await.unwrap().status(), 200);
}

#[tokio::test]
async fn pull_push_fallback_skips_a_prefill_that_refuses_push() {
    // A prefill without --prefill-pull-allow-push rejects push dispatches, so
    // a fallback sent to it failed although another prefill would take it.
    let f = Fixture::with_push_fallback(true).await;
    let refusing = EngineProfile {
        accepts_push: Some(false),
        ..EngineProfile::from(sgl_router::workers::WireProtocol::default())
    };
    f.registry
        .add_with_cb(
            prefill_spec("p", &f.prefill.url, WorkerMode::Prefill),
            None,
            refusing,
        )
        .unwrap();
    let response = f.app.clone().oneshot(chat_request()).await.unwrap();
    assert_eq!(response.status(), 503, "the only prefill refuses push");
    assert!(f.prefill.captured.lock().unwrap().last_body.is_none());

    let accepting = MockWorker::start(vec![]).await;
    let accepts = EngineProfile {
        accepts_push: Some(true),
        ..EngineProfile::from(sgl_router::workers::WireProtocol::default())
    };
    f.registry
        .add_with_cb(
            prefill_spec("p2", &accepting.url, WorkerMode::Prefill),
            None,
            accepts,
        )
        .unwrap();
    let response = f.app.clone().oneshot(chat_request()).await.unwrap();
    assert_eq!(response.status(), 200);
    assert!(accepting.captured.lock().unwrap().last_body.is_some());
    assert!(f.prefill.captured.lock().unwrap().last_body.is_none());
}

#[tokio::test]
async fn pull_without_push_fallback_still_refuses_a_chat_it_cannot_serve() {
    let f = Fixture::with_push_fallback(false).await;
    let response = f.app.clone().oneshot(chat_request()).await.unwrap();
    assert_eq!(response.status(), 400);
    assert!(f.prefill.captured.lock().unwrap().last_body.is_none());
}

#[tokio::test]
async fn pull_requires_exact_text_tokens_before_queueing() {
    let f = Fixture::new(1000, 10).await;
    let response = tokio::time::timeout(
        Duration::from_millis(100),
        f.app
            .clone()
            .oneshot(request("/generate", json!({"text":"中文"}))),
    )
    .await
    .expect("un-tokenizable text must fail before waiting for a worker")
    .unwrap();
    assert_eq!(response.status(), 400);
    let body = axum::body::to_bytes(response.into_body(), 1024)
        .await
        .unwrap();
    assert!(String::from_utf8_lossy(&body).contains("input_ids"));
    assert_eq!(f.acquire("empty").await["status"], "empty");
}

#[tokio::test]
async fn pull_forwards_router_ids_even_when_text_forwarding_is_disabled() {
    // P rejects an engine token count above the router's; forwarding text let a
    // P-side tokenization difference (e.g. one more special token) fail every request.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tokenizer.json");
    let mut tokenizer: Value =
        serde_json::from_slice(&std::fs::read("tests/fixtures/tiny_tokenizer.json").unwrap())
            .unwrap();
    tokenizer["added_tokens"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id":257, "special":false, "content":"中文", "single_word":false,
            "lstrip":false, "rstrip":false, "normalized":true
        }));
    std::fs::write(&path, tokenizer.to_string()).unwrap();
    std::fs::write(dir.path().join("tokenizer_config.json"), "{}").unwrap();
    let f = Fixture::configured(1000, 10, None, Some(path.to_str().unwrap())).await;
    let app = f.app.clone();
    let client = tokio::spawn(async move {
        app.oneshot(request("/generate", json!({"text":"中文中文"})))
            .await
            .unwrap()
    });
    let offer = f
        .post(
            "acquire",
            json!({
                "worker_url":f.prefill.url, "worker_epoch":"epoch-1", "dp_rank":0,
                "poll_id":"exact-text", "max_tokens":2, "max_requests":1, "wait_ms":200
            }),
        )
        .await;
    assert_eq!(offer["status"], "offer");
    assert_eq!(offer["input_tokens"], 2);
    assert_eq!(offer["body"]["input_ids"], json!([257, 257]));
    assert!(offer["body"].get("text").is_none());
    f.post("accept", Fixture::action(&offer)).await;
    f.outcome(&offer, 200, "{}").await;
    assert_eq!(client.await.unwrap().status(), 200);
}

#[tokio::test]
async fn pull_client_deadline_includes_offer_waiting_time() {
    let f = Fixture::new(10_000, 10).await;
    let client = f.generate();
    let offer = f.acquire("first").await;
    let response = tokio::time::timeout(Duration::from_secs(4), client)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(response.status(), 504);
    assert_eq!(
        f.post("accept", Fixture::action(&offer)).await["status"],
        "cancelled"
    );
    assert!(f.decode.captured.lock().unwrap().last_body.is_none());
}

#[tokio::test]
async fn pull_stream_deadline_includes_queue_time_and_cancels_without_body_reads() {
    let decode =
        MockWorker::start_slow_stream(vec!["data: token\n\n"; 1000], Duration::from_millis(10))
            .await;
    let f = Fixture::with_decode(
        decode,
        false,
        10_000,
        10,
        None,
        None,
        CircuitBreakerConfig::default(),
    )
    .await;
    let started = tokio::time::Instant::now();
    let app = f.app.clone();
    let client = tokio::spawn(async move {
        app.oneshot(request(
            "/generate",
            json!({"input_ids":[1,2,3], "sampling_params":{"max_new_tokens":100}, "stream":true}),
        ))
        .await
        .unwrap()
    });
    let offer = f.acquire("stream").await;
    // The request budget is three seconds; spending one waiting for commit
    // must not leave a fresh three seconds for the streaming response.
    tokio::time::sleep(Duration::from_secs(1)).await;
    f.post("accept", Fixture::action(&offer)).await;
    let response = client.await.unwrap();
    assert_eq!(response.status(), 200);
    let mut body = response.into_body();
    let first = body.frame().await.unwrap().unwrap().into_data().unwrap();
    assert_eq!(first, "data: token\n\n");

    // Leave the body unpolled. Cancellation must not depend on a slow client
    // reading the terminal error or dropping its HTTP response.
    tokio::time::sleep_until(started + Duration::from_millis(3300)).await;
    assert_eq!(
        f.post("status", Fixture::action(&offer)).await["status"],
        "cancelled"
    );
    tokio::time::timeout(Duration::from_millis(500), async {
        while f.decode.abort_log.lock().unwrap().is_empty() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("deadline must abort D before the client consumes the body");
    assert_eq!(
        *f.decode.abort_log.lock().unwrap(),
        vec![json!({"rid":offer["request_id"], "abort_all":false})]
    );
    let error = body.collect().await.unwrap_err();
    assert!(error.to_string().contains("stale_request_timeout"));
}

#[tokio::test]
async fn pull_deadline_survives_upstream_eof_with_an_unread_client_body() {
    let decode =
        MockWorker::start_slow_stream(vec!["data: token\n\n"], Duration::from_millis(10)).await;
    let f = Fixture::with_decode(
        decode,
        false,
        10_000,
        10,
        None,
        None,
        CircuitBreakerConfig::default(),
    )
    .await;
    let app = f.app.clone();
    let client = tokio::spawn(async move {
        app.oneshot(request(
            "/generate",
            json!({"input_ids":[1], "stream":true}),
        ))
        .await
        .unwrap()
    });
    let offer = f.acquire("buffered").await;
    f.post("accept", Fixture::action(&offer)).await;
    let response = client.await.unwrap();
    assert_eq!(response.status(), 200);
    // D finishes into the router's buffer. Keep the client body alive and
    // unread, with P still awaiting an outcome, while the router drains.
    f.pull_queue.close();
    tokio::time::timeout(Duration::from_secs(4), f.pull_queue.drained())
        .await
        .expect("an unread response must not retain a request beyond its deadline");
    assert_eq!(
        f.post("status", Fixture::action(&offer)).await["status"],
        "cancelled"
    );
    let error = response.into_body().collect().await.unwrap_err();
    assert!(error.to_string().contains("stale_request_timeout"));
    assert!(
        f.decode.abort_log.lock().unwrap().is_empty(),
        "D already finished normally"
    );
}

#[tokio::test]
async fn pull_wire_contract_works_over_http() {
    let f = Fixture::new(1000, 10).await;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let app = f.app.clone();
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let http = reqwest::Client::new();
    let client = {
        let http = http.clone();
        let base = base.clone();
        tokio::spawn(async move {
            http.post(format!("{base}/generate"))
                .json(&json!({"input_ids":[1,2,3]}))
                .send()
                .await
                .unwrap()
        })
    };
    let offer: Value = http.post(format!("{base}/internal/pull/acquire"))
        .bearer_auth("pull-test-secret")
        .json(&json!({"worker_url":f.prefill.url,"worker_epoch":"epoch-1","dp_rank":0,"poll_id":"wire","max_tokens":100,"max_requests":1,"wait_ms":500}))
        .send().await.unwrap().json().await.unwrap();
    assert_eq!(offer["status"], "offer");
    let commit: Value = http
        .post(format!("{base}/internal/pull/accept"))
        .bearer_auth("pull-test-secret")
        .json(&Fixture::action(&offer))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(commit["status"], "committed");
    // The worker executes the acquired payload locally and reports its response.
    let p_response = http
        .post(format!("{}/generate", f.prefill.url))
        .json(&offer["body"])
        .send()
        .await
        .unwrap();
    let mut outcome = Fixture::action(&offer);
    outcome["status_code"] = json!(p_response.status().as_u16());
    outcome["body"] = json!(p_response.text().await.unwrap());
    assert!(http
        .post(format!("{base}/internal/pull/outcome"))
        .bearer_auth("pull-test-secret")
        .json(&outcome)
        .send()
        .await
        .unwrap()
        .status()
        .is_success());
    assert_eq!(client.await.unwrap().status(), 200);
    server.abort();
}

#[test]
fn pull_configuration_rejects_unsupported_combinations() {
    for (extra, expected) in [
        (
            vec!["--chat-routing", "legacy"],
            "requires --chat-routing reorg",
        ),
        (
            vec!["--chat-routing", "reorg", "--grpc-port", "5000"],
            "does not support gRPC",
        ),
        (
            vec!["--chat-routing", "reorg", "--decode-dispatch-limit", "1"],
            "decode-dispatch-limit",
        ),
        (
            vec!["--chat-routing", "reorg", "--pull-max-bytes", "0"],
            "limits must be positive",
        ),
    ] {
        let mut args = vec![
            "sgl-router",
            "--model-id",
            "tiny",
            "--worker-urls",
            "http://p:3000",
            "--no-tokenizer",
            "--prefill-dispatch-mode",
            "pull",
            "--pull-control-api-key",
            "pull-test-secret",
        ];
        args.extend(extra);
        let error = Cli::try_parse_from(args)
            .unwrap()
            .into_config()
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{error}");
    }
}

#[tokio::test]
async fn pull_replacement_prefill_claims_requests_queued_before_it_joined() {
    // The eligible set was fixed at enqueue, so after a rolling replacement the
    // new prefill's acquire returned empty and the queued request waited out
    // its deadline.
    let f = Fixture::new(1000, 10).await;
    let client = f.generate();
    tokio::time::sleep(Duration::from_millis(100)).await;
    let replacement = MockWorker::start(vec![]).await;
    f.registry
        .add(WorkerSpec {
            id: WorkerId("p2".into()),
            url: replacement.url.clone(),
            mode: WorkerMode::Prefill,
            model_ids: vec![ModelId("tiny".into())],
            bootstrap_port: Some(8997),
            ..Default::default()
        })
        .unwrap();
    f.registry.remove(&WorkerId("p".into()));
    let offer = f
        .post(
            "acquire",
            json!({
                "worker_url": replacement.url, "worker_epoch": "epoch-1", "dp_rank": 0,
                "poll_id": "replacement", "max_tokens": 100, "max_requests": 1,
                "wait_ms": 3000
            }),
        )
        .await;
    assert_eq!(offer["status"], "offer");
    f.post("accept", Fixture::action(&offer)).await;
    f.outcome(&offer, 200, "{}").await;
    assert_eq!(client.await.unwrap().status(), 200);
}

fn prefill_spec(id: &str, url: &str, mode: WorkerMode) -> WorkerSpec {
    WorkerSpec {
        id: WorkerId(id.into()),
        url: url.to_owned(),
        mode,
        model_ids: vec![ModelId("tiny".into())],
        bootstrap_port: Some(8997),
        ..Default::default()
    }
}

#[tokio::test]
async fn pull_requires_a_live_agent_before_a_registered_prefill_is_eligible() {
    let f = Fixture::new(1000, 10).await;
    let replacement = MockWorker::start(vec![]).await;
    f.registry.remove(&WorkerId("p".into()));
    f.registry
        .add(prefill_spec("p2", &replacement.url, WorkerMode::Prefill))
        .unwrap();
    // A healthy push-only worker must not turn an unroutable request into a
    // queued request that can only wait for its deadline.
    let response = tokio::time::timeout(Duration::from_millis(200), f.generate())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(response.status(), 503);
    assert!(f.decode.captured.lock().unwrap().last_body.is_none());

    let heartbeat = f
        .post(
            "acquire",
            json!({
                "worker_url": replacement.url, "worker_epoch": "epoch-1", "dp_rank": 0,
                "poll_id": "heartbeat", "max_tokens": 0, "max_requests": 1, "wait_ms": 0
            }),
        )
        .await;
    assert_eq!(heartbeat["status"], "empty");
    assert!(heartbeat["router_instance_id"].is_string());
    let client = f.generate();
    let offer = f
        .post(
            "acquire",
            json!({
                "worker_url": replacement.url, "worker_epoch": "epoch-1", "dp_rank": 0,
                "poll_id": "with-room", "max_tokens": 100, "max_requests": 1, "wait_ms": 500
            }),
        )
        .await;
    assert_eq!(offer["status"], "offer");
    assert_eq!(offer["router_instance_id"], heartbeat["router_instance_id"]);
    assert_eq!(
        f.post("accept", Fixture::action(&offer)).await["status"],
        "committed"
    );
    f.outcome(&offer, 200, "{}").await;
    assert_eq!(client.await.unwrap().status(), 200);
}

#[tokio::test]
async fn pull_rechecks_the_exact_worker_registration_before_committing() {
    for replace_same_url in [false, true] {
        let f = Fixture::new(1000, 10).await;
        let client = f.generate();
        let old = f.acquire("old").await;
        assert_eq!(old["status"], "offer");
        if replace_same_url {
            // Upsert preserves the breaker; checking only its identity would
            // authorize an offer against a different registered worker object.
            f.registry
                .add(prefill_spec("p", &f.prefill.url, WorkerMode::Prefill))
                .unwrap();
        } else {
            f.registry.remove(&WorkerId("p".into()));
        }
        assert_eq!(
            f.post("accept", Fixture::action(&old)).await["status"],
            "expired"
        );
        assert!(f.decode.captured.lock().unwrap().last_body.is_none());

        let replacement = MockWorker::start(vec![]).await;
        f.registry
            .add(prefill_spec("p2", &replacement.url, WorkerMode::Prefill))
            .unwrap();
        let new = f
            .post(
                "acquire",
                json!({
                    "worker_url": replacement.url, "worker_epoch": "epoch-1", "dp_rank": 0,
                    "poll_id": "replacement", "max_tokens": 100, "max_requests": 1,
                    "wait_ms": 2000
                }),
            )
            .await;
        assert_eq!(new["status"], "offer");
        assert_ne!(new["request_id"], old["request_id"]);
        assert_eq!(
            f.post("accept", Fixture::action(&new)).await["status"],
            "committed"
        );
        f.outcome(&new, 200, "{}").await;
        assert_eq!(client.await.unwrap().status(), 200);
    }
}

#[tokio::test]
async fn pull_rechecks_both_roles_after_in_place_mode_changes() {
    for (id, old_role, new_role) in [
        ("p", WorkerMode::Prefill, WorkerMode::Decode),
        ("d", WorkerMode::Decode, WorkerMode::Prefill),
    ] {
        let f = Fixture::new(1000, 10).await;
        let client = f.generate();
        let offer = f.acquire("original").await;
        let id = WorkerId(id.into());
        assert!(f.registry.set_mode(&id, new_role));
        assert_eq!(
            f.post("accept", Fixture::action(&offer)).await["status"],
            "expired"
        );
        assert!(f.registry.set_mode(&id, old_role));
        let retry = f.acquire("recovered").await;
        assert_eq!(retry["status"], "offer");
        assert_ne!(retry["request_id"], offer["request_id"]);
        assert!(f.decode.captured.lock().unwrap().last_body.is_none());
        client.abort();
    }
}

#[tokio::test]
async fn open_decode_before_accept_reoffers_the_same_client_to_a_healthy_peer() {
    let f = Fixture::new(1500, 10).await;
    let client = f.generate();
    let old = f.acquire("first").await;
    let d = f.registry.get(&WorkerId("d".into())).unwrap();
    for _ in 0..d.breaker.config().unwrap().threshold.get() {
        d.breaker.record_failure();
    }
    let spare = MockWorker::start(vec![]).await;
    f.registry
        .add(prefill_spec("spare", &spare.url, WorkerMode::Decode))
        .unwrap();
    assert_eq!(
        f.post("accept", Fixture::action(&old)).await["status"],
        "expired"
    );
    let next = f.acquire("next").await;
    assert_eq!(next["status"], "offer");
    assert_ne!(old["request_id"], next["request_id"]);
    assert_eq!(
        f.post("accept", Fixture::action(&next)).await["status"],
        "committed"
    );
    f.outcome(&next, 200, "{}").await;
    assert_eq!(client.await.unwrap().status(), 200);
    assert_eq!(spare.captured_json().await["rid"], next["request_id"]);
    assert!(f.decode.captured.lock().unwrap().last_body.is_none());
}

#[tokio::test]
async fn half_open_decode_permit_is_taken_once_at_commit_and_follows_dispatch() {
    for stream in [false, true] {
        let f = Fixture::new(1500, 10).await;
        f.registry
            .add_with_cb(
                prefill_spec("d", &f.decode.url, WorkerMode::Decode),
                Some(CircuitBreakerConfig {
                    threshold: 1.try_into().unwrap(),
                    cool_down: Duration::ZERO,
                }),
                sgl_router::workers::WireProtocol::default(),
            )
            .unwrap();
        let d = f.registry.get(&WorkerId("d".into())).unwrap();
        d.breaker.record_failure();
        // Drive both clients only until their offers are published. D cannot
        // run or complete between the accepts, regardless of machine speed.
        let first = f.app.clone().oneshot(request(
            "/generate",
            json!({"input_ids":[1], "stream":stream}),
        ));
        tokio::pin!(first);
        let a = tokio::select! {
            offer = f.acquire_with_limit("first", 2) => offer,
            _ = &mut first => panic!("first client finished before commit"),
        };
        let second = f.generate();
        let b = f.acquire_with_limit("second", 2).await;
        assert_eq!(a["status"], "offer");
        assert_eq!(b["status"], "offer");
        for _ in 0..2 {
            assert_eq!(
                f.post("accept", Fixture::action(&a)).await["status"],
                "committed"
            );
        }
        assert!(!d.breaker.would_allow());
        assert_eq!(
            f.post("accept", Fixture::action(&b)).await["status"],
            "expired"
        );
        second.abort();
        let _ = second.await;
        // Even a P outcome arriving before D starts must preserve the probe.
        f.outcome(&a, 200, "{}").await;
        assert!(!d.breaker.would_allow());
        let response = first.await.unwrap();
        assert_eq!(response.status(), 200);
        response.into_body().collect().await.unwrap();
        assert_eq!(f.decode.captured_json().await["rid"], a["request_id"]);
        assert_eq!(d.breaker.snapshot().state_code, 0);
    }
}

#[tokio::test]
async fn pull_rechecks_decode_registration_before_committing() {
    for same_url in [false, true] {
        let f = Fixture::new(1000, 10).await;
        let client = f.generate();
        let old = f.acquire("old").await;
        let replacement = MockWorker::start(vec![]).await;
        let target = if same_url { &f.decode } else { &replacement };
        f.registry
            .add(prefill_spec("d", &target.url, WorkerMode::Decode))
            .unwrap();
        assert_eq!(
            f.post("accept", Fixture::action(&old)).await["status"],
            "expired"
        );
        let new = f.acquire("replacement").await;
        assert_eq!(new["status"], "offer");
        assert_ne!(new["request_id"], old["request_id"]);
        assert_ne!(new["body"]["bootstrap_room"], old["body"]["bootstrap_room"]);
        assert!(f.decode.captured.lock().unwrap().last_body.is_none());
        assert_eq!(
            f.post("accept", Fixture::action(&new)).await["status"],
            "committed"
        );
        assert_eq!(target.captured_json().await["rid"], new["request_id"]);
        if !same_url {
            assert!(f.decode.captured.lock().unwrap().last_body.is_none());
        }
        f.registry.remove(&WorkerId("d".into()));
        assert_eq!(
            f.post("accept", Fixture::action(&new)).await["status"],
            "committed"
        );
        f.outcome(&new, 200, "{}").await;
        assert_eq!(client.await.unwrap().status(), 200);
    }
}

#[tokio::test]
async fn repeated_accept_does_not_cancel_committed_work_after_worker_removal() {
    let f = Fixture::new(1000, 10).await;
    let client = f.generate();
    let offer = f.acquire("first").await;
    assert_eq!(
        f.post("accept", Fixture::action(&offer)).await["status"],
        "committed"
    );
    f.registry.remove(&WorkerId("p".into()));
    assert_eq!(
        f.post("accept", Fixture::action(&offer)).await["status"],
        "committed"
    );
    f.outcome(&offer, 200, "{}").await;
    assert_eq!(client.await.unwrap().status(), 200);
}

#[tokio::test]
async fn pull_candidates_refresh_when_decode_returns() {
    // Replacing P while D was down refreshed to an empty set; D coming back
    // left the prefill fleet unchanged, so the new P never became eligible.
    let f = Fixture::new(1000, 10).await;
    let client = f.generate();
    tokio::time::sleep(Duration::from_millis(100)).await;
    let replacement = MockWorker::start(vec![]).await;
    f.registry.remove(&WorkerId("d".into()));
    f.registry
        .add(prefill_spec("p2", &replacement.url, WorkerMode::Prefill))
        .unwrap();
    f.registry.remove(&WorkerId("p".into()));
    tokio::time::sleep(Duration::from_millis(1500)).await;
    f.registry
        .add(prefill_spec("d", &f.decode.url, WorkerMode::Decode))
        .unwrap();
    let offer = f
        .post(
            "acquire",
            json!({
                "worker_url": replacement.url, "worker_epoch": "epoch-1", "dp_rank": 0,
                "poll_id": "after-decode", "max_tokens": 100, "max_requests": 1,
                "wait_ms": 3000
            }),
        )
        .await;
    assert_eq!(offer["status"], "offer");
    f.post("accept", Fixture::action(&offer)).await;
    f.outcome(&offer, 200, "{}").await;
    assert_eq!(client.await.unwrap().status(), 200);
}

#[tokio::test]
async fn pull_candidate_refresh_is_not_postponed_by_repeated_rejections() {
    // Each reject restarted the one-second refresh timer, so an old P that
    // claimed and rejected every 50 ms kept a new P from ever becoming eligible.
    let f = Arc::new(Fixture::new(1000, 10).await);
    let client = f.generate();
    tokio::time::sleep(Duration::from_millis(100)).await;
    let replacement = MockWorker::start(vec![]).await;
    f.registry
        .add(prefill_spec("p2", &replacement.url, WorkerMode::Prefill))
        .unwrap();
    let churn = {
        let f = f.clone();
        tokio::spawn(async move {
            // Cover the three-second poll even at the minimum interval.
            for i in 0..=60 {
                let offer = f
                    .post(
                        "acquire",
                        json!({
                            "worker_url": f.prefill.url, "worker_epoch": "epoch-1",
                            "dp_rank": 0, "poll_id": format!("churn-{i}"),
                            "max_tokens": 100, "max_requests": 1, "wait_ms": 50
                        }),
                    )
                    .await;
                if offer["status"] == "offer" {
                    f.post("reject", Fixture::action(&offer)).await;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
    };
    let offer = f
        .post(
            "acquire",
            json!({
                "worker_url": replacement.url, "worker_epoch": "epoch-1", "dp_rank": 0,
                "poll_id": "new-p", "max_tokens": 100, "max_requests": 1,
                "wait_ms": 3000
            }),
        )
        .await;
    churn.abort();
    assert_eq!(offer["status"], "offer");
    f.post("accept", Fixture::action(&offer)).await;
    f.outcome(&offer, 200, "{}").await;
    assert_eq!(client.await.unwrap().status(), 200);
}

#[tokio::test]
#[ignore = "slow: tokenizes 8 MiB of text in a debug build (~25 s)"]
async fn pull_refuses_at_ingress_a_prompt_too_large_once_it_is_token_ids() {
    // The size check ran on the text body; JSON ids are several bytes per
    // token, so the offer outgrew 15 MiB and failed only after a P claimed it.
    let f = Fixture::configured(1000, 10, None, Some("tests/fixtures/tiny_tokenizer.json")).await;
    let text = "a ".repeat(4 * 1024 * 1024);
    let response = f
        .app
        .clone()
        .oneshot(request("/generate", json!({"text": text})))
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    let empty = f
        .post(
            "acquire",
            json!({
                "worker_url": f.prefill.url, "worker_epoch": "epoch-1", "dp_rank": 0,
                "poll_id": "never", "max_tokens": 100_000_000, "max_requests": 1,
                "wait_ms": 100
            }),
        )
        .await;
    assert_eq!(empty["status"], "empty");
}

#[tokio::test]
#[ignore = "slow: tokenizes 8 MiB of text in a debug build (~25 s)"]
async fn pull_push_fallback_takes_a_prompt_too_large_once_it_is_token_ids() {
    // The fallback checked only the client's body, so a prompt that outgrew
    // the offer limit as token ids still failed 400. Push must get the body
    // the client sent, not pull's rewrite.
    let f = Fixture::build(
        MockWorker::start(vec![]).await,
        true,
        1000,
        10,
        None,
        Some("tests/fixtures/tiny_tokenizer.json"),
        CircuitBreakerConfig::default(),
        |cfg| {
            cfg.model.disable_input_ids_forwarding = false;
            cfg.proxy.pull.push_fallback = true;
        },
    )
    .await;
    let text = "a ".repeat(4 * 1024 * 1024);
    let response = f
        .app
        .clone()
        .oneshot(request("/generate", json!({"text": text})))
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body = f
        .prefill
        .captured
        .lock()
        .unwrap()
        .last_body
        .clone()
        .unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(body["text"].as_str().map(str::len), Some(text.len()));
    assert!(body.get("input_ids").is_none());
}

#[tokio::test]
async fn pull_candidates_refresh_when_a_prefill_gets_its_bootstrap_port() {
    // A prefill registered before its bootstrap port is known is skipped by
    // bucket membership. Filling the port changed nothing the fleet
    // fingerprint saw, and the old prefill kept the set non-empty, so the
    // newly routable prefill never received the queued request.
    let f = Fixture::new(1000, 10).await;
    let late = MockWorker::start(vec![]).await;
    let mut portless = prefill_spec("p2", &late.url, WorkerMode::Prefill);
    portless.bootstrap_port = None;
    f.registry.add(portless).unwrap();
    let client = f.generate();
    tokio::time::sleep(Duration::from_millis(100)).await;
    f.registry
        .add(prefill_spec("p2", &late.url, WorkerMode::Prefill))
        .unwrap();
    let offer = f
        .post(
            "acquire",
            json!({
                "worker_url": late.url, "worker_epoch": "epoch-1", "dp_rank": 0,
                "poll_id": "late", "max_tokens": 100, "max_requests": 1,
                "wait_ms": 3000
            }),
        )
        .await;
    assert_eq!(offer["status"], "offer");
    f.post("accept", Fixture::action(&offer)).await;
    f.outcome(&offer, 200, "{}").await;
    assert_eq!(client.await.unwrap().status(), 200);
}

#[path = "work_pull_fallback.rs"]
mod work_pull_fallback;

#[path = "work_pull_stream.rs"]
mod work_pull_stream;
