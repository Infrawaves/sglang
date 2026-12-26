// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use axum::http::StatusCode;

#[tokio::test]
async fn routing_only_ids_never_replace_text_on_pull_or_push_fallback() {
    let mut tokenizer: Value =
        serde_json::from_str(include_str!("../fixtures/tiny_tokenizer.json")).unwrap();
    tokenizer["post_processor"] = json!({
        "type":"TemplateProcessing", "pair":[], "single":[
            {"SpecialToken":{"id":"<|endoftext|>","type_id":0}},
            {"Sequence":{"id":"A","type_id":0}}
        ],
        "special_tokens":{"<|endoftext|>":{
            "id":"<|endoftext|>","ids":[256],"tokens":["<|endoftext|>"]
        }}
    });
    // Without tokenizer_config.json only the routing encoder succeeds, producing
    // [104,105]. The engine's encoding also includes BOS (256).
    for (body, fallback, exact) in [
        (json!({"text":"hi","sampling_params":{"n":2}}), true, false),
        (json!({"text":"hi","lora_path":"adapter"}), true, false),
        (json!({"text":"hi"}), true, false),
        (json!({"text":"hi"}), false, false),
        (json!({"text":"hi","sampling_params":{"n":2}}), true, true),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokenizer.json");
        std::fs::write(&path, tokenizer.to_string()).unwrap();
        if exact {
            std::fs::write(dir.path().join("tokenizer_config.json"), "{}").unwrap();
        }
        let f = Fixture::build(
            MockWorker::start(vec![]).await,
            true,
            1000,
            10,
            None,
            Some(path.to_str().unwrap()),
            CircuitBreakerConfig::default(),
            |cfg| {
                cfg.model.disable_input_ids_forwarding = false;
                cfg.proxy.pull.push_fallback = fallback;
            },
        )
        .await;
        let response = f
            .app
            .clone()
            .oneshot(request("/generate", body))
            .await
            .unwrap();
        if !fallback {
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            for worker in [&f.prefill, &f.decode] {
                assert!(worker.captured.lock().unwrap().last_body.is_none());
            }
            continue;
        }
        assert_eq!(response.status(), StatusCode::OK);
        for worker in [&f.prefill, &f.decode] {
            let received = worker.captured_json().await;
            if exact {
                assert_eq!(received["input_ids"], json!([256, 104, 105]));
                assert!(received.get("text").is_none());
            } else {
                assert_eq!(received["text"], "hi");
                assert!(received.get("input_ids").is_none());
            }
        }
    }
}

#[tokio::test]
async fn only_reusable_kv_pages_defer_an_idle_prefill() {
    let logprobs = |start| json!({"return_logprob":true,"logprob_start_len":start});
    for (bigram, len, options, defer) in [
        (false, 5, json!({}), true),
        (false, 5, json!({"extra_key":"other"}), false),
        (false, 5, json!({"extra_key":""}), true),
        (false, 5, json!({"cache_salt":"other"}), false),
        (false, 5, logprobs(-1), true),
        (false, 5, logprobs(0), false),
        (false, 5, logprobs(1), false),
        (false, 5, logprobs(2), true),
        (
            false,
            5,
            json!({"return_logprob":false,"logprob_start_len":0}),
            true,
        ),
        (false, 2, json!({}), false),
        (false, 3, json!({}), true),
        (true, 3, json!({}), false),
        (true, 4, json!({}), true),
        (true, 5, logprobs(2), false),
        (true, 5, logprobs(3), true),
    ] {
        let f = Fixture::new(1000, 10).await;
        f.block_size.try_set(2).unwrap();
        f.block_size.set_bigram(bigram);
        let peer = "http://cached:30000";
        f.registry
            .add(prefill_spec("cached", peer, WorkerMode::Prefill))
            .unwrap();
        f.post(
            "acquire",
            json!({
                "worker_url": peer, "worker_epoch":"cached-epoch", "dp_rank":0,
                "poll_id":"hb", "max_tokens":0, "max_requests":1, "wait_ms":0
            }),
        )
        .await;
        let ids = [1, 2, 3, 4, 5];
        let cached = &ids[..4 + usize::from(bigram)];
        let hashes = f
            .block_size
            .block_hashes(cached, &Default::default())
            .unwrap();
        f.tree
            .insert(&KvWorkerId::new(peer.into(), 0), None, &hashes);
        let mut body = options;
        body["input_ids"] = json!(ids[..len]);
        let client = f.app.clone().oneshot(request("/generate", body.clone()));
        tokio::pin!(client);
        assert!(futures::poll!(client.as_mut()).is_pending());
        let result = tokio::select! {
            result = f.poll_uncached(0) => result,
            response = &mut client => panic!("unexpected response: {response:?}"),
        };
        let expected = if defer { "empty" } else { "offer" };
        assert_eq!(result["status"], expected, "bigram={bigram}, {body}");
        if !defer {
            // Admission always accounts for the complete prompt.
            assert_eq!(result["input_tokens"], len);
            assert_eq!(result["body"]["input_ids"], body["input_ids"]);
            assert_eq!(result["body"]["extra_key"], body["extra_key"]);
        }
    }
}

#[tokio::test]
async fn pull_ignores_a_pending_push_route_until_kv_is_confirmed() {
    let f = Fixture::with_cached_peer().await;
    let peer = KvWorkerId::new("http://cached:30000".into(), 0);
    f.tree.clear_worker(&peer);
    let hashes = compute_block_hashes(&[1, 2, 3], 1);
    let pending = f.tree.pending();
    pending.enable(Duration::from_secs(60));
    pending.set_max_followers(1);
    // A fallback push has picked the peer but no KV event has arrived yet.
    pending.record(&peer.url, &hashes);
    for id in ["first", "second"] {
        let client = f.generate();
        let offer = f.acquire(id).await;
        assert_eq!(offer["status"], "offer");
        client.abort();
        let _ = client.await;
    }
    assert_eq!(pending.hits(), 0);
    assert_eq!(pending.followed(), 0);
    // The same route now has real KV and can defer a fitting poll.
    f.tree.insert(&peer, None, &hashes);
    let client = f.generate();
    tokio::task::yield_now().await;
    assert_eq!(f.poll_uncached(0).await["status"], "empty");
    client.abort();
}

#[tokio::test]
async fn zero_affinity_window_keeps_fifo_with_a_local_prefix_provider() {
    let f = Fixture::build(
        MockWorker::start(vec![]).await,
        true,
        1000,
        10,
        None,
        None,
        CircuitBreakerConfig::default(),
        |cfg| cfg.proxy.pull.affinity_max_wait_ms = 0,
    )
    .await;
    f.block_size.try_set(1).unwrap();
    let hashes = compute_block_hashes(&[1, 2, 3], 1);
    let worker = KvWorkerId::new(f.prefill.url.clone(), 0);
    f.tree.insert(&worker, None, &hashes[..1]);
    let pending = f.tree.pending();
    pending.enable(Duration::from_secs(60));
    pending.record(&worker.url, &hashes);
    let cold = tokio::spawn(
        f.app
            .clone()
            .oneshot(request("/generate", json!({"input_ids":[4]}))),
    );
    tokio::task::yield_now().await;
    let hot = f.generate();
    tokio::task::yield_now().await;
    assert_eq!(f.acquire("fifo").await["input_tokens"], 1);
    assert_eq!(pending.hits(), 0);
    cold.abort();
    hot.abort();
}

/// A fallback used to snapshot push refusals once, although every retry
/// selected from the current registry. Change membership between attempts.
async fn retry_with_updated_prefill(initially_present: bool, accepts_push: bool) {
    let f = Fixture::build(
        MockWorker::start(vec![]).await,
        true,
        1000,
        10,
        None,
        None,
        CircuitBreakerConfig::default(),
        |cfg| {
            cfg.proxy.pull.push_fallback = true;
            cfg.proxy.max_attempts = 2.try_into().unwrap();
            cfg.proxy.initial_backoff_ms = 20;
            cfg.proxy.max_backoff_ms = 20;
        },
    )
    .await;
    let failing = MockWorker::start_returning_error(
        StatusCode::INTERNAL_SERVER_ERROR,
        json!({"error": "first prefill failed"}),
    )
    .await;
    f.registry
        .add(prefill_spec("p", &failing.url, WorkerMode::Prefill))
        .unwrap();
    let second = MockWorker::start(vec![]).await;
    let register_second = |accepts| {
        f.registry
            .add_with_cb(
                prefill_spec("p2", &second.url, WorkerMode::Prefill),
                None,
                EngineProfile {
                    accepts_push: Some(accepts),
                    ..EngineProfile::from(sgl_router::workers::WireProtocol::default())
                },
            )
            .unwrap();
    };
    if initially_present {
        register_second(false);
    }

    // Prefill runs independently. Drive the client into retry backoff only
    // after that task finishes, then change the registry before polling again.
    let response = f.app.clone().oneshot(chat_request());
    tokio::pin!(response);
    assert!(futures::poll!(response.as_mut()).is_pending());
    failing.captured_json().await;
    let failed = f.registry.get(&WorkerId("p".into())).unwrap();
    tokio::time::timeout(Duration::from_secs(2), async {
        while failed.router_inflight_load() > 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(futures::poll!(response.as_mut()).is_pending());
    register_second(accepts_push);
    // A fresh endpoint for the failed ID would succeed if accidentally retried.
    f.registry
        .add(prefill_spec("p", &f.prefill.url, WorkerMode::Prefill))
        .unwrap();

    let response = response.await.unwrap();
    assert!(f.prefill.captured.lock().unwrap().last_body.is_none());
    assert_eq!(
        second.captured.lock().unwrap().last_body.is_some(),
        accepts_push
    );
    if accepts_push {
        assert_eq!(response.status(), StatusCode::OK);
    } else {
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            response.headers()["x-router-error-code"],
            "prefill_worker_error"
        );
    }
}

#[tokio::test]
async fn retry_skips_a_new_prefill_that_refuses_push() {
    retry_with_updated_prefill(false, false).await;
}

#[tokio::test]
async fn retry_can_pick_a_prefill_that_now_accepts_push() {
    retry_with_updated_prefill(true, true).await;
}

#[tokio::test]
async fn retry_preserves_the_failure_when_all_remaining_prefills_refuse_push() {
    retry_with_updated_prefill(true, false).await;
}
