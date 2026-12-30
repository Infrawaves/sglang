// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;

async fn committed_stream(
    f: &Fixture,
) -> (Value, tokio::task::JoinHandle<axum::response::Response>) {
    let app = f.app.clone();
    let client = tokio::spawn(async move {
        app.oneshot(request(
            "/generate",
            json!({"input_ids":[1,2], "stream":true}),
        ))
        .await
        .unwrap()
    });
    let offer = f.acquire("stream").await;
    assert_eq!(
        f.post("accept", Fixture::action(&offer)).await["status"],
        "committed"
    );
    (offer, client)
}

#[tokio::test]
async fn prefill_failure_after_a_heartbeat_still_aborts_decode() {
    use axum::routing::post;
    use futures::StreamExt;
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
    let (tx, mut aborts) = tokio::sync::mpsc::unbounded_channel();
    let decode = Router::new()
        .route(
            "/generate",
            post(|| async {
                let first = Ok::<_, std::io::Error>(": keepalive\n\n");
                Body::from_stream(futures::stream::iter([first]).chain(futures::stream::pending()))
            }),
        )
        .route(
            "/abort_request",
            post(move |axum::Json(body): axum::Json<Value>| async move {
                tx.send(body).unwrap();
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, decode).await.unwrap() });
    f.registry
        .add(prefill_spec("d", &url, WorkerMode::Decode))
        .unwrap();
    let (offer, client) = committed_stream(&f).await;
    let response = client.await.unwrap();
    assert_eq!(response.status(), 200);
    let mut body = response.into_body().into_data_stream();
    assert_eq!(body.next().await.unwrap().unwrap(), ": keepalive\n\n");
    f.outcome(&offer, 503, "{}").await;
    tokio::time::timeout(Duration::from_secs(1), async {
        // D must receive the abort even if the client stops polling after the heartbeat.
        assert_eq!(
            aborts.recv().await.unwrap(),
            json!({"rid":offer["request_id"], "abort_all":false})
        );
        assert!(body.next().await.unwrap().is_err());
    })
    .await
    .expect("a heartbeat must not disable prefill cancellation");
    server.abort();
}

#[tokio::test]
async fn held_decode_abort_survives_transport_fragmentation() {
    const SSE: &str = concat!(
        ": keepalive\r\n\r\n",
        "data: {\"text\":\"\",\"meta_info\":{\"finish_reason\":{",
        "\"message\":\"Aborted by request\",\"status_code\":null,\"type\":\"abort\"}}}\n\n",
        "data: [DONE]\n\n",
    );
    for size in [1, 8] {
        let fragments = SSE
            .as_bytes()
            .chunks(size)
            .map(|part| std::str::from_utf8(part).unwrap())
            .collect();
        let decode = MockWorker::start_slow_stream(fragments, Duration::from_millis(1)).await;
        let f = Fixture::with_decode(
            decode,
            true,
            1000,
            10,
            None,
            None,
            CircuitBreakerConfig::default(),
        )
        .await;
        let (offer, client) = committed_stream(&f).await;
        // No P outcome and no client reads. The one-byte case exceeds the
        // 64-item client queue before the abort arrives.
        let response = tokio::time::timeout(Duration::from_secs(2), client)
            .await
            .expect("held decode did not read through the abort")
            .unwrap();
        assert_eq!(response.status(), 200);
        assert_eq!(
            f.post("status", Fixture::action(&offer)).await["status"],
            "cancelled"
        );
        assert_eq!(
            response.into_body().collect().await.unwrap().to_bytes(),
            SSE
        );
    }
}

/// D may read the entire POST and then disconnect before writing headers.
/// Replaying the same rid and bootstrap room could start a second decode.
#[tokio::test]
async fn committed_decode_is_not_replayed_after_disconnect() {
    use hyper::{server::conn::http1, service::service_fn};
    use hyper_util::rt::TokioIo;
    use std::sync::atomic::AtomicUsize;

    for stream in [false, true] {
        let f = Fixture::new(1000, 10).await;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        f.registry
            .add(prefill_spec("d", &url, WorkerMode::Decode))
            .unwrap();
        let client = tokio::spawn(f.app.clone().oneshot(request(
            "/generate",
            json!({"input_ids":[1], "stream":stream}),
        )));
        let offer = f.acquire("lost-headers").await;
        assert_eq!(
            f.post("accept", Fixture::action(&offer)).await["status"],
            "committed"
        );
        let posts = AtomicUsize::new(0);
        let serve = async {
            loop {
                let (socket, _) = listener.accept().await.unwrap();
                let service = service_fn(|req: Request<hyper::body::Incoming>| async {
                    if req.uri().path() == "/generate" {
                        let body = req.into_body().collect().await.unwrap().to_bytes();
                        let decode: Value = serde_json::from_slice(&body).unwrap();
                        assert_eq!(decode["rid"], offer["request_id"]);
                        posts.fetch_add(1, Ordering::Relaxed);
                        return Err(std::io::Error::other("drop before response headers"));
                    }
                    Ok(hyper::Response::new(Body::empty()))
                });
                let _ = http1::Builder::new()
                    .serve_connection(TokioIo::new(socket), service)
                    .await;
            }
        };
        let response = tokio::select! {
            _ = serve => unreachable!(),
            result = tokio::time::timeout(Duration::from_secs(1), client) => {
                result.expect("D disconnect must not wait for P").unwrap().unwrap()
            }
        };
        assert_eq!(posts.load(Ordering::Relaxed), 1, "stream={stream}");
        assert_eq!(response.status(), 502);
        assert_eq!(
            response.headers()["x-router-error-code"],
            "upstream_unreachable"
        );
        assert_eq!(
            f.post("status", Fixture::action(&offer)).await["status"],
            "cancelled"
        );
    }
}

#[tokio::test]
async fn committed_decode_refuses_post_redirects_but_push_can_follow_them() {
    use axum::{http::StatusCode, routing::post};
    use std::sync::Mutex;

    for stream in [false, true] {
        for redirect in [
            StatusCode::TEMPORARY_REDIRECT,
            StatusCode::PERMANENT_REDIRECT,
        ] {
            let f = Fixture::build(
                MockWorker::start(vec![]).await,
                false,
                1000,
                10,
                None,
                None,
                CircuitBreakerConfig::default(),
                |cfg| cfg.proxy.pull.push_fallback = true,
            )
            .await;
            let posts = Arc::new(Mutex::new(Vec::new()));
            let original = posts.clone();
            let target = posts.clone();
            let (abort_tx, mut abort_rx) = tokio::sync::mpsc::unbounded_channel();
            let decode = Router::new()
                .route(
                    "/generate",
                    post(move |body: Bytes| async move {
                        // D has read the entire POST and could have started KV transfer.
                        assert!(!body.is_empty());
                        original.lock().unwrap().push("/generate");
                        (redirect, [("location", "/redirected")])
                    }),
                )
                .route(
                    "/abort_request",
                    post(move || async move { (redirect, [("location", "/abort_request/")]) }),
                )
                .route(
                    "/abort_request/",
                    post(move |axum::Json(body): axum::Json<Value>| async move {
                        abort_tx.send(body).unwrap();
                    }),
                )
                .route(
                    "/redirected",
                    post(move || async move {
                        target.lock().unwrap().push("/redirected");
                        "{}"
                    }),
                );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let server = tokio::spawn(async move { axum::serve(listener, decode).await.unwrap() });
            f.registry
                .add(prefill_spec("d", &url, WorkerMode::Decode))
                .unwrap();
            let generate = |n| {
                request(
                    "/generate",
                    json!({"input_ids":[1], "stream":stream, "sampling_params":{"n":n}}),
                )
            };
            let client = tokio::spawn(f.app.clone().oneshot(generate(1)));
            let offer = f.acquire("redirect").await;
            assert_eq!(
                f.post("accept", Fixture::action(&offer)).await["status"],
                "committed"
            );
            let response = tokio::time::timeout(Duration::from_secs(1), client)
                .await
                .expect("redirect must fail without a P outcome")
                .unwrap()
                .unwrap();
            assert_eq!(
                *posts.lock().unwrap(),
                ["/generate"],
                "stream={stream} {redirect}"
            );
            assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
            assert_eq!(
                response.headers()["x-router-error-code"],
                "upstream_unreachable"
            );
            assert!(!response.headers().contains_key("location"));
            assert_eq!(
                f.post("status", Fixture::action(&offer)).await["status"],
                "cancelled"
            );

            // The abort is an independent admin request, not a generation replay.
            let abort = tokio::time::timeout(Duration::from_secs(1), abort_rx.recv())
                .await
                .expect("redirected abort did not reach its handler")
                .unwrap();
            assert_eq!(
                abort,
                json!({"rid":offer["request_id"], "abort_all": false})
            );

            // n > 1 uses push fallback against exactly the same D.
            posts.lock().unwrap().clear();
            let pushed = f.app.clone().oneshot(generate(2)).await.unwrap();
            assert_eq!(pushed.status(), StatusCode::OK);
            assert_eq!(*posts.lock().unwrap(), ["/generate", "/redirected"]);
            server.abort();
        }
    }
}

#[tokio::test]
async fn decode_stream_failure_cancels_prefill_without_client_reads() {
    const ERROR: &str = "data: {\"error\":{\"message\":\"decode failed\"}}\n\n";
    for wait in [false, true] {
        for truncated in [false, true] {
            let decode = if truncated {
                MockWorker::start_returning_partial_body(axum::http::StatusCode::OK, b"data:").await
            } else {
                MockWorker::start(vec![ERROR, "data: [DONE]\n\n"]).await
            };
            let f = Fixture::with_decode(
                decode,
                wait,
                1000,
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
                    json!({"input_ids": [1, 2], "stream": true}),
                ))
                .await
                .unwrap()
            });
            let offer = f.acquire("stream-failure").await;
            assert_eq!(offer["status"], "offer");
            f.post("accept", Fixture::action(&offer)).await;
            // Keep P committed and the response unread. Neither a P outcome
            // nor a client read should be required to propagate D's failure.
            let response = tokio::time::timeout(Duration::from_secs(1), async {
                let response = client.await.unwrap();
                while f.post("status", Fixture::action(&offer)).await["status"] != "cancelled" {
                    tokio::task::yield_now().await;
                }
                response
            })
            .await
            .expect("decode failed but prefill was left waiting for KV bootstrap");
            assert_eq!(response.status(), 200);
            let body = response.into_body().collect().await;
            if truncated {
                assert!(body.is_err());
            } else {
                let expected = format!("{ERROR}data: [DONE]\n\n");
                assert_eq!(body.unwrap().to_bytes(), expected.as_bytes());
            }
        }
    }
}

#[tokio::test]
async fn empty_decode_eof_releases_prefill_and_preserves_the_response() {
    use axum::routing::post;

    for (stream, payload) in [
        (false, ""),
        (true, ""),
        (true, ": ping\n\ndata: [DONE]\n\n"),
    ] {
        let f = Fixture::new(1000, 10).await;
        let decode = Router::new().route("/generate", post(move || async move { payload }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, decode).await.unwrap() });
        f.registry
            .add(prefill_spec("d", &url, WorkerMode::Decode))
            .unwrap();
        let client = tokio::spawn(f.app.clone().oneshot(request(
            "/generate",
            json!({"input_ids":[1], "stream":stream}),
        )));
        let offer = f.acquire("no-data").await;
        assert_eq!(
            f.post("accept", Fixture::action(&offer)).await["status"],
            "committed"
        );
        let response = tokio::time::timeout(Duration::from_secs(1), client)
            .await
            .expect("D already finished but the router waited for P")
            .unwrap()
            .unwrap();
        assert_eq!(response.status(), 200);
        assert_eq!(
            response.into_body().collect().await.unwrap().to_bytes(),
            payload
        );
        assert_eq!(
            f.post("status", Fixture::action(&offer)).await["status"],
            "cancelled"
        );
        server.abort();
    }
}

#[tokio::test]
async fn native_decode_abort_cancels_prefill_even_without_an_error_status() {
    for wait in [true, false] {
        for stream in [false, true] {
            for payload in [
                r#"{"text":"","meta_info":{"finish_reason":{"type":"abort","status_code":null}}}"#,
                r#"{"text":"","meta_info":{"finish_reason":{"message":"Aborted","type":"abort"}}}"#,
            ] {
                let (decode, expected) = if stream {
                    let frames = vec!["data: ", payload, "\n\ndata: [DONE]\n\n"];
                    let expected = frames.concat();
                    (MockWorker::start(frames).await, expected)
                } else {
                    let body = serde_json::from_str(payload).unwrap();
                    let worker =
                        MockWorker::start_json_with_response_headers(body, Default::default())
                            .await;
                    (worker, payload.to_owned())
                };
                let f = Fixture::with_decode(
                    decode,
                    wait,
                    1000,
                    10,
                    None,
                    None,
                    CircuitBreakerConfig::default(),
                )
                .await;
                let client = tokio::spawn(f.app.clone().oneshot(request(
                    "/generate",
                    json!({"input_ids":[1], "stream":stream}),
                )));
                let offer = f.acquire("aborted").await;
                assert_eq!(
                    f.post("accept", Fixture::action(&offer)).await["status"],
                    "committed"
                );
                // No P outcome and no client reads until cancellation is visible.
                let response = tokio::time::timeout(Duration::from_secs(1), async {
                    let response = client.await.unwrap().unwrap();
                    while f.post("status", Fixture::action(&offer)).await["status"] != "cancelled" {
                        tokio::task::yield_now().await;
                    }
                    response
                })
                .await
                .expect("D aborted but the router kept waiting for P");
                assert_eq!(response.status(), 200);
                assert_eq!(
                    response.into_body().collect().await.unwrap().to_bytes(),
                    expected
                );
            }
        }
    }
}

#[tokio::test]
async fn decode_non_2xx_headers_cancel_prefill_before_error_body_eof() {
    use axum::{http::StatusCode, routing::post};
    use tokio::sync::oneshot;

    for stream in [true, false] {
        let f = Fixture::new(1000, 10).await;
        let (finish, eof) = oneshot::channel::<()>();
        let eof = Arc::new(tokio::sync::Mutex::new(Some(eof)));
        let decode = Router::new().route(
            "/generate",
            post(move || {
                let eof = eof.clone();
                async move {
                    let eof = eof.lock().await.take().unwrap();
                    let body = Body::from_stream(futures::stream::once(async move {
                        let _ = eof.await;
                        Ok::<_, std::io::Error>("decode overloaded")
                    }));
                    (StatusCode::SERVICE_UNAVAILABLE, body)
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, decode).await.unwrap() });
        f.registry
            .add(prefill_spec("d", &url, WorkerMode::Decode))
            .unwrap();
        let app = f.app.clone();
        let client = tokio::spawn(async move {
            app.oneshot(request(
                "/generate",
                json!({"input_ids":[1], "stream":stream}),
            ))
            .await
            .unwrap()
        });
        let offer = f.acquire("slow-error").await;
        assert_eq!(
            f.post("accept", Fixture::action(&offer)).await["status"],
            "committed"
        );
        tokio::time::timeout(Duration::from_secs(1), async {
            while f.post("status", Fixture::action(&offer)).await["status"] != "cancelled" {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("prefill cancellation waited for decode error body");
        assert!(!client.is_finished());
        finish.send(()).unwrap();
        let response = client.await.unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            response.into_body().collect().await.unwrap().to_bytes(),
            "decode overloaded"
        );
        server.abort();
    }
}
