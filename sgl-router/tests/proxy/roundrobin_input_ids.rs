// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! `input_ids` forwarding is policy-independent: a load-only **round-robin**
//! policy on a chat-formatter model still forwards `input_ids` to the engine
//! (the engine-tokenization offload), even though it picks workers round-robin
//! and ignores the tokens for routing. Tokenization is gated on the model's
//! chat formatter at ingress, not on the policy.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use sgl_router::config::{
    Config, DiscoveryBackend, InflightLoadConfig, ModelConfig, ObservabilityConfig, PolicyKind,
    ProxyConfig, ServerConfig, StaticUrlsDiscoveryConfig, TokenizerBackend,
};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::policies::factory::build_registry_with_defaults;
use sgl_router::policies::{Policy, SelectionContext};
use sgl_router::proxy::Proxy;
use sgl_router::server::app::build_router;
use sgl_router::server::app_context::AppContext;
use sgl_router::tokenizer::{adapter::decode_complete, TokenizerRegistry, ToolPolicy};
use sgl_router::workers::{EngineProfile, WireProtocol, Worker, WorkerRegistry};
use sglang_processor::openai::OpenAiSettings;
use std::sync::Arc;
use std::time::Duration;
use tower::ServiceExt;

use crate::common::mock_worker::MockWorker;

// deepseek-v4 id → the tokenizer registry auto-attaches the built-in V4 chat
// encoder, so the model has an engine-equivalent encode path.
const MODEL: &str = "deepseek-v4-tiny";

fn config() -> Config {
    Config {
        server: ServerConfig {
            host: "0".into(),
            port: 0,
            ..Default::default()
        },
        observability: ObservabilityConfig::default(),
        model: ModelConfig {
            aliases: Vec::new(),
            id: MODEL.into(),
            tokenizer_path: Some("tests/fixtures/tiny_tokenizer.json".into()),
            disable_input_ids_forwarding: false,
            tokenizer: Default::default(),
            policy: PolicyKind::RoundRobin,
            decode_policy: Default::default(),
            dp_aware: false,
            dp_rank_policy: Default::default(),
            load_based_metric: Default::default(),
            load_based_token_gate: Default::default(),
            bucket_config: None,
            reorg_buckets: None,
            reorg_admission: Default::default(),
            circuit_breaker: None,
            cache_aware: None,
            sticky: None,
            affinity: None,
            fused: None,
            eligibility: None,
            sampling_overrides: Default::default(),
            default_chat_template_kwargs: Default::default(),
        },
        discovery: DiscoveryBackend::StaticUrls(StaticUrlsDiscoveryConfig {
            urls: vec!["http://placeholder:0".into()],
        }),
        proxy: ProxyConfig::default(),
        router_inflight_load: InflightLoadConfig::default(),
    }
}

fn build_ctx(url: String) -> Arc<AppContext> {
    build_ctx_with_config(url, config())
}

fn build_ctx_with_config(url: String, cfg: Config) -> Arc<AppContext> {
    build_ctx_with_profile(url, cfg, WireProtocol::default().into())
}

/// [`build_ctx_with_config`] whose worker introspected as `profile`.
fn build_ctx_with_profile(url: String, cfg: Config, profile: EngineProfile) -> Arc<AppContext> {
    build_ctx_with_policy(url, cfg, profile, ToolPolicy::Standard)
}

fn build_ctx_with_policy(
    url: String,
    cfg: Config,
    profile: EngineProfile,
    policy: ToolPolicy,
) -> Arc<AppContext> {
    // The handler tokenizes via the AppContext's registry (which carries the V4
    // encoder); the RoundRobin policy itself needs no tokenizer.
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    assert!(cfg.model.tokenizer_path.is_none() || tokenizers.has_chat_formatter(&cfg.model.id));
    let registry = Arc::new(WorkerRegistry::default());
    let spec = WorkerSpec {
        id: WorkerId(url.clone()),
        url,
        mode: WorkerMode::Plain,
        model_ids: vec![ModelId(cfg.model.id.clone())],
        ..Default::default()
    };
    registry
        .add_with_policy(spec, None, profile, policy)
        .unwrap();
    let policies = Arc::new(build_registry_with_defaults(&cfg).unwrap());
    let proxy = Arc::new(Proxy::new(Duration::from_secs(5)).unwrap());
    Arc::new(AppContext::new(cfg, tokenizers, proxy, registry, policies))
}

fn template_config(tokenizer_config: Value) -> (tempfile::TempDir, Config) {
    let dir = tempfile::tempdir().unwrap();
    let tokenizer = dir.path().join("tokenizer.json");
    std::fs::copy("tests/fixtures/tiny_tokenizer.json", &tokenizer).unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        tokenizer_config.to_string(),
    )
    .unwrap();
    let mut cfg = config();
    cfg.model.tokenizer_path = Some(tokenizer.to_str().unwrap().into());
    (dir, cfg)
}

fn without_forwarding(mut cfg: Config, policy: PolicyKind) -> Config {
    cfg.model.policy = policy;
    cfg.model.cache_aware = (policy == PolicyKind::CacheAware).then(Default::default);
    cfg.model.disable_input_ids_forwarding = true;
    cfg
}

fn without_minted_rid(mut body: Value) -> Value {
    let rid = body
        .as_object_mut()
        .expect("a forwarded chat body is an object")
        .remove("rid");
    assert!(
        rid.as_ref()
            .and_then(Value::as_str)
            .is_some_and(crate::common::is_engine_shaped_rid),
        "plain mode must mint an abort rid; got {rid:?}",
    );
    body
}

async fn assert_forwarded_unchanged(ctx: &Arc<AppContext>, mock: &MockWorker, request: &Value) {
    assert_eq!(send(Arc::clone(ctx), request.clone()).await, StatusCode::OK);
    assert_eq!(without_minted_rid(captured(mock)), *request);
    assert!(!ctx
        .metrics
        .render()
        .contains("sgl_router_ingress_tokenize_errors_total{"));
}

async fn send(ctx: Arc<AppContext>, body: Value) -> StatusCode {
    let app = build_router(ctx);
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(&body).unwrap()))
        .unwrap();
    app.oneshot(req).await.unwrap().status()
}

fn captured(mock: &MockWorker) -> Value {
    let b = mock
        .captured
        .lock()
        .unwrap()
        .last_body
        .clone()
        .expect("worker captured a request body");
    serde_json::from_slice(&b).expect("captured body is valid JSON")
}

/// A round-robin (load-only) policy still forwards `input_ids` on a
/// chat-formatter model — the offload is decoupled from routing.
#[tokio::test]
async fn round_robin_plain_chat_forwards_input_ids() {
    let mock = MockWorker::start(vec![]).await;
    let ctx = build_ctx(mock.url.clone());
    let status = send(
        ctx,
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hello there friend"}],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let body = captured(&mock);
    let ids = body.get("input_ids").and_then(|v| v.as_array());
    assert!(
        ids.is_some_and(|a| !a.is_empty()),
        "round-robin must forward input_ids on a chat-formatter model; got {body}"
    );
    assert!(
        body.get("messages").is_some(),
        "messages must be retained alongside input_ids; got {body}"
    );
}

#[tokio::test]
async fn forwarding_opt_out_preserves_messages_and_caller_ids() {
    for policy in [PolicyKind::RoundRobin, PolicyKind::CacheAware] {
        let mock = MockWorker::start(vec![]).await;
        let ctx = build_ctx_with_config(mock.url.clone(), without_forwarding(config(), policy));
        let mut request =
            json!({"model": MODEL, "messages": [{"role": "user", "content": "hello"}]});
        assert_forwarded_unchanged(&ctx, &mock, &request).await;
        request["input_ids"] = json!([42, 43]);
        assert_forwarded_unchanged(&ctx, &mock, &request).await;
    }
}

#[tokio::test]
async fn forwarding_opt_out_keeps_ingress_tokens_for_routing() {
    #[derive(Debug)]
    struct ExpectTokens(Vec<u32>);
    impl Policy for ExpectTokens {
        fn needs_request_tokens(&self) -> bool {
            true
        }

        fn select(
            &self,
            workers: &[Arc<Worker>],
            ctx: &SelectionContext<'_>,
        ) -> Option<Arc<Worker>> {
            assert_eq!(ctx.request_tokens(), Some(self.0.as_slice()));
            workers.first().cloned()
        }
    }

    let mock = MockWorker::start(vec![]).await;
    let cfg = without_forwarding(config(), PolicyKind::RoundRobin);
    let ctx = build_ctx_with_config(mock.url.clone(), cfg);
    let request = json!({"model": MODEL, "messages": [{"role": "user", "content": "hello"}]});
    let expected = ctx.tokenizers.encode_chat(MODEL, &request).unwrap();
    ctx.policies
        .insert(ModelId(MODEL.into()), Arc::new(ExpectTokens(expected)));
    assert_forwarded_unchanged(&ctx, &mock, &request).await;
}

/// Array-only deployments must opt out until Dynamo exposes its conversion flag.
#[tokio::test]
async fn array_only_template_opt_out_preserves_engine_processing() {
    let (_dir, cfg) = template_config(json!({
        "chat_template": "{% for m in messages %}{% for part in m.content %}{{ part.text }}{% endfor %}{% endfor %}"
    }));
    let mock = MockWorker::start(vec![]).await;
    let ctx = build_ctx_with_config(
        mock.url.clone(),
        without_forwarding(cfg, PolicyKind::CacheAware),
    );
    let request = json!({"model": MODEL, "messages": [{"role": "user", "content": "hello"}]});
    assert!(!ctx
        .tokenizers
        .encode_chat(MODEL, &request)
        .unwrap()
        .is_empty());
    assert_forwarded_unchanged(&ctx, &mock, &request).await;
}

#[tokio::test]
async fn template_with_date_helper_forwards_input_ids() {
    // GPT-OSS uses strftime_now; a bare Jinja probe incorrectly blocks it.
    let (_dir, cfg) = template_config(json!({
        "chat_template": "{{ strftime_now('%Y-%m-%d') }}{% for m in messages %}{{ m.content }}{% endfor %}"
    }));
    let mock = MockWorker::start(vec![]).await;
    let ctx = build_ctx_with_config(mock.url.clone(), cfg);
    let request = json!({"model": MODEL, "messages": [{"role": "user", "content": "hello"}]});
    let expected = ctx.tokenizers.encode_chat(MODEL, &request).unwrap();
    assert_eq!(send(ctx, request.clone()).await, StatusCode::OK);
    let body = captured(&mock);
    assert_eq!(body["input_ids"], json!(expected));
    assert_eq!(body["messages"], request["messages"]);
}

#[tokio::test]
async fn disabled_forwarding_does_not_count_routing_render_failures_as_offload_errors() {
    let (_dir, cfg) =
        template_config(json!({"chat_template": "{{ raise_exception('cannot render') }}"}));
    let mock = MockWorker::start(vec![]).await;
    let ctx = build_ctx_with_config(
        mock.url.clone(),
        without_forwarding(cfg, PolicyKind::CacheAware),
    );
    let request = json!({"model": MODEL, "messages": [{"role": "user", "content": "hello"}]});
    assert!(ctx.tokenizers.encode_chat(MODEL, &request).is_none());
    assert_forwarded_unchanged(&ctx, &mock, &request).await;
}

/// One forwarding outcome books per dispatched chat request.
#[tokio::test]
async fn input_ids_forwarding_metric_books_outcome_per_request() {
    let chat = json!({"model": MODEL, "messages": [{"role": "user", "content": "hello"}]});
    let mut tools = chat.clone();
    tools["tools"] = json!([{"type": "function", "function": {"name": "f"}}]);
    let mut image = chat.clone();
    image["messages"][0]["content"] =
        json!([{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]);
    let mut caller_ids = chat.clone();
    caller_ids["input_ids"] = json!([1, 2]);
    for (cfg, request, outcome) in [
        (config(), &chat, "forwarded"),
        (config(), &tools, "forwarded"),
        (config(), &caller_ids, "ineligible"),
        (config(), &image, "ineligible_multimodal"),
        (
            without_forwarding(config(), PolicyKind::RoundRobin),
            &chat,
            "disabled",
        ),
    ] {
        let mock = MockWorker::start(vec![]).await;
        let ctx = build_ctx_with_config(mock.url.clone(), cfg);
        assert_eq!(
            send(Arc::clone(&ctx), request.clone()).await,
            StatusCode::OK
        );
        let expected = format!(
            r#"sgl_router_input_ids_forwarding_total{{model_id="{MODEL}",outcome="{outcome}"}} 1"#
        );
        let rendered = ctx.metrics.render();
        assert!(
            rendered.contains(&expected),
            "missing {expected}; got:\n{rendered}"
        );
    }
}

/// A successful plain-chat forward on a chat-formatter model must NOT emit
/// `sgl_router_ingress_tokenize_errors_total` — that counter fires only when the
/// offload was expected but the encoder failed.
#[tokio::test]
async fn successful_forward_does_not_emit_ingress_tokenize_error() {
    let mock = MockWorker::start(vec![]).await;
    let ctx = build_ctx(mock.url.clone());

    let status = send(
        Arc::clone(&ctx),
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hello there friend"}],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let status = send(
        Arc::clone(&ctx),
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "f"}}],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let m = ctx.metrics.render();
    assert!(
        m.contains("# TYPE sgl_router_ingress_tokenize_errors_total counter"),
        "the error counter family must be exposed; got:\n{m}",
    );
    assert!(
        !m.contains("sgl_router_ingress_tokenize_errors_total{"),
        "healthy forwards must not emit the error counter; got:\n{m}",
    );
}

#[tokio::test]
async fn reasoning_history_preserves_messages_without_forwarding_ids() {
    let (_dir, cfg) = template_config(json!({
        "chat_template": "{% for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}"
    }));
    let mock = MockWorker::start(vec![]).await;
    let ctx = build_ctx_with_config(mock.url.clone(), cfg);
    let mut request = json!({"model": MODEL, "messages": [
        {"role":"user", "content":"hi"},
        {"role":"assistant", "content":"answer", "reasoning_content":"prior reasoning"},
        {"role":"user", "content":"next"}
    ]});
    assert!(!ctx
        .tokenizers
        .encode_chat(MODEL, &request)
        .unwrap()
        .is_empty());
    assert_forwarded_unchanged(&ctx, &mock, &request).await;

    request["messages"][1]
        .as_object_mut()
        .unwrap()
        .remove("reasoning_content");
    assert_eq!(send(ctx, request).await, StatusCode::OK);
    assert!(captured(&mock).get("input_ids").is_some());
}

/// Strict-template rewrites are used for routing only; the engine gets the original turns.
#[tokio::test]
async fn role_rewrites_preserve_messages_without_forwarding_ids() {
    let template = concat!(
        "{%- set ns = namespace(prev='') -%}",
        "{%- for m in messages -%}",
        "{%- if m.role == 'system' and not loop.first -%}",
        "{{ raise_exception('System message must be first.') }}",
        "{%- endif -%}",
        "{%- if m.role == 'user' and ns.prev == 'user' -%}",
        "{{ raise_exception('Conversation roles must alternate.') }}",
        "{%- endif -%}",
        "{{ m.role }}:{{ m.content }};",
        "{%- set ns.prev = m.role -%}",
        "{%- endfor -%}"
    );
    let (_dir, cfg) = template_config(json!({
        "chat_template": template, "sp_model_kwargs": {"enable_sampling": false}
    }));
    let mock = MockWorker::start(vec![]).await;
    let ctx = build_ctx_with_config(mock.url.clone(), cfg);
    for roles in [
        vec!["user", "user"],
        vec!["system", "system", "user"],
        vec!["user", "assistant", "system", "user"],
    ] {
        let messages: Vec<_> = roles
            .iter()
            .map(|role| json!({"role": role, "content": "text"}))
            .collect();
        let request = json!({"model": MODEL, "messages": messages});
        assert!(!ctx
            .tokenizers
            .encode_chat(MODEL, &request)
            .unwrap()
            .is_empty());
        assert_forwarded_unchanged(&ctx, &mock, &request).await;
    }
    let request = json!({"model": MODEL, "messages": [
        {"role": "system", "content": "instructions"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "next"}
    ]});
    assert_eq!(send(ctx, request).await, StatusCode::OK);
    assert!(captured(&mock).get("input_ids").is_some());
}

#[path = "../fixtures/kimi_k3.rs"]
mod kimi_fixture;

#[tokio::test]
async fn generate_kimi_ids_preserve_engine_chunk_boundaries() {
    for backend in [TokenizerBackend::Hf, TokenizerBackend::Fast] {
        generate_kimi_ids_preserve_engine_chunk_boundaries_on(backend).await;
    }
}

/// Raw `/generate` text takes Kimi's chunked encoding on either tiktoken engine.
async fn generate_kimi_ids_preserve_engine_chunk_boundaries_on(backend: TokenizerBackend) {
    let mock = MockWorker::start(vec![]).await;
    let fixture = kimi_fixture::tokenizer();
    let mut cfg = config();
    cfg.model.tokenizer_path = Some(fixture.path().join("tiktoken.model").display().to_string());
    cfg.model.tokenizer.backend = backend;
    let ctx = build_ctx_with_config(mock.url.clone(), cfg);
    assert!(
        ctx.tokenizers.stats().backend().is_tiktoken(),
        "{backend:?}"
    );
    // Kimi's engine tokenizer splits a non-whitespace run after 25,000 chars,
    // cutting through a BPE merge here. Encoding the whole prompt changes its IDs.
    let text = "message".repeat(4_000);
    let tokenizer = ctx.tokenizers.get(MODEL).unwrap();
    let encode = |text| sgl_router::tokenizer::adapter::encode(&tokenizer, text).unwrap();
    let expected = [encode(&text[..25_000]), encode(&text[25_000..])].concat();
    assert_ne!(encode(&text), expected);
    let request = Request::post("/generate")
        .header("content-type", "application/json")
        .body(Body::from(json!({"text": text}).to_string()))
        .unwrap();
    let response = build_router(ctx).oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        without_minted_rid(captured(&mock)),
        json!({"input_ids": expected})
    );
}

#[tokio::test]
async fn kimi_ids_forward_with_engine_rendering_fallback() {
    let mock = MockWorker::start(vec![]).await;
    let fixture = kimi_fixture::tokenizer();
    let mut cfg = config();
    let path = fixture.path().join("tiktoken.model");
    cfg.model.tokenizer_path = Some(path.display().to_string());
    let ctx = build_ctx_with_config(mock.url.clone(), cfg);
    for (content, kwargs) in [
        ("literal <|open|> text", None),
        ("hi", Some(json!({"thinking_effort": null}))),
    ] {
        let mut request =
            json!({"model": MODEL, "messages": [{"role": "user", "content": content}]});
        let forward = kwargs.is_none();
        if let Some(kwargs) = kwargs {
            request["chat_template_kwargs"] = kwargs;
        }
        let ids = ctx.tokenizers.encode_chat(MODEL, &request);
        assert_eq!(send(ctx.clone(), request.clone()).await, StatusCode::OK);
        if forward {
            request["input_ids"] = json!(ids.unwrap());
        } else {
            assert!(ids.is_none());
        }
        assert_eq!(without_minted_rid(captured(&mock)), request);
    }
}

#[tokio::test]
async fn kimi_k31_messages_without_tokenizer_use_worker_identity() {
    let mock = MockWorker::start(vec![]).await;
    let mut cfg = config();
    cfg.model.id = "pro".into();
    cfg.model.tokenizer_path = None;
    let context = |policy| {
        build_ctx_with_policy(
            mock.url.clone(),
            cfg.clone(),
            WireProtocol::default().into(),
            policy,
        )
    };
    let call = |id: &str| json!({"role":"assistant", "content":[{"type":"tool_use","name":"f","id":id,"input":{}}]});
    let a = json!({"type":"tool_result","tool_use_id":"a","content":[
        {"type":"text","text":"before"}, {"type":"tool_reference","tool_name":"f"},
        {"type":"text","text":"after"}
    ]});
    let b = json!({"type":"tool_result","tool_use_id":"b","content":"B"});
    let submit = |ctx: Arc<AppContext>, messages: Value, stream: bool| async move {
        let req = Request::post("/v1/messages")
            .header("content-type", "application/json")
            .body(Body::from(
                json!({"model":"pro","messages":messages,"max_tokens":8,"stream":stream})
                    .to_string(),
            ))
            .unwrap();
        build_router(ctx).oneshot(req).await.unwrap().status()
    };
    let ctx = context(ToolPolicy::KimiK31);
    for stream in [false, true] {
        for results in [
            json!([b]),
            json!([b, {"type":"text","text":"next"},a]),
            json!([b, a, a]),
        ] {
            let history = json!([call("a"),call("b"),{"role":"user","content":results}]);
            assert_eq!(
                submit(ctx.clone(), history, stream).await,
                StatusCode::BAD_REQUEST
            );
        }
    }
    assert!(mock.captured.lock().unwrap().last_body.is_none());
    let history = json!([call("a"),call("b"),{"role":"user","content":[b,a]}]);
    assert_eq!(submit(ctx, history, false).await, StatusCode::OK);
    let sent = captured(&mock);
    let messages = sent["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[0]["tool_calls"].as_array().unwrap().len(), 2);
    assert_eq!(messages[1]["tool_call_id"], "b");
    assert_eq!(messages[2]["tool_call_id"], "a");
    assert_eq!(messages[2]["content"].as_array().unwrap().len(), 3);
    for (policy, count) in [(ToolPolicy::Standard, 2), (ToolPolicy::Glm, 4)] {
        let history = json!([call("a"),{"role":"user","content":[a]}]);
        assert_eq!(
            submit(context(policy), history, false).await,
            StatusCode::OK
        );
        assert_eq!(captured(&mock)["messages"].as_array().unwrap().len(), count);
    }
}

#[tokio::test]
async fn kimi_k31_dsa_pairing_with_and_without_router_rendering() {
    let mock = MockWorker::start(vec![]).await;
    let fixture = kimi_fixture::tokenizer();
    let mut cfg = config();
    cfg.model.tokenizer_path = Some(fixture.path().join("tiktoken.model").display().to_string());
    for strict in [true, false] {
        let topk = strict.then_some(2048);
        let config = json!({"model_type":"kimi_k3", "architectures":["KimiK3LinearForCausalLM"], "index_topk":topk});
        std::fs::write(fixture.path().join("config.json"), config.to_string()).unwrap();
        for disabled in [true, false] {
            cfg.model.disable_input_ids_forwarding = disabled;
            let ctx = build_ctx_with_config(mock.url.clone(), cfg.clone());
            for stream in [false, true] {
                let body = json!({"model":MODEL,"stream":stream,"messages":[
                    {"role":"assistant","tool_calls":[{"id":"a","function":{"name":"f","arguments":"{}"}}]},
                    {"role":"tool","tool_call_id":"x","content":"ok"}
                ]});
                let status = send(ctx.clone(), body).await;
                if strict {
                    assert_eq!(status, StatusCode::BAD_REQUEST);
                    assert!(mock.captured.lock().unwrap().last_body.is_none());
                } else {
                    assert_eq!(status, StatusCode::OK);
                    assert!(mock.captured.lock().unwrap().last_body.is_some());
                }
            }
        }
    }
}

/// A K3.1 checkpoint with a local served name can lower directly to /generate.
/// Invalid Chat and Messages histories must fail before even a streaming 200.
#[tokio::test]
async fn kimi_k31_rejects_unpaired_tools_before_lowering() {
    let mock = MockWorker::start(vec![]).await;
    let fixture = kimi_fixture::tokenizer();
    std::fs::write(
        fixture.path().join("config.json"),
        r#"{"model_type":"kimi_k3","architectures":["KimiK31ForConditionalGeneration"]}"#,
    )
    .unwrap();
    let mut cfg = config();
    cfg.model.tokenizer_path = Some(fixture.path().join("tiktoken.model").display().to_string());
    let profile = EngineProfile {
        openai: Some(Arc::new(OpenAiSettings {
            tool_call_parser: Some("kimi_k3".into()),
            context_length: Some(1 << 20),
            ..Default::default()
        })),
        ..WireProtocol::default().into()
    };
    let ctx = build_ctx_with_profile(mock.url.clone(), cfg, profile);
    let mut chat = json!([
        {"role":"user", "content":"go"},
        {"role":"assistant", "tool_calls":[{"id":"a","type":"function","function":{"name":"lookup","arguments":"{}"}}]},
        {"role":"tool", "tool_call_id":"wrong", "content":"ok"}
    ]);
    let messages = json!([
        {"role":"user", "content":"go"},
        {"role":"assistant", "content":[{"type":"tool_use","id":"a","name":"lookup","input":{}}]},
        {"role":"user", "content":[{"type":"tool_result","tool_use_id":"wrong","content":"ok"}]}
    ]);
    for (path, history) in [("/v1/chat/completions", &chat), ("/v1/messages", &messages)] {
        for stream in [false, true] {
            let body = json!({"model":MODEL,"stream":stream,"messages":history,"max_tokens":8});
            let req = Request::post(path)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap();
            let response = build_router(ctx.clone()).oneshot(req).await.unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert_eq!(response.headers()["content-type"], "application/json");
            let bytes = axum::body::to_bytes(response.into_body(), 2048)
                .await
                .unwrap();
            let error: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(error["error"]["type"], "invalid_request_error");
            assert!(error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("tool_call_id"));
        }
    }
    assert!(mock.captured.lock().unwrap().last_body.is_none());
    chat[1]["tool_calls"] = json!([
        {"id":"a","type":"function","function":{"name":"weather","arguments":r#"{"city":"北京"}"#}},
        {"id":"b","type":"function","function":{"name":"weather","arguments":r#"{"city":"上海"}"#}}
    ]);
    chat[2] = json!({"role":"tool", "tool_call_id":"b", "content":"30C"});
    chat.as_array_mut()
        .unwrap()
        .push(json!({"role":"tool", "tool_call_id":"a", "content":"26C"}));
    let tokenizer = ctx.tokenizers.get(MODEL).unwrap();
    send(ctx, json!({"model": MODEL, "messages":chat,"max_tokens":8})).await;
    let body = captured(&mock);
    let ids: Vec<u32> = serde_json::from_value(body["input_ids"].clone()).unwrap();
    let prompt = decode_complete(&tokenizer, &ids, false).unwrap();
    for (index, city, temp) in [(1, "北京", "26C"), (2, "上海", "30C")] {
        let call = format!(r#"call tool="weather" index="{index}""#);
        let args = prompt
            .split_once(&call)
            .unwrap()
            .1
            .split("<|close|>call")
            .next()
            .unwrap();
        assert!(args.contains(city), "{prompt}");
        assert!(
            prompt.contains(&format!(
                r#"message role="tool" tool="weather" index="{index}"<|sep|>{temp}"#
            )),
            "{prompt}"
        );
    }
    assert!(
        body.get("messages").is_none(),
        "valid chat should still lower"
    );
}

/// With the workers' OpenAI settings and K3's parsers, a Kimi-K3 chat is
/// lowered to `/generate` on the router's ids, with K3's OpenAI-layer rules.
#[tokio::test]
async fn kimi_chat_lowers_to_generate() {
    let mock = MockWorker::start(vec![]).await;
    let fixture = kimi_fixture::tokenizer();
    let mut cfg = config();
    let path = fixture.path().join("tiktoken.model");
    cfg.model.tokenizer_path = Some(path.display().to_string());
    let settings = OpenAiSettings {
        reasoning_parser: Some("kimi_k3".into()),
        tool_call_parser: Some("kimi_k3".into()),
        context_length: Some(1 << 20),
        ..Default::default()
    };
    let profile = EngineProfile {
        openai: Some(Arc::new(settings)),
        ..WireProtocol::default().into()
    };
    let ctx = build_ctx_with_profile(mock.url.clone(), cfg, profile);
    let tool = json!({"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}});
    let request = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [tool],
        "stop": "END",
        "max_tokens": 8,
    });
    let ids = ctx.tokenizers.encode_chat(MODEL, &request).unwrap();
    send(ctx.clone(), request).await;
    let body = captured(&mock);
    assert_eq!(body["input_ids"], json!(ids));
    assert_eq!(body["require_reasoning"], true);
    let sampling = &body["sampling_params"];
    assert_eq!(sampling["skip_special_tokens"], false);
    assert_eq!(sampling["stop"], json!(["END", "<|close|>tools<|sep|>"]));
    assert!(ctx.metrics.render().contains(&format!(
        "sgl_router_input_ids_forwarding_total{{model_id=\"{MODEL}\",outcome=\"forwarded\"}} 1"
    )));
}

/// With the cookbook's `qwen3` and `qwen3_coder` parsers, a Qwen3.8 chat is
/// lowered to `/generate` on the router's ids. Its template reasons unless
/// `enable_thinking` is false, as SGLang resolves the template's toggle.
#[tokio::test]
async fn qwen38_chat_lowers_to_generate() {
    let mock = MockWorker::start(vec![]).await;
    // The markers that pick the Qwen3.8 formatter, around a minimal render.
    let template = "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n\
        {%- endfor %}<|im_start|>assistant\n\
        {%- if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n\
        {%- else %}<think>\n{%- endif %}\
        {#- <function= <parameter= preserve_thinking Reasoning effort is set to #}";
    let (_dir, cfg) = template_config(json!({"chat_template": template}));
    let settings = OpenAiSettings {
        reasoning_parser: Some("qwen3".into()),
        tool_call_parser: Some("qwen3_coder".into()),
        context_length: Some(1 << 18),
        ..Default::default()
    };
    let profile = EngineProfile {
        openai: Some(Arc::new(settings)),
        ..WireProtocol::default().into()
    };
    let ctx = build_ctx_with_profile(mock.url.clone(), cfg, profile);
    let tool = json!({"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}});
    for (kwargs, thinking) in [
        (json!(null), true),
        (json!({"enable_thinking": false}), false),
    ] {
        let request = json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [tool],
            "chat_template_kwargs": kwargs,
            "max_tokens": 8,
        });
        let ids = ctx.tokenizers.encode_chat(MODEL, &request).unwrap();
        send(ctx.clone(), request).await;
        let body = captured(&mock);
        assert!(
            body.get("messages").is_none(),
            "lowered to /generate: {body}"
        );
        assert_eq!(body["input_ids"], json!(ids));
        assert_eq!(body["require_reasoning"], thinking);
        assert_eq!(body["sampling_params"]["skip_special_tokens"], false);
        assert_eq!(body["sampling_params"]["stop"], Value::Null);
    }
}
