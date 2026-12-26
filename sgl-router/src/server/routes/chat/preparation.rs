// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Request validation, optional tokenization, and outgoing body preparation for
//! chat completions, completions, Responses, the native `/generate` endpoint,
//! embeddings, classify and rerank.

use super::pd_metadata::{Layout, PrefillMetadata};
use crate::config::{ConflictPolicy, ModelConfig, ParamSpec, SamplingField, SamplingOverrides};
use crate::discovery::ModelId;
pub(super) use crate::proxy::grpc::BootstrapFields;
use crate::proxy::grpc::{sampling_value, RoutingView};
use crate::server::error::ApiError;
use crate::server::metrics::{InputIdsForwarding, MediaCounts, MetricsRegistry};
use crate::state::kv_events::CacheNamespace;
use crate::tokenizer::chat_formatter::ChatTemplateKwargs;
use crate::tokenizer::prompt::{
    has_caller_input_ids, request_tokens_for, request_tokens_for_worker, RequestTokens,
};
use crate::tokenizer::{ForwardingScope, TokenizerRegistry};
use axum::http::HeaderMap;
use bytes::Bytes;
use serde::de::IgnoredAny;
use serde::Deserialize;
use serde_json::{json, Number, Value};
use sglang_processor::openai::{
    has_reasoning_alias, lower_chat, lower_completion, GenerateRequest, OpenAiHeaders,
    OpenAiSettings, Responder, ROUTING_KEY_HEADER,
};
use std::collections::HashMap;
use std::sync::Arc;

/// Startup-owned rendering and tokenization resources. Engine settings and routing
/// requirements are request snapshots, passed to methods rather than retained here.
pub struct Preprocessor {
    tokenizers: Arc<TokenizerRegistry>,
    sampling_overrides: SamplingOverrides,
    default_chat_template_kwargs: ChatTemplateKwargs,
    disable_input_ids_forwarding: bool,
    metrics: Arc<MetricsRegistry>,
}

impl Preprocessor {
    pub fn new(
        model: &ModelConfig,
        tokenizers: Arc<TokenizerRegistry>,
        metrics: Arc<MetricsRegistry>,
    ) -> Self {
        Self {
            tokenizers,
            sampling_overrides: model.sampling_overrides.clone(),
            default_chat_template_kwargs: model.default_chat_template_kwargs.clone(),
            disable_input_ids_forwarding: model.disable_input_ids_forwarding,
            metrics,
        }
    }

    /// Shared registry used by inference, tokenize/detokenize, and token counting.
    pub fn tokenizers(&self) -> &Arc<TokenizerRegistry> {
        &self.tokenizers
    }

    fn forwarding_scope(&self, model: &ModelId) -> ForwardingScope {
        if self.disable_input_ids_forwarding {
            return ForwardingScope::Never;
        }
        self.tokenizers.forwarding_scope(&model.0)
    }

    /// The `/generate` body and response builder SGLang's OpenAI layer would use,
    /// or why the request goes to the engine's own route.
    fn lower_openai(
        &self,
        settings: Option<&OpenAiSettings>,
        path: &str,
        model: &ModelId,
        headers: &HeaderMap,
        body: &[u8],
    ) -> Result<(GenerateRequest, Responder), &'static str> {
        let settings = settings.ok_or("engine_settings_unknown")?;
        let messages_stream = header_str(headers, super::MESSAGES_STREAM_HEADER) == Some("1");
        let headers = OpenAiHeaders {
            // The router owns DP ranks; a client's header is never forwarded.
            routing_key: header_str(headers, ROUTING_KEY_HEADER),
            custom_labels: settings
                .tokenizer_metrics_custom_labels_header
                .as_deref()
                .and_then(|name| header_str(headers, name)),
            sglext_ids: ["x-sglext-return-input-ids", "x-sglext-return-output-ids"]
                .iter()
                .any(|name| header_str(headers, name) == Some("1")),
        };
        let tokenizer = self.tokenizers.openai();
        if path == COMPLETIONS_PATH {
            return lower_completion(body, &headers, settings, tokenizer)
                .map(|(body, responder)| (body, Responder::Completion(Box::new(responder))))
                .map_err(|unsupported| unsupported.0);
        }
        // Only renderers verified against SGLang render every chat.
        if self.forwarding_scope(model) != ForwardingScope::AllText {
            return Err("chat_rendering_unverified");
        }
        let engine_kwargs = settings
            .default_chat_template_kwargs
            .clone()
            .unwrap_or_default();
        if engine_kwargs.into_iter().collect::<HashMap<_, _>>() != self.default_chat_template_kwargs
        {
            return Err("default_chat_template_kwargs_differ");
        }
        let render = |request: &Value| {
            self.tokenizers.encode_chat_for_worker(
                &model.0,
                request,
                false,
                settings.supports_mistral_common_thinking,
            )
        };
        let chat_model = self.tokenizers.chat_model();
        lower_chat(body, &headers, settings, chat_model, render, tokenizer)
            .map(|(body, mut responder)| {
                if messages_stream && chat_model.chat_encoding_spec.as_deref() == Some("kimi_k3") {
                    responder.use_kimi_messages_stream();
                }
                (body, Responder::Chat(Box::new(responder)))
            })
            .map_err(|unsupported| unsupported.0)
    }

    /// `text` as the engine's `input_ids`, of the same shape; `None` when the caller sent ids.
    fn tokenize_text(&self, model: &ModelId, value: &Value) -> Option<Value> {
        if has_caller_input_ids(value) || !self.tokenizers.can_encode_prompt(&model.0) {
            return None;
        }
        let encode = |text: &Value| self.tokenizers.encode_prompt(&model.0, text.as_str()?);
        match &value["text"] {
            // An empty batch stays text; as `input_ids: []` it would read as one empty prompt.
            // One handoff for the whole batch: each `encode_prompt` inside runs inline.
            Value::Array(texts) if !texts.is_empty() => crate::off_worker::run(|| {
                texts
                    .iter()
                    .map(encode)
                    .collect::<Option<Vec<_>>>()
                    .map(Value::from)
            }),
            text => encode(text).map(Value::from),
        }
    }

    /// Apply `--override-sampling-params` to each prompt's `sampling_params`, as chat
    /// does to its top-level fields; `true` when a default was added.
    fn apply_sampling_overrides(&self, value: &mut Value) -> Result<bool, ApiError> {
        let overrides = &self.sampling_overrides;
        if overrides.params.is_empty() {
            return Ok(false);
        }
        let params = &mut value["sampling_params"];
        if params.is_null() {
            *params = json!({});
        }
        let items: Vec<&mut Value> = match params {
            Value::Array(items) => items.iter_mut().collect(),
            params => vec![params],
        };
        let mut added = false;
        for params in items {
            let fields = RoutingFields::deserialize(&*params).map_err(|_| invalid_request())?;
            for (field, default) in resolve_sampling_defaults(overrides, &fields, &self.metrics)? {
                params[field.wire_name()] = default.into();
                added = true;
            }
        }
        Ok(added)
    }

    /// Whether `text` may reach the engine as `input_ids`: not when its processor expands
    /// multimodal placeholders from the text, nor under `--disable-input-ids-forwarding`.
    fn forwards_text_ids(&self, value: &Value) -> bool {
        let engine_inputs = ["input_embeds", "image_data", "video_data", "audio_data"];
        !self.disable_input_ids_forwarding && engine_inputs.iter().all(|key| value[key].is_null())
    }

    /// Text `input` as the engine's tokens, one row per prompt; `None` for other
    /// input and for text the engine rejects: mixed lists and blank prompts.
    fn tokenize_input_text(&self, model: &ModelId, input: &Value) -> Option<Vec<Vec<u32>>> {
        let texts = match input {
            Value::String(text) => vec![text.as_str()],
            Value::Array(items) if items.first()?.is_string() => {
                items.iter().map(Value::as_str).collect::<Option<_>>()?
            }
            _ => return None,
        };
        // Python's `str.strip()` also strips U+001C..U+001F.
        let blank = |text: &&str| {
            text.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
                .is_empty()
        };
        if texts.iter().any(blank) || !self.tokenizers.can_encode_prompt(&model.0) {
            return None;
        }
        // One handoff for the whole batch: each `encode_prompt` inside runs inline.
        crate::off_worker::run(|| {
            texts
                .into_iter()
                .map(|text| self.tokenizers.encode_prompt(&model.0, text))
                .collect()
        })
    }
}

/// SGLang upstream's coarse bytes-per-token estimate; only relative load ordering matters.
const BYTES_PER_TOKEN_ESTIMATE: usize = 4;

pub(super) const CHAT_PATH: &str = "/v1/chat/completions";
pub(super) const COMPLETIONS_PATH: &str = "/v1/completions";
pub(super) const RESPONSES_PATH: &str = "/v1/responses";
pub(super) const GENERATE_PATH: &str = "/generate";
pub(super) const EMBEDDINGS_PATH: &str = "/v1/embeddings";
pub(super) const CLASSIFY_PATH: &str = "/v1/classify";
pub(super) const RERANK_PATH: &str = "/v1/rerank";

/// The engine's KV namespace for a request on `path`, from the fields SGLang
/// reads there: `model: "base:adapter"` (OpenAI routes) wins over `lora_path`,
/// and only generation honors `cache_salt`.
pub(super) fn cache_namespace(path: &str, body: &Value) -> CacheNamespace {
    let openai = matches!(path, CHAT_PATH | COMPLETIONS_PATH | EMBEDDINGS_PATH);
    let generates = matches!(path, CHAT_PATH | COMPLETIONS_PATH | GENERATE_PATH);
    let model_adapter = body["model"]
        .as_str()
        .filter(|_| openai)
        .and_then(|model| model.split_once(':'))
        .map(|(_, adapter)| adapter.trim())
        .filter(|adapter| !adapter.is_empty())
        .map(str::to_owned);
    let lora_name = match model_adapter {
        Some(adapter) => Ok(Some(adapter)),
        None if openai || generates => namespace_field(&body["lora_path"]),
        None => Ok(None),
    };
    let cache_salt = match generates {
        true => namespace_field(&body["cache_salt"]),
        false => Ok(None),
    };
    match (lora_name, cache_salt) {
        (Ok(lora_name), Ok(cache_salt)) => CacheNamespace {
            cache_salt,
            lora_name,
            ambiguous: false,
        },
        _ => CacheNamespace {
            ambiguous: true,
            ..CacheNamespace::default()
        },
    }
}

/// A namespace field's value; `Err` when a per-prompt list names several.
/// A uniform list counts as its one value, as SGLang normalizes it.
fn namespace_field(value: &Value) -> Result<Option<String>, ()> {
    let value = match value {
        Value::Array(items) if items.windows(2).any(|pair| pair[0] != pair[1]) => return Err(()),
        Value::Array(items) => items.first().unwrap_or(&Value::Null),
        value => value,
    };
    Ok(value.as_str().filter(|s| !s.is_empty()).map(str::to_owned))
}

/// Prefill tokens charged per image/video/audio part; arbitrary, since the
/// router cannot run the engine's multimodal processor.
const MEDIA_PART_TOKEN_ESTIMATE: usize = 8192;

/// Validated routing inputs and the original body, ready for worker selection.
///
/// Each `/generate` prompt and `n` sample is its own engine request: input and output
/// counts sum over them, while the sequence counts bound the longest.
pub(super) struct PreparedRequest {
    /// Engine endpoint the request is forwarded to.
    pub(super) path: &'static str,
    pub(super) model: ModelId,
    pub(super) streaming: bool,
    /// Output budget, for decode KV; unknown if any prompt leaves it unset.
    pub(super) output_tokens: Option<u64>,
    pub(super) body: Bytes,
    pub(super) tokens: Option<RequestTokens>,
    /// The engine KV namespace `tokens` are cached under.
    pub(super) cache_namespace: CacheNamespace,
    /// Token count for routing/load accounting; estimated from body size when unavailable.
    pub(super) input_token_count: usize,
    /// The longest prompt, for bucket and context checks.
    pub(super) sequence_token_count: usize,
    /// The longest prompt plus its own output budget.
    pub(super) expected_peak_sequence_tokens: Option<u64>,
    pub(super) caller_set_rid: bool,
    pub(super) fans_out: bool,
    /// Prefill cannot perform user cache accounting or supply the internal stream.
    requires_decode: bool,
    /// Media items of chat `messages`, `/generate` or typed `Generate` media
    /// fields, or multimodal embeddings and rerank inputs, for the access log.
    pub(super) media: MediaCounts,
    /// Whether chat forwards `tokens` as `input_ids`; `None` for `/generate`,
    /// embeddings, classify and rerank, which prepare their own body.
    input_ids_forwarding: Option<InputIdsForwarding>,
    /// Set by the first outgoing body, so a retry does not book it again.
    forwarding_booked: bool,
    /// Prefill work charged to the prefill dispatch slot; `None` means `input_token_count`.
    prefill_token_override: Option<usize>,
    parsed_body: Option<Value>,
    sampling_defaults: Vec<(SamplingField, Number)>,
    /// Turns the engine's `/generate` response back into the OpenAI one.
    pub(super) responder: Option<Responder>,
    pub(super) prefill_metadata: PrefillMetadata,
}

impl Preprocessor {
    /// OpenAI chat and completions go to the engine's `/generate` when SGLang's
    /// OpenAI layer is reproduced for them, else to its own route as sent.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn openai(
        &self,
        openai_settings: Option<&OpenAiSettings>,
        mistral_common: bool,
        path: &'static str,
        model: ModelId,
        fields: RoutingFields,
        headers: &HeaderMap,
        mut body: Bytes,
        needs_request_tokens: bool,
        needs_token_count: bool,
        strict_lowering: bool,
    ) -> Result<PreparedRequest, ApiError> {
        // MiniMax-M3.1's thinking contract, before anything renders or forwards the
        // body, so the engine and the router's render see the same request.
        if path == CHAT_PATH && self.tokenizers.is_minimax_m31(&model.0) {
            if let Ok(mut value) = serde_json::from_slice::<Value>(&body) {
                if enforce_minimax_m31_thinking(&mut value)? {
                    body = Bytes::from(serde_json::to_vec(&value).map_err(|_| invalid_request())?);
                }
            }
        }
        // The fleet's sampling contract applies to the client's body on both routes.
        let sampling_defaults =
            resolve_sampling_defaults(&self.sampling_overrides, &fields, &self.metrics)?;
        // Native Responses never passes through chat rendering or strict lowering.
        if path != RESPONSES_PATH {
            let lowered = if let Some(reason) = fields.worker_only {
                // Generate cannot carry trusted cache identity, TTL or internal stream options.
                Err(reason)
            } else {
                let defaults: Vec<_> = sampling_defaults
                    .iter()
                    .map(|(field, value)| (field.wire_name(), value.to_string()))
                    .collect();
                let with_defaults = append_fields(&body, &defaults).unwrap_or_else(|| body.clone());
                self.lower_openai(openai_settings, path, &model, headers, &with_defaults)
                    .and_then(|(generate, responder)| {
                        let generate =
                            serde_json::to_value(generate).map_err(|_| "generate_serialization")?;
                        Ok((generate, responder))
                    })
            };
            self.metrics
                .record_openai_route(&model.0, lowered.as_ref().err().copied());
            if let (true, Err(reason)) = (strict_lowering, &lowered) {
                return Err(ApiError::OpenAiLowering(reason));
            }
            if let Ok((mut generate, responder)) = lowered {
                // Null fields are `GenerateReqInput`'s defaults; dropping them keeps the
                // router's own `routed_dp_rank` and bootstrap fields from duplicating keys.
                if let Value::Object(fields) = &mut generate {
                    fields.retain(|_, value| !value.is_null());
                }
                if path == CHAT_PATH {
                    self.metrics
                        .record_input_ids_forwarding(&model.0, InputIdsForwarding::Forwarded);
                }
                return Ok(PreparedRequest {
                    responder: Some(responder),
                    media: fields.media,
                    ..self.generate_value(model, generate, None)?
                });
            }
        }
        // Router-rendered `input_ids` go only into chat; completions and Responses pass through.
        // With router-rendered IDs the K3 worker treats the three-token generation
        // prefix as caller input, losing its position and charging it as prompt usage.
        let worker_renders_kimi = fields.worker_only.is_some()
            && self.tokenizers.chat_model().chat_encoding_spec.as_deref() == Some("kimi_k3");
        let forwarding_scope = (path == CHAT_PATH).then(|| self.forwarding_scope(&model));
        let can_forward_input_ids = !worker_renders_kimi
            && forwarding_scope.is_some_and(|scope| scope != ForwardingScope::Never);
        // Native Responses may contain tools and stored history that chat cannot render.
        let needs_tokens = path != RESPONSES_PATH
            && should_tokenize_request(can_forward_input_ids, needs_request_tokens);
        let count_only = path == CHAT_PATH && !needs_tokens && needs_token_count;
        // Parse the full body only when rendering or routing needs tokens.
        let parsed_body = (needs_tokens || count_only)
            .then(|| serde_json::from_slice(&body))
            .transpose()
            .map_err(|_| invalid_request())?;
        let tokens = parsed_body
            .as_ref()
            .filter(|_| needs_tokens)
            .and_then(|parsed_body| {
                request_tokens_for_worker(&self.tokenizers, &model, parsed_body, mistral_common)
            });
        // Routing tokens can replace engine tokenization only for supported chat templates.
        let forwarding = forwarding_scope.map(|scope| {
            if worker_renders_kimi && scope != ForwardingScope::Never {
                InputIdsForwarding::Ineligible
            } else {
                input_ids_forwarding(scope, parsed_body.as_ref(), tokens.as_ref())
            }
        });
        let input_tokens = input_token_count(tokens.as_ref(), &body);
        let output_tokens = fields.requested_max_output_tokens();
        // A routing weight only; capacity admission keeps `input_tokens`.
        let text_tokens = (tokens.as_ref().map(|t| t.ids.len())).or_else(|| {
            parsed_body
                .as_ref()
                .filter(|_| count_only)
                .map(estimate_text_tokens)
        });
        let prefill_token_override = Some(estimate_prefill_work(
            parsed_body.as_ref(),
            text_tokens,
            body.len(),
            text_tokens.map_or(input_tokens, |n| n.max(1)),
        ));
        let streaming = fields.stream.unwrap_or(false);
        let fans_out = path != RESPONSES_PATH
            && (requests_multiple_samples(&fields, &sampling_defaults)
                || (path == COMPLETIONS_PATH && fields.prompt_batch));
        // The engine keeps one sample's tensor and sums `usage` over all of them.
        let merges_routed_experts = fields.return_routed_experts
            && !fields.routed_experts_start_unusable
            && !streaming
            && !fans_out;
        Ok(PreparedRequest {
            path,
            model,
            streaming,
            output_tokens,
            input_token_count: input_tokens,
            sequence_token_count: input_tokens,
            expected_peak_sequence_tokens: output_tokens
                .map(|output| (input_tokens as u64).saturating_add(output)),
            body,
            tokens,
            cache_namespace: parsed_body
                .as_ref()
                .map(|body| cache_namespace(path, body))
                .unwrap_or_default(),
            prefill_token_override,
            caller_set_rid: fields.caller_set_rid,
            fans_out,
            requires_decode: fields.worker_only.is_some(),
            media: fields.media,
            input_ids_forwarding: forwarding,
            forwarding_booked: false,
            parsed_body,
            sampling_defaults,
            responder: None,
            prefill_metadata: PrefillMetadata {
                routed_experts_start: merges_routed_experts
                    .then(|| fields.routed_experts_start_len.unwrap_or(0)),
                layout: if path == CHAT_PATH && fields.return_meta_info {
                    Layout::OPENAI_META_INFO
                } else {
                    Layout::OPENAI
                },
                ..PrefillMetadata::default()
            },
        })
    }

    /// The engine's `GenerateReqInput`. With a tokenizer loaded, `text` becomes
    /// `input_ids` here, so the engine skips tokenizing and routing sees its tokens.
    pub(super) fn generate(
        &self,
        model: ModelId,
        body: Bytes,
    ) -> Result<PreparedRequest, ApiError> {
        let value = Value::Object(serde_json::from_slice(&body).map_err(|_| invalid_request())?);
        let input_logprobs = value["return_logprob"] == true;
        let routed_experts_start = (value["return_routed_experts"] == true)
            .then(|| routed_experts_start_len(&value["routed_experts_start_len"]))
            .flatten();
        let mut request = self.generate_value(model, value, Some(body))?;
        if !request.streaming {
            request.prefill_metadata = PrefillMetadata {
                input_logprobs: input_logprobs && !request.fans_out,
                routed_experts_start,
                layout: Layout::NATIVE,
            };
        }
        Ok(request)
    }

    /// [`Self::generate`] over a parsed body: the client's `body` gets the
    /// fleet's sampling overrides, while a lowered OpenAI body (`None`) had them
    /// applied to the OpenAI request.
    fn generate_value(
        &self,
        model: ModelId,
        mut value: Value,
        body: Option<Bytes>,
    ) -> Result<PreparedRequest, ApiError> {
        let stream =
            Option::<bool>::deserialize(&value["stream"]).map_err(|_| invalid_request())?;
        let mut rewrite = match body {
            Some(_) => self.apply_sampling_overrides(&mut value)?,
            None => true,
        };
        let text_ids = self.tokenize_text(&model, &value);
        // Routing sees `text` as the engine's ids, whether or not they are forwarded.
        let routed = text_ids.as_ref().map(|ids| json!({ "input_ids": ids }));
        let routed = routed.as_ref().unwrap_or(&value);
        let tokens = request_tokens_for(&self.tokenizers, &model, routed);
        let batch = batch_prompt_tokens(routed);
        if let Some(input_ids) = text_ids.filter(|_| self.forwards_text_ids(&value)) {
            let fields = value.as_object_mut().expect("parsed as an object");
            fields.remove("text");
            fields.insert("input_ids".into(), input_ids);
            rewrite = true;
        }
        let body = match body {
            Some(body) if !rewrite => body,
            _ => serde_json::to_vec(&value)
                .map_err(|error| ApiError::Internal(error.into()))?
                .into(),
        };
        let samples = parallel_samples(&value);
        let fans_out = batch.is_some() || samples > 1;
        let lengths = batch.unwrap_or_else(|| {
            let embeds = input_embeds(&value).map(|rows| rows.len().max(1));
            vec![embeds.unwrap_or_else(|| input_token_count(tokens.as_ref(), &body))]
        });
        let outputs: Option<Vec<u64>> = match &value["sampling_params"] {
            Value::Array(params) if params.len() == lengths.len() => params
                .iter()
                .map(|params| params["max_new_tokens"].as_u64())
                .collect(),
            Value::Array(_) => None, // The engine rejects the mismatch.
            params => params["max_new_tokens"]
                .as_u64()
                .map(|output| vec![output; lengths.len()]),
        };
        let sequence_tokens = lengths.iter().copied().max().unwrap_or(1);
        Ok(PreparedRequest {
            path: GENERATE_PATH,
            model,
            streaming: stream.unwrap_or(false),
            output_tokens: outputs.as_ref().map(|outputs| {
                let output = outputs.iter().fold(0, |sum: u64, &o| sum.saturating_add(o));
                output.saturating_mul(samples)
            }),
            input_token_count: lengths
                .iter()
                .sum::<usize>()
                .max(1)
                .saturating_mul(samples as usize),
            sequence_token_count: sequence_tokens,
            expected_peak_sequence_tokens: outputs.map(|outputs| {
                let peaks = lengths.iter().zip(outputs);
                let peaks = peaks.map(|(&input, output)| (input as u64).saturating_add(output));
                peaks.max().unwrap_or(sequence_tokens as u64)
            }),
            body,
            tokens,
            cache_namespace: cache_namespace(GENERATE_PATH, &value),
            prefill_token_override: None,
            caller_set_rid: !value["rid"].is_null(),
            fans_out,
            requires_decode: false,
            media: generate_media(&value),
            input_ids_forwarding: None,
            forwarding_booked: false,
            parsed_body: Some(value),
            sampling_defaults: Vec::new(),
            responder: None,
            prefill_metadata: PrefillMetadata::default(),
        })
    }

    /// The engine's OpenAI `EmbeddingRequest` or its `ClassifyRequest`, whose text
    /// `input` is forwarded as token IDs, as `/generate` forwards `text`.
    pub(super) fn embeddings(
        &self,
        path: &'static str,
        model: ModelId,
        mut body: Bytes,
        mut value: Value,
    ) -> Result<PreparedRequest, ApiError> {
        let batch = is_embedding_batch(&value["input"]);
        let media = embedding_media(&value["input"]);
        let text_ids = self.tokenize_input_text(&model, &value["input"]);
        let forward = !self.disable_input_ids_forwarding;
        // `ClassifyRequest` takes the token IDs of one prompt, not of a batch.
        let takes_ids = !(batch && path == CLASSIFY_PATH);
        if let Some(ids) = text_ids.as_ref().filter(|_| forward && takes_ids) {
            value["input"] = if batch { json!(ids) } else { json!(ids[0]) };
            body = serde_json::to_vec(&value)
                .map_err(|error| ApiError::Internal(error.into()))?
                .into();
        }
        let prompts = text_ids.or_else(|| caller_token_rows(&value["input"]));
        // Context limits apply to each prompt even when the engine must tokenize text.
        let estimate = |item: &Value| estimate_prefill_tokens(text_len(item));
        let lengths: Vec<_> = match (&prompts, &value["input"]) {
            (Some(prompts), _) => prompts.iter().map(|ids| ids.len().max(1)).collect(),
            (None, Value::Array(items)) => items.iter().map(estimate).collect(),
            (None, input) => vec![estimate(input)],
        };
        let tokens = prompts
            .filter(|_| !batch)
            .and_then(|prompts| prompts.into_iter().next())
            .map(|ids| RequestTokens {
                ids,
                rendered_from_chat: false,
            });
        Ok(PreparedRequest {
            tokens,
            cache_namespace: cache_namespace(path, &value),
            prefill_token_override: None,
            caller_set_rid: !value["rid"].is_null(),
            fans_out: batch,
            media,
            ..PreparedRequest::no_output(path, model, body, &lengths)
        })
    }
}

impl PreparedRequest {
    /// SGLang's `V1RerankReqInput`, forwarded as sent: the engine renders and
    /// tokenizes each query-document pair as its own prompt.
    pub(super) fn rerank(model: ModelId, body: Bytes) -> Result<Self, ApiError> {
        let value = Value::Object(serde_json::from_slice(&body).map_err(|_| invalid_request())?);
        // Qwen rerankers include the instruction in every query-document prompt.
        let shared = text_len(&value["instruct"]) + text_len(&value["query"]);
        let lengths: Vec<_> = value["documents"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|document| estimate_prefill_tokens(shared + text_len(document)))
            .collect();
        Ok(Self {
            // Each document is its own engine request, and the engine reads no `rid`.
            fans_out: true,
            media: rerank_media(&value),
            ..Self::no_output(RERANK_PATH, model, body, &lengths)
        })
    }
}

impl Preprocessor {
    /// A single native gRPC prompt; additions travel as typed fields.
    pub(super) fn typed(
        &self,
        model: ModelId,
        view: &RoutingView,
    ) -> Result<PreparedRequest, ApiError> {
        let tokens = match (view.input_ids, view.text) {
            (Some(ids), _) => Some(
                ids.iter()
                    .map(|&id| u32::try_from(id))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| {
                        ApiError::BadRequest(
                            "input_ids must contain unsigned 32-bit token IDs".into(),
                        )
                    })?,
            ),
            (None, Some(text)) => self.tokenizers.encode_prompt(&model.0, text),
            _ => None,
        };
        let estimate = || estimate_prefill_tokens(view.text.map_or(0, str::len));
        let input = tokens.as_ref().map_or_else(estimate, Vec::len).max(1);
        let tokens = tokens.map(|ids| RequestTokens {
            ids,
            rendered_from_chat: false,
        });
        let caller_set_rid = view.rid.is_some();
        let fields = RoutingFields::typed(view);
        let sampling_defaults =
            resolve_sampling_defaults(&self.sampling_overrides, &fields, &self.metrics)?;
        let fans_out = requests_multiple_samples(&fields, &sampling_defaults);
        let samples = sample_count(&fields, &sampling_defaults);
        let output = view
            .sampling_params
            .and_then(|params| params.max_new_tokens);
        let output = output.and_then(|output| u64::try_from(output).ok());
        Ok(PreparedRequest {
            path: GENERATE_PATH,
            model,
            streaming: view.stream,
            output_tokens: output.map(|output| output.saturating_mul(samples)),
            body: Bytes::new(),
            tokens,
            input_token_count: input.saturating_mul(samples as usize),
            sequence_token_count: input,
            expected_peak_sequence_tokens: output
                .map(|output| (input as u64).saturating_add(output)),
            caller_set_rid,
            fans_out,
            requires_decode: false,
            media: view.media,
            input_ids_forwarding: None,
            forwarding_booked: false,
            responder: None,
            prefill_metadata: PrefillMetadata::default(),
            parsed_body: None,
            cache_namespace: CacheNamespace::default(),
            prefill_token_override: None,
            sampling_defaults,
        })
    }
}

impl PreparedRequest {
    /// Defaults the sampling contract adds, for a typed request's fields.
    pub(super) fn sampling_defaults(&self) -> Vec<(SamplingField, f64)> {
        let defaults = self.sampling_defaults.iter();
        defaults
            .filter_map(|(field, value)| Some((*field, value.as_f64()?)))
            .collect()
    }

    /// A request of `lengths` prompts that generates nothing. No PD serves it,
    /// so it keeps no parsed body for bootstrap fields.
    /// A single-prompt, single-sample text generation whose whole output is the
    /// at most one token a PD prefill samples itself.
    pub(super) fn wants_at_most_one_token(&self) -> bool {
        matches!(self.path, CHAT_PATH | COMPLETIONS_PATH | GENERATE_PATH)
            && !self.fans_out
            && !self.requires_decode
            && matches!(self.output_tokens, Some(0 | 1))
    }

    /// A one-prompt `/generate` with this output budget, for dispatch tests.
    #[cfg(test)]
    pub(super) fn test_generate(output_tokens: Option<u64>) -> Self {
        Self {
            output_tokens,
            ..Self::no_output(GENERATE_PATH, ModelId("m".into()), Bytes::new(), &[4])
        }
    }

    fn no_output(path: &'static str, model: ModelId, body: Bytes, lengths: &[usize]) -> Self {
        let sequence_tokens = lengths.iter().copied().max().unwrap_or(1);
        Self {
            path,
            model,
            streaming: false,
            output_tokens: Some(0),
            input_token_count: lengths.iter().sum::<usize>().max(1),
            sequence_token_count: sequence_tokens,
            expected_peak_sequence_tokens: Some(sequence_tokens as u64),
            body,
            tokens: None,
            cache_namespace: CacheNamespace::default(),
            prefill_token_override: None,
            caller_set_rid: false,
            fans_out: false,
            requires_decode: false,
            media: MediaCounts::default(),
            input_ids_forwarding: None,
            forwarding_booked: false,
            parsed_body: None,
            sampling_defaults: Vec::new(),
            responder: None,
            prefill_metadata: PrefillMetadata::default(),
        }
    }

    /// Prefill tokens charged to the prefill worker's dispatch slot.
    pub(super) fn prefill_token_estimate(&self) -> usize {
        self.prefill_token_override
            .unwrap_or(self.input_token_count)
    }

    /// Whether the engine endpoint honors a routed DP rank; embeddings, classify
    /// and rerank take none.
    pub(super) fn accepts_dp_rank(&self) -> bool {
        !matches!(self.path, EMBEDDINGS_PATH | CLASSIFY_PATH | RERANK_PATH)
    }

    pub(super) fn engine_rid(&self, pd_mode: bool) -> Option<String> {
        // Caller IDs are unsafe for prefix aborts and fan-out regenerates IDs.
        // Single-sample PD replaces a caller ID with a fixed-length private one,
        // shared by both sides, so cancellation can target the right request.
        if self.fans_out || (self.caller_set_rid && !pd_mode) {
            return None;
        }
        if pd_mode {
            return Some(format!("sgl-router-{}", uuid::Uuid::new_v4()));
        }
        let id = uuid::Uuid::new_v4().simple();
        Some(match self.path {
            // The engine echoes `request_id` as the response ID; keep its default shape.
            RESPONSES_PATH => format!("resp_{id}"),
            _ => id.to_string(),
        })
    }

    /// The caller's own request ID, logged when PD replaces it with a private one.
    pub(super) fn caller_rid(&self) -> Option<String> {
        if !self.caller_set_rid {
            return None;
        }
        let reparsed;
        let body = match &self.parsed_body {
            Some(body) => body,
            None => {
                reparsed = serde_json::from_slice::<Value>(&self.body).ok()?;
                &reparsed
            }
        };
        let rid = body
            .get(self.request_id_key())
            .filter(|rid| !rid.is_null())?;
        Some(rid.as_str().map_or_else(|| rid.to_string(), str::to_owned))
    }

    /// The body key carrying the engine request ID.
    fn request_id_key(&self) -> &'static str {
        match self.path {
            RESPONSES_PATH => "request_id",
            _ => "rid",
        }
    }

    /// The engine body for one dispatch attempt; each attempt brings its own
    /// bootstrap fields and rid.
    pub(super) fn outgoing_body(
        &mut self,
        metrics: &MetricsRegistry,
        bootstrap: Option<&BootstrapFields>,
        engine_rid: Option<&str>,
    ) -> Result<Bytes, ApiError> {
        if self.body.is_empty() {
            return Ok(self.body.clone());
        }
        let input_ids = self
            .tokens
            .as_ref()
            .filter(|_| self.input_ids_forwarding == Some(InputIdsForwarding::Forwarded))
            .map(|tokens| tokens.ids.as_slice());
        let rid_key = self.request_id_key();
        // The first attempt consumes the cached parse; a retry re-parses `body`.
        let body = build_outgoing_body(
            &self.body,
            self.parsed_body.take(),
            input_ids,
            bootstrap,
            &self.sampling_defaults,
            engine_rid.map(|rid| (rid_key, rid)),
        )?;
        // Book only after the outgoing body exists; a request rejected here
        // (an f64-overflow literal re-parsed for PD bootstrap) was never dispatched.
        if let (Some(forwarding), false) = (self.input_ids_forwarding, self.forwarding_booked) {
            self.forwarding_booked = true;
            metrics.record_input_ids_forwarding(&self.model.0, forwarding);
            if forwarding == InputIdsForwarding::TokenizeFailed {
                metrics.record_ingress_tokenize_error(&self.model.0);
            }
        }
        Ok(body)
    }
}

fn header_str<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).and_then(|value| value.to_str().ok())
}

/// `input_embeds`, which the engine reads only without `text` and `input_ids`.
fn input_embeds(value: &Value) -> Option<&Vec<Value>> {
    value["input_embeds"]
        .as_array()
        .filter(|_| value["text"].is_null() && value["input_ids"].is_null())
}

/// Per-prompt token counts of a batch: exact for nested `input_ids` or
/// `input_embeds`, estimated for a `text` list. `None` for a single prompt.
fn batch_prompt_tokens(value: &Value) -> Option<Vec<usize>> {
    if let Some(texts) = value["text"].as_array() {
        let estimate = |text: &Value| estimate_prefill_tokens(text.as_str().map_or(0, str::len));
        return Some(texts.iter().map(estimate).collect());
    }
    let rows = value["input_ids"]
        .as_array()
        .filter(|rows| rows.first().is_some_and(Value::is_array))
        .or_else(|| {
            input_embeds(value).filter(|rows| rows.first().is_some_and(|r| r[0].is_array()))
        })?;
    Some(
        rows.iter()
            .map(|row| row.as_array().map_or(0, Vec::len).max(1))
            .collect(),
    )
}

/// Samples per prompt, at least one; beam search returns its `n` from one request.
fn parallel_samples(value: &Value) -> u64 {
    let params = match &value["sampling_params"] {
        Value::Array(batch) => batch.first().unwrap_or(&Value::Null),
        params => params,
    };
    match params["beam_width"].as_u64() {
        Some(width) if width > 1 => 1,
        _ => params["n"].as_u64().unwrap_or(1).max(1),
    }
}

/// An embeddings body and the model it names; chat completions also require one.
pub(super) fn parse_embedding_request(body: &Bytes) -> Result<(ModelId, Value), ApiError> {
    let value = Value::Object(serde_json::from_slice(body).map_err(|_| invalid_request())?);
    let model = Option::<String>::deserialize(&value["model"])
        .map_err(|_| invalid_request())?
        .ok_or_else(|| ApiError::BadRequest("missing `model` field".into()))?;
    Ok((ModelId(model), value))
}

/// Whether the engine runs an embedding `input` as a batch: any list but one
/// of token IDs or a single multimodal item (`serving_embedding.py`).
fn is_embedding_batch(input: &Value) -> bool {
    match input.as_array().map(Vec::as_slice) {
        Some([first, ..]) if first.is_number() => false,
        Some([only]) if only.is_object() => false,
        Some(items) => !items.is_empty(),
        None => false,
    }
}

/// Prompt text bytes of a string, a multimodal item or a list of content parts;
/// image tokens are the engine's to count.
fn text_len(content: &Value) -> usize {
    match content {
        Value::Array(parts) => parts.iter().map(text_len).sum(),
        content => content
            .as_str()
            .or(content["text"].as_str())
            .map_or(0, str::len),
    }
}

/// Caller token IDs, one flat list or a row per prompt; `None` if malformed,
/// which the engine reports.
fn caller_token_rows(input: &Value) -> Option<Vec<Vec<u32>>> {
    match input.as_array()?.first()? {
        Value::Number(_) => Some(vec![Vec::deserialize(input).ok()?]),
        Value::Array(_) => Vec::deserialize(input).ok(),
        _ => None,
    }
}

/// Pydantic's lax bool for JSON values, matching the processor's crate-private
/// pydantic_bool. An invalid value is distinct from false and from omission.
fn worker_bool(value: &Value) -> Option<bool> {
    match value {
        Value::Bool(b) => Some(*b),
        Value::Number(n) => match n.as_f64()? {
            0.0 => Some(false),
            1.0 => Some(true),
            _ => None,
        },
        Value::String(s) if s.len() <= 5 => match s.to_ascii_lowercase().as_str() {
            "0" | "off" | "f" | "false" | "n" | "no" => Some(false),
            "1" | "on" | "t" | "true" | "y" | "yes" => Some(true),
            _ => None,
        },
        _ => None,
    }
}

/// Routing and sampling fields retained by the lightweight request parser.
#[derive(Debug, Default)]
pub(super) struct RoutingFields {
    stream: Option<bool>,
    /// Reason the original OpenAI route must handle this request.
    worker_only: Option<&'static str>,
    pub(super) model: Option<String>,
    max_tokens: Option<u64>,
    max_completion_tokens: Option<u64>,
    /// Responses API output budget; read only from Responses bodies.
    max_output_tokens: Option<u64>,
    sampling: [SamplingValue; SamplingField::ALL.len()],
    // Preserve both string and list IDs without retaining their contents.
    caller_set_rid: bool,
    /// A completions `prompt` listing several prompts, as strings or id lists.
    prompt_batch: bool,
    /// Media content parts of chat `messages`, counted without retaining them.
    media: MediaCounts,
    return_routed_experts: bool,
    routed_experts_start_len: Option<i64>,
    /// The engine may still coerce a value serde cannot read as an integer.
    routed_experts_start_unusable: bool,
    /// Chat only: the engine moves the tensor into `choices[].meta_info`.
    return_meta_info: bool,
}

impl RoutingFields {
    /// A typed request's stream flag and sampling contract fields.
    fn typed(view: &RoutingView) -> Self {
        let mut fields = Self {
            stream: Some(view.stream),
            ..Self::default()
        };
        if let Some(params) = view.sampling_params {
            for field in SamplingField::ALL {
                if let Some(value) = sampling_value(params, field) {
                    fields.sampling[field.index()] = SamplingValue::Number(value);
                }
            }
        }
        fields
    }
}

/// Null is absent; unrepresentable values are rejected only under a sampling contract.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
enum SamplingValue {
    #[default]
    Absent,
    Number(f64),
    Unusable,
}

/// Cap numeric-string parsing and its stack buffer at 64 bytes.
const MAX_SAMPLING_NUMERIC_LEN: usize = 64;

/// Match engine coercion: trim ordinary numbers, but preserve whitespace for underscored ones.
fn parse_engine_numeric_string(input: &str) -> Option<f64> {
    let trimmed = input.trim();
    if trimmed.len() > MAX_SAMPLING_NUMERIC_LEN {
        return None;
    }
    if let Ok(number) = trimmed.parse::<f64>() {
        return Some(number);
    }
    if input.len() > MAX_SAMPLING_NUMERIC_LEN
        || !input.contains('_')
        || input.starts_with('_')
        || input.ends_with('_')
        || input.contains("__")
    {
        return None;
    }
    // Bound numeric parsing and keep underscore removal on the stack.
    let mut normalized = [0u8; MAX_SAMPLING_NUMERIC_LEN];
    let mut length = 0;
    for &byte in input.as_bytes() {
        if byte != b'_' {
            normalized[length] = byte;
            length += 1;
        }
    }
    std::str::from_utf8(&normalized[..length])
        .ok()?
        .parse()
        .ok()
}

impl<'de> Deserialize<'de> for SamplingValue {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct ValueVisitor;
        impl<'de> serde::de::Visitor<'de> for ValueVisitor {
            type Value = SamplingValue;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a sampling parameter value")
            }

            fn visit_i64<E>(self, v: i64) -> Result<SamplingValue, E> {
                Ok(SamplingValue::Number(v as f64))
            }

            fn visit_u64<E>(self, v: u64) -> Result<SamplingValue, E> {
                Ok(SamplingValue::Number(v as f64))
            }

            fn visit_f64<E>(self, v: f64) -> Result<SamplingValue, E> {
                Ok(SamplingValue::Number(v))
            }

            fn visit_str<E>(self, v: &str) -> Result<SamplingValue, E> {
                Ok(parse_engine_numeric_string(v)
                    .map_or(SamplingValue::Unusable, SamplingValue::Number))
            }

            fn visit_unit<E>(self) -> Result<SamplingValue, E> {
                Ok(SamplingValue::Absent)
            }

            fn visit_bool<E>(self, v: bool) -> Result<SamplingValue, E> {
                Ok(SamplingValue::Number(if v { 1.0 } else { 0.0 }))
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<SamplingValue, A::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(SamplingValue::Unusable)
            }

            fn visit_map<M: serde::de::MapAccess<'de>>(
                self,
                mut map: M,
            ) -> Result<SamplingValue, M::Error> {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(SamplingValue::Unusable)
            }
        }
        d.deserialize_any(ValueVisitor)
    }
}

#[derive(Debug, Clone, Copy)]
enum RoutingKey {
    Stream,
    Model,
    MaxTokens,
    MaxCompletionTokens,
    MaxOutputTokens,
}

impl RoutingKey {
    const fn bit(self) -> u8 {
        match self {
            Self::Stream => 1 << 0,
            Self::Model => 1 << 1,
            Self::MaxTokens => 1 << 2,
            Self::MaxCompletionTokens => 1 << 3,
            Self::MaxOutputTokens => 1 << 4,
        }
    }

    const fn wire_name(self) -> &'static str {
        match self {
            Self::Stream => "stream",
            Self::Model => "model",
            Self::MaxTokens => "max_tokens",
            Self::MaxCompletionTokens => "max_completion_tokens",
            Self::MaxOutputTokens => "max_output_tokens",
        }
    }
}

enum RequestKey {
    Routing(RoutingKey),
    Sampling(SamplingField),
    Rid,
    /// The Responses API request ID (`request_id`).
    RequestId,
    CacheAccounting,
    TopLogprobs,
    StreamOptions,
    Prompt,
    Messages,
    ReturnRoutedExperts,
    RoutedExpertsStartLen,
    ReturnMetaInfo,
    Other,
}

impl RequestKey {
    /// Chat and completions parse as before; Responses reads its own budget and ID keys.
    fn for_responses(self, responses: bool) -> Self {
        match (responses, self) {
            (false, Self::Routing(RoutingKey::MaxOutputTokens) | Self::RequestId) => Self::Other,
            (
                true,
                Self::Routing(RoutingKey::MaxTokens | RoutingKey::MaxCompletionTokens)
                | Self::Rid
                | Self::Prompt
                | Self::Messages
                | Self::CacheAccounting
                | Self::TopLogprobs
                | Self::StreamOptions
                | Self::ReturnRoutedExperts
                | Self::RoutedExpertsStartLen
                | Self::ReturnMetaInfo,
            ) => Self::Other,
            (true, Self::RequestId) => Self::Rid,
            (_, key) => key,
        }
    }
}

impl<'de> Deserialize<'de> for RequestKey {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct KeyVisitor;
        impl serde::de::Visitor<'_> for KeyVisitor {
            type Value = RequestKey;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a request field name")
            }

            fn visit_str<E>(self, v: &str) -> Result<RequestKey, E> {
                Ok(match v {
                    "stream" => RequestKey::Routing(RoutingKey::Stream),
                    "stream_options" => RequestKey::StreamOptions,
                    "top_logprobs" => RequestKey::TopLogprobs,
                    "cache_user_id" | "prompt_cache_options" => RequestKey::CacheAccounting,
                    "model" => RequestKey::Routing(RoutingKey::Model),
                    "max_tokens" => RequestKey::Routing(RoutingKey::MaxTokens),
                    "max_completion_tokens" => RequestKey::Routing(RoutingKey::MaxCompletionTokens),
                    "max_output_tokens" => RequestKey::Routing(RoutingKey::MaxOutputTokens),
                    "rid" => RequestKey::Rid,
                    "request_id" => RequestKey::RequestId,
                    "prompt" => RequestKey::Prompt,
                    "messages" => RequestKey::Messages,
                    "return_routed_experts" => RequestKey::ReturnRoutedExperts,
                    "routed_experts_start_len" => RequestKey::RoutedExpertsStartLen,
                    "return_meta_info" => RequestKey::ReturnMetaInfo,
                    other => match SamplingField::from_wire_name(other) {
                        Some(field) => RequestKey::Sampling(field),
                        None => RequestKey::Other,
                    },
                })
            }
        }
        d.deserialize_str(KeyVisitor)
    }
}

struct RoutingFieldsVisitor {
    read_sampling: bool,
    path: &'static str,
}

impl<'de> serde::de::Visitor<'de> for RoutingFieldsVisitor {
    type Value = RoutingFields;

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("a JSON object")
    }

    fn visit_map<M: serde::de::MapAccess<'de>>(
        self,
        mut map: M,
    ) -> Result<RoutingFields, M::Error> {
        let mut fields = RoutingFields::default();
        let mut seen_routing_keys = 0u8;
        let mut has_top_logprobs = false;
        let mut coerced_off = false;
        while let Some(key) = map.next_key::<RequestKey>()? {
            match key.for_responses(self.path == RESPONSES_PATH) {
                RequestKey::Routing(field) => {
                    if seen_routing_keys & field.bit() != 0 {
                        return Err(serde::de::Error::custom(format_args!(
                            "duplicate field `{}`",
                            field.wire_name()
                        )));
                    }
                    // Track keys separately so even a repeated null is rejected.
                    seen_routing_keys |= field.bit();
                    match field {
                        RoutingKey::Stream => fields.stream = map.next_value()?,
                        RoutingKey::Model => fields.model = map.next_value()?,
                        RoutingKey::MaxTokens => fields.max_tokens = map.next_value()?,
                        RoutingKey::MaxCompletionTokens => {
                            fields.max_completion_tokens = map.next_value()?
                        }
                        RoutingKey::MaxOutputTokens => {
                            fields.max_output_tokens = map.next_value()?
                        }
                    }
                }
                RequestKey::Sampling(field) => {
                    // Match the engine's last-value-wins behavior for sampling fields.
                    fields.sampling[field.index()] = if self.read_sampling {
                        map.next_value()?
                    } else {
                        map.next_value::<IgnoredAny>()?;
                        SamplingValue::Unusable
                    };
                }
                RequestKey::Rid => {
                    fields.caller_set_rid = map.next_value::<Option<IgnoredAny>>()?.is_some();
                }
                RequestKey::Prompt => {
                    let prompt = map.next_value::<Value>()?;
                    fields.prompt_batch =
                        prompt.get(0).is_some_and(|p| p.is_string() || p.is_array());
                }
                RequestKey::Messages => {
                    fields.media = map.next_value::<MessagesMedia>()?.0;
                }
                RequestKey::ReturnRoutedExperts => {
                    fields.return_routed_experts = map.next_value::<Value>()? == true;
                }
                RequestKey::RoutedExpertsStartLen => {
                    let start = routed_experts_start_len(&map.next_value()?);
                    fields.routed_experts_start_unusable = start.is_none();
                    fields.routed_experts_start_len = start;
                }
                RequestKey::ReturnMetaInfo => {
                    fields.return_meta_info = map.next_value::<Value>()? == true;
                }
                RequestKey::CacheAccounting => {
                    if map.next_value::<Option<IgnoredAny>>()?.is_some() {
                        fields.worker_only = Some("cache_accounting");
                    }
                }
                RequestKey::TopLogprobs => {
                    has_top_logprobs = map.next_value::<Option<IgnoredAny>>()?.is_some();
                }
                RequestKey::StreamOptions => {
                    let options = map.next_value::<Value>()?;
                    for key in [
                        "include_internal_content",
                        "include_internal_token_positions",
                    ] {
                        let value = &options[key];
                        if value.is_null() || value == false {
                            continue;
                        }
                        if self.path == CHAT_PATH && worker_bool(value) == Some(false) {
                            coerced_off = true;
                        } else {
                            // True needs the native stream. Invalid input needs worker validation.
                            fields.worker_only.get_or_insert(key);
                            break;
                        }
                    }
                }
                RequestKey::RequestId | RequestKey::Other => {
                    // Validate unrelated JSON without retaining its contents.
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        // A coerced false can now lower, except when the worker must still check
        // top_logprobs against its vocabulary (unavailable in OpenAiSettings).
        if coerced_off && has_top_logprobs {
            fields.worker_only.get_or_insert("top_logprobs");
        }
        Ok(fields)
    }
}

impl<'de> Deserialize<'de> for RoutingFields {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        d.deserialize_map(RoutingFieldsVisitor {
            read_sampling: true,
            path: GENERATE_PATH,
        })
    }
}

fn parse_fields(
    body: &[u8],
    read_sampling: bool,
    path: &'static str,
) -> Result<RoutingFields, serde_json::Error> {
    let mut de = serde_json::Deserializer::from_slice(body);
    let fields = serde::Deserializer::deserialize_map(
        &mut de,
        RoutingFieldsVisitor {
            read_sampling,
            path,
        },
    )?;
    de.end()?;
    Ok(fields)
}

impl RoutingFields {
    /// Only one of these is read per endpoint, so the first present one is the budget.
    fn requested_max_output_tokens(&self) -> Option<u64> {
        self.max_completion_tokens
            .or(self.max_tokens)
            .or(self.max_output_tokens)
    }

    fn sampling_field(&self, field: SamplingField) -> SamplingValue {
        self.sampling[field.index()]
    }
}

/// Tokens support engine offload, cache-aware policies, and bucket size checks.
fn should_tokenize_request(can_forward_input_ids: bool, needs_request_tokens: bool) -> bool {
    can_forward_input_ids || needs_request_tokens
}

/// Null is 0, as on the engine. A value serde cannot read as an integer is
/// None: the engine may still coerce it, so decode's response goes back as is.
fn routed_experts_start_len(value: &Value) -> Option<i64> {
    match value {
        Value::Null => Some(0),
        value => value.as_i64(),
    }
}

// Use the effective n, including injected defaults; unreadable values opt out.
fn requests_multiple_samples(
    fields: &RoutingFields,
    sampling_defaults: &[(SamplingField, Number)],
) -> bool {
    match fields.sampling_field(SamplingField::N) {
        SamplingValue::Number(n) => n > 1.0,
        SamplingValue::Unusable => true,
        SamplingValue::Absent => sampling_defaults
            .iter()
            .find(|(field, _)| *field == SamplingField::N)
            .and_then(|(_, value)| value.as_f64())
            .is_some_and(|n| n > 1.0),
    }
}

/// Samples per prompt: the caller's `n`, else the contract's default; at least one.
fn sample_count(fields: &RoutingFields, sampling_defaults: &[(SamplingField, Number)]) -> u64 {
    let n = match fields.sampling_field(SamplingField::N) {
        SamplingValue::Number(n) => Some(n),
        SamplingValue::Unusable => None,
        SamplingValue::Absent => sampling_defaults
            .iter()
            .find(|(field, _)| *field == SamplingField::N)
            .and_then(|(_, value)| value.as_f64()),
    };
    n.filter(|n| *n >= 1.0).map_or(1, |n| n as u64)
}

/// Keep load accounting available even when tokenization is unavailable.
fn input_token_count(tokens: Option<&RequestTokens>, body: &Bytes) -> usize {
    tokens
        .map(|tokens| tokens.ids.len().max(1))
        .unwrap_or_else(|| estimate_prefill_tokens(body.len()))
}

/// Prefill work of a multimodal chat: text tokens plus
/// [`MEDIA_PART_TOKEN_ESTIMATE`] per media part; other requests keep `input_token_count`.
fn estimate_prefill_work(
    parsed_body: Option<&Value>,
    text_tokens: Option<usize>,
    body_len: usize,
    input_token_count: usize,
) -> usize {
    let Some(value) =
        parsed_body.filter(|v| !has_caller_input_ids(v) && request_has_multimodal_content(v))
    else {
        return input_token_count;
    };
    let (mut parts, mut payload_bytes) = (0usize, 0usize);
    for part in media_parts(value) {
        parts += 1;
        payload_bytes += string_bytes(part);
    }
    let text_tokens = text_tokens
        .unwrap_or_else(|| body_len.saturating_sub(payload_bytes) / BYTES_PER_TOKEN_ESTIMATE);
    text_tokens
        .saturating_add(parts.saturating_mul(MEDIA_PART_TOKEN_ESTIMATE))
        .max(1)
}

/// Token count of a chat body without rendering it: ASCII text at
/// [`BYTES_PER_TOKEN_ESTIMATE`] bytes per token, non-ASCII at 2/3 token per char.
fn estimate_text_tokens(value: &Value) -> usize {
    if has_caller_input_ids(value) {
        if let Some(ids) = value.get("input_ids").and_then(|v| v.as_array()) {
            return ids.len().max(1);
        }
    }
    let (mut ascii, mut wide) = (0usize, 0usize);
    let mut count = |v: &Value| count_text(v, &mut ascii, &mut wide);
    if let Some(messages) = value.get("messages").and_then(|m| m.as_array()) {
        for message in messages {
            match message.get("content").and_then(|c| c.as_array()) {
                Some(parts) => {
                    for part in parts.iter().filter(|p| !is_media_part(p)) {
                        count(part);
                    }
                    for (key, field) in message.as_object().into_iter().flatten() {
                        if key != "content" {
                            count(field);
                        }
                    }
                }
                None => count(message),
            }
        }
    }
    if let Some(tools) = value.get("tools") {
        count(tools);
    }
    (ascii / BYTES_PER_TOKEN_ESTIMATE + wide * 2 / 3).max(1)
}

fn count_text(value: &Value, ascii: &mut usize, wide: &mut usize) {
    match value {
        Value::String(s) => {
            let non_ascii = s.bytes().filter(|b| !b.is_ascii()).count();
            *ascii += s.len() - non_ascii;
            // UTF-8 continuation bytes are counted once per character.
            *wide += s.chars().filter(|c| !c.is_ascii()).count();
        }
        Value::Array(a) => a.iter().for_each(|v| count_text(v, ascii, wide)),
        // Keys are rendered too (tool parameter names, `$defs` names).
        Value::Object(o) => o.iter().for_each(|(k, v)| {
            count_text(&Value::String(k.clone()), ascii, wide);
            count_text(v, ascii, wide);
        }),
        // Rendered as their JSON text (enum values, defaults, bounds).
        Value::Number(n) => *ascii += n.to_string().len(),
        Value::Bool(b) => *ascii += if *b { 4 } else { 5 },
        Value::Null => *ascii += 4,
    }
}

/// Image, video, and audio content parts of every message.
fn media_parts(value: &Value) -> impl Iterator<Item = &Value> {
    value
        .get("messages")
        .and_then(|m| m.as_array())
        .into_iter()
        .flatten()
        .filter_map(|m| m.get("content").and_then(|c| c.as_array()))
        .flatten()
        .filter(|p| is_media_part(p))
}

fn is_media_part(part: &Value) -> bool {
    matches!(
        part.get("type").and_then(|t| t.as_str()),
        Some("image_url" | "video_url" | "audio_url" | "input_audio")
    )
}

/// Total length of the strings inside `value` (base64 payloads, URLs).
fn string_bytes(value: &Value) -> usize {
    match value {
        Value::String(s) => s.len(),
        Value::Array(a) => a.iter().map(string_bytes).sum(),
        Value::Object(o) => o.values().map(string_bytes).sum(),
        _ => 0,
    }
}

fn estimate_prefill_tokens(bytes: usize) -> usize {
    // Never 0: a zero-load entry is invisible to the cache-aware imbalance fast path.
    (bytes / BYTES_PER_TOKEN_ESTIMATE).max(1)
}

/// The engine stores bootstrap rooms as signed int64 values.
pub(super) fn generate_room_id() -> u64 {
    rand::random::<u64>() & (i64::MAX as u64)
}

/// A room with `room % dp_ranks == rank`, which is how decode finds the prefill rank.
pub(super) fn generate_room_id_for_rank(rank: u32, dp_ranks: u32) -> u64 {
    let dp_ranks = u64::from(dp_ranks);
    (generate_room_id() >> 1) / dp_ranks * dp_ranks + u64::from(rank)
}

/// Append JSON-encoded `fields` before the closing brace, so they win over
/// earlier values of the same keys.
pub(super) fn append_fields(body: &Bytes, fields: &[(&str, String)]) -> Option<Bytes> {
    let open = body.iter().position(|&b| b == b'{')?;
    let close = body.iter().rposition(|&b| b == b'}')?;
    if close <= open {
        return None;
    }
    let mut wrote_any = body[open + 1..close]
        .iter()
        .any(|b| !b.is_ascii_whitespace());
    let budget: usize = fields
        .iter()
        .map(|(key, value)| key.len() + value.len() + 4)
        .sum();
    let mut output = Vec::with_capacity(body.len() + budget);
    output.extend_from_slice(&body[..close]);
    for (key, value) in fields {
        if wrote_any {
            output.push(b',');
        }
        output.extend_from_slice(format!("\"{key}\":{value}").as_bytes());
        wrote_any = true;
    }
    output.extend_from_slice(&body[close..]);
    Some(Bytes::from(output))
}

/// The PD prefill copy of an outgoing body. Prefill only fills KV for decode, so
/// it never streams: its own error status then reaches the client unwrapped.
/// `stream_options` goes with it, which the engine rejects without `stream`.
///
/// Prefill samples the first output token, and its selected logprob reaches
/// decode only when prefill computed one. Decode returns logprobs for
/// `stream_options.include_internal_content` even when the client did not ask
/// for them, so prefill is asked too -- for the selected logprob only, as decode.
pub(super) fn pd_prefill_body(path: &str, body: &Bytes) -> Result<Bytes, ApiError> {
    let mut value: Value = serde_json::from_slice(body).map_err(|_| invalid_request())?;
    let Some(fields) = value.as_object_mut() else {
        return Ok(body.clone());
    };
    let stream = fields.insert("stream".into(), Value::Bool(false));
    let stream_options = fields.remove("stream_options");
    // Completions uses an integer logprobs count. Only streaming Chat has
    // selected-only internal logprobs, and only a missing flag defaults to false.
    if path == CHAT_PATH
        && stream == Some(Value::Bool(true))
        && stream_options
            .as_ref()
            .and_then(|o| o.get("include_internal_content"))
            .and_then(worker_bool)
            == Some(true)
        && fields.get("logprobs").map_or(Some(false), worker_bool) == Some(false)
    {
        fields.insert("logprobs".into(), Value::Bool(true));
        fields.remove("top_logprobs");
    }
    serde_json::to_vec(&value).map(Bytes::from).map_err(|e| {
        ApiError::Internal(anyhow::Error::new(e).context("serialize PD prefill request"))
    })
}

/// Preserve original bytes where possible; reuse parsed JSON for token or bootstrap injection.
fn build_outgoing_body(
    body: &Bytes,
    parsed_body: Option<Value>,
    input_ids: Option<&[u32]>,
    bootstrap: Option<&BootstrapFields>,
    sampling_defaults: &[(SamplingField, Number)],
    // Request-ID key (`rid`, or `request_id` for Responses) and value.
    rid: Option<(&str, &str)>,
) -> Result<Bytes, ApiError> {
    let needs_parse = input_ids.is_some() || bootstrap.is_some();
    if !needs_parse && sampling_defaults.is_empty() && rid.is_none() {
        // Cloning Bytes shares the original allocation when no injection is needed.
        return Ok(body.clone());
    }
    if !needs_parse {
        let defaults = sampling_defaults
            .iter()
            .map(|(field, value)| (field.wire_name(), value.to_string()));
        let rid = rid.map(|(key, rid)| (key, Value::from(rid).to_string()));
        let fields: Vec<_> = defaults.chain(rid).collect();
        if let Some(spliced) = append_fields(body, &fields) {
            return Ok(spliced);
        }
    }
    let parsed = match parsed_body {
        Some(cached_body) => cached_body,
        None => serde_json::from_slice(body).map_err(|_| invalid_request())?,
    };
    let mut body_fields = match parsed {
        Value::Object(map) => map,
        _ => {
            return Err(invalid_request());
        }
    };
    if let Some((key, rid)) = rid {
        body_fields.insert(key.into(), Value::String(rid.to_owned()));
    }
    for (field, default) in sampling_defaults {
        body_fields.insert(field.wire_name().into(), default.clone().into());
    }
    if let Some(token_ids) = input_ids {
        body_fields.insert("input_ids".into(), json!(token_ids));
    }
    if let Some(bootstrap) = bootstrap {
        body_fields.insert("bootstrap_host".into(), json!(bootstrap.host));
        // A missing port must be JSON null, not omitted; the engine's validator distinguishes them.
        body_fields.insert("bootstrap_port".into(), json!(bootstrap.port));
        body_fields.insert("bootstrap_room".into(), json!(bootstrap.room));
    }
    let bytes = serde_json::to_vec(&body_fields).map_err(|e| {
        ApiError::Internal(anyhow::Error::new(e).context("re-serialize injected request body"))
    })?;
    Ok(Bytes::from(bytes))
}

/// Forward generated IDs only for request shapes verified against the engine.
/// The engine uses `input_ids` verbatim, bypassing its chat-template processing.
///
/// Preserve caller-provided IDs. Exclude requests that may render differently
/// with dynamo-render:
/// - Non-leading system turns or consecutive users, which strict templates rewrite.
/// - Historical `reasoning_content` or its `reasoning` alias, which may be
///   injected into message content.
/// - Tools and tool-call history, which the engine merges and normalizes
///   before rendering.
/// - Non-string or missing content, which the engine flattens or blanks.
/// - Template overrides, kwargs, reasoning controls, or task selection.
/// - Assistant continuations, whose final turn the engine handles separately.
///
/// Matching model files and engine defaults are still required. Worker template
/// overrides and default kwargs cannot be inferred from the request.
/// `--disable-input-ids-forwarding` gates forwarding separately for such fleets.
fn can_forward_chat_tokens(value: &Value) -> bool {
    if has_caller_input_ids(value)
        || request_has_tools(value)
        || request_has_non_text_content(value)
        || request_has_reasoning_content(value)
        || request_has_role_rewrites(value)
    {
        return false;
    }
    // Request controls whose rendering has not been verified against the engine.
    for key in [
        "chat_template",
        "chat_template_kwargs",
        "reasoning",
        "reasoning_effort",
        "task",
    ] {
        if value.get(key).is_some_and(|v| !v.is_null()) {
            return false;
        }
    }
    if value
        .get("continue_final_message")
        .and_then(|v| v.as_bool())
        == Some(true)
    {
        return false;
    }
    !last_message_is_assistant(value)
}

/// Whether router-rendered `input_ids` replace engine tokenization.
///
/// Only chats with forwarding enabled that pass the forwarding guard are
/// eligible; an eligible chat without chat-rendered tokens is a failed offload.
/// Multimodal chats are reported apart from other guard exclusions;
/// `AllText` models skip the guard except for reasoning the engine folds
/// into `reasoning_content`.
fn input_ids_forwarding(
    scope: ForwardingScope,
    request_value: Option<&Value>,
    request_tokens: Option<&RequestTokens>,
) -> InputIdsForwarding {
    if scope == ForwardingScope::Never {
        return InputIdsForwarding::Disabled;
    }
    if request_value.is_some_and(request_has_multimodal_content) {
        return InputIdsForwarding::IneligibleMultimodal;
    }
    let eligible = request_value.is_some_and(|v| {
        v.get("messages").is_some_and(|m| m.is_array())
            && match scope {
                ForwardingScope::AllText => {
                    !has_caller_input_ids(v) && !request_has_reasoning_alias_or_thinking_parts(v)
                }
                _ => can_forward_chat_tokens(v),
            }
    });
    if !eligible {
        InputIdsForwarding::Ineligible
    } else if request_tokens.is_some_and(|t| t.rendered_from_chat) {
        InputIdsForwarding::Forwarded
    } else {
        InputIdsForwarding::TokenizeFailed
    }
}

/// Whether the final chat message has `role: "assistant"` (a prefix /
/// continuation turn the engine's template path special-cases).
fn last_message_is_assistant(value: &Value) -> bool {
    value
        .get("messages")
        .and_then(|m| m.as_array())
        .and_then(|msgs| msgs.last())
        .and_then(|m| m.get("role"))
        .and_then(|r| r.as_str())
        == Some("assistant")
}

/// Tool schemas and tool-call history require engine normalization before
/// rendering: the engine merges message-level `tools` into the template's tools
/// and parses `tool_calls` arguments; dynamo-render does neither the same way.
fn request_has_tools(value: &Value) -> bool {
    let nonempty = |v: &Value| match v {
        Value::Array(a) => !a.is_empty(),
        Value::Null => false,
        _ => true,
    };
    if ["tools", "functions"]
        .iter()
        .any(|key| value.get(key).is_some_and(nonempty))
    {
        return true;
    }
    value
        .get("messages")
        .and_then(|m| m.as_array())
        .is_some_and(|messages| {
            messages.iter().any(|message| {
                message["role"] == "tool"
                    || ["tools", "tool_calls", "function_call"]
                        .iter()
                        .any(|key| message.get(key).is_some_and(nonempty))
            })
        })
}

/// dynamo-render may inject historical reasoning into content the engine leaves unchanged.
fn request_has_reasoning_content(value: &Value) -> bool {
    value
        .get("messages")
        .and_then(|messages| messages.as_array())
        .is_some_and(|messages| {
            messages.iter().any(|message| {
                ["reasoning_content", "reasoning"]
                    .iter()
                    .any(|key| message.get(key).is_some_and(|v| !v.is_null()))
            })
        })
}

/// Prior-turn reasoning the engine folds into `reasoning_content` and no
/// renderer does: the assistant `reasoning` alias and thinking content parts.
fn request_has_reasoning_alias_or_thinking_parts(value: &Value) -> bool {
    let thinking_part =
        |part: &Value| matches!(part["type"].as_str(), Some("thinking" | "reasoning"));
    value
        .get("messages")
        .and_then(|messages| messages.as_array())
        .is_some_and(|messages| {
            messages.iter().any(|message| {
                has_reasoning_alias(message)
                    || message["content"]
                        .as_array()
                        .is_some_and(|parts| parts.iter().any(thinking_part))
            })
        })
}

/// Message orders dynamo-render may rewrite for strict templates.
fn request_has_role_rewrites(value: &Value) -> bool {
    let Some(messages) = value.get("messages").and_then(|v| v.as_array()) else {
        return false;
    };
    messages.iter().skip(1).any(|m| m["role"] == "system")
        || messages
            .windows(2)
            .any(|pair| pair[0]["role"] == "user" && pair[1]["role"] == "user")
}

/// Detect non-string or missing content, which requires engine tokenization:
/// the engine normalizes arrays and nulls differently from dynamo-render.
fn request_has_non_text_content(value: &Value) -> bool {
    value
        .get("messages")
        .and_then(|m| m.as_array())
        .is_some_and(|msgs| {
            msgs.iter()
                .any(|m| !matches!(m.get("content"), Some(Value::String(_))))
        })
}

/// Image, video, and audio content parts need the engine's multimodal
/// processor, so such chats can never carry `input_ids`. Other non-string
/// parts (`refusal`, `thinking`, untyped) are ordinary guard exclusions.
fn request_has_multimodal_content(value: &Value) -> bool {
    value
        .get("messages")
        .and_then(|m| m.as_array())
        .is_some_and(|msgs| {
            msgs.iter().any(|m| {
                m.get("content")
                    .and_then(|c| c.as_array())
                    .is_some_and(|parts| parts.iter().any(is_media_part))
            })
        })
}

/// Media items of `/generate`'s `image_data`, `video_data` and `audio_data`:
/// one item, a list of items, or a batch's list of per-request lists.
fn generate_media(value: &Value) -> MediaCounts {
    fn items(field: &Value) -> u32 {
        let count = match field {
            Value::Null => 0,
            Value::Array(items) => items
                .iter()
                .map(|item| match item {
                    Value::Null => 0,
                    Value::Array(nested) => nested.iter().filter(|i| !i.is_null()).count(),
                    _ => 1,
                })
                .sum(),
            _ => 1,
        };
        u32::try_from(count).unwrap_or(u32::MAX)
    }
    MediaCounts {
        images: items(&value["image_data"]),
        videos: items(&value["video_data"]),
        audios: items(&value["audio_data"]),
    }
}

/// `MultimodalEmbeddingInput` items' `image` and `video`; text inputs have none.
fn embedding_media(input: &Value) -> MediaCounts {
    let mut counts = MediaCounts::default();
    for item in input.as_array().into_iter().flatten() {
        if !item["image"].is_null() {
            counts.images = counts.images.saturating_add(1);
        }
        if !item["video"].is_null() {
            counts.videos = counts.videos.saturating_add(1);
        }
    }
    counts
}

/// Media content parts of a rerank `query` and its `documents`, counted once
/// each as the client sent them; string contents have none.
fn rerank_media(value: &Value) -> MediaCounts {
    let documents = value["documents"].as_array().into_iter().flatten();
    let mut counts = MediaCounts::default();
    for content in std::iter::once(&value["query"]).chain(documents) {
        for part in content.as_array().into_iter().flatten() {
            if let Some(part_type) = part["type"].as_str() {
                counts.add_part(part_type);
            }
        }
    }
    counts
}

/// Media content parts of chat `messages`, counted as they deserialize so the
/// router never holds them. Shapes the engine rejects count nothing rather than
/// failing the parse, so the engine's own error still reaches the client.
#[derive(Default)]
struct MessagesMedia(MediaCounts);

/// A chat message's media parts.
#[derive(Default)]
struct MessageMedia(MediaCounts);

/// A message `content` value's media parts; string content has none.
#[derive(Default)]
struct ContentMedia(MediaCounts);

/// One content part, counted by its `type`.
#[derive(Default)]
struct PartMedia(MediaCounts);

/// JSON of another type than the visitor expects counts nothing.
macro_rules! lenient_json_scalars {
    () => {
        fn visit_bool<E: serde::de::Error>(self, _: bool) -> Result<Self::Value, E> {
            Ok(Self::Value::default())
        }
        fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<Self::Value, E> {
            Ok(Self::Value::default())
        }
        fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<Self::Value, E> {
            Ok(Self::Value::default())
        }
        fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<Self::Value, E> {
            Ok(Self::Value::default())
        }
        fn visit_str<E: serde::de::Error>(self, _: &str) -> Result<Self::Value, E> {
            Ok(Self::Value::default())
        }
        fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
            Ok(Self::Value::default())
        }
    };
}

impl<'de> Deserialize<'de> for MessagesMedia {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = MessagesMedia;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("chat messages")
            }

            lenient_json_scalars!();

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut counts = MediaCounts::default();
                while let Some(MessageMedia(message)) = seq.next_element()? {
                    counts.add(message);
                }
                Ok(MessagesMedia(counts))
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                map: A,
            ) -> Result<Self::Value, A::Error> {
                serde::de::Visitor::visit_map(IgnoredAny, map).map(|_| Self::Value::default())
            }
        }
        d.deserialize_any(V)
    }
}

impl<'de> Deserialize<'de> for MessageMedia {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = MessageMedia;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a chat message")
            }

            lenient_json_scalars!();

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                seq: A,
            ) -> Result<Self::Value, A::Error> {
                serde::de::Visitor::visit_seq(IgnoredAny, seq).map(|_| Self::Value::default())
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut counts = MediaCounts::default();
                while let Some(key) = map.next_key::<String>()? {
                    if key == "content" {
                        counts = map.next_value::<ContentMedia>()?.0;
                    } else {
                        map.next_value::<IgnoredAny>()?;
                    }
                }
                Ok(MessageMedia(counts))
            }
        }
        d.deserialize_any(V)
    }
}

impl<'de> Deserialize<'de> for ContentMedia {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = ContentMedia;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("message content")
            }

            lenient_json_scalars!();

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut counts = MediaCounts::default();
                while let Some(PartMedia(part)) = seq.next_element()? {
                    counts.add(part);
                }
                Ok(ContentMedia(counts))
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                map: A,
            ) -> Result<Self::Value, A::Error> {
                serde::de::Visitor::visit_map(IgnoredAny, map).map(|_| Self::Value::default())
            }
        }
        d.deserialize_any(V)
    }
}

impl<'de> Deserialize<'de> for PartMedia {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = PartMedia;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a content part")
            }

            lenient_json_scalars!();

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                seq: A,
            ) -> Result<Self::Value, A::Error> {
                serde::de::Visitor::visit_seq(IgnoredAny, seq).map(|_| Self::Value::default())
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut counts = MediaCounts::default();
                while let Some(key) = map.next_key::<String>()? {
                    if key == "type" {
                        // Last `type` wins, as it does for the engine's parser.
                        counts = MediaCounts::default();
                        if let Some(part_type) = map.next_value::<Value>()?.as_str() {
                            counts.add_part(part_type);
                        }
                    } else {
                        map.next_value::<IgnoredAny>()?;
                    }
                }
                Ok(PartMedia(counts))
            }
        }
        d.deserialize_any(V)
    }
}

/// Validate supplied values and return exact defaults for missing or null parameters.
fn resolve_sampling_defaults(
    overrides: &SamplingOverrides,
    fields: &RoutingFields,
    metrics: &MetricsRegistry,
) -> Result<Vec<(SamplingField, Number)>, ApiError> {
    let mut defaults = Vec::with_capacity(overrides.params.len());
    // Count every violated parameter, but report only the first to the client.
    let mut first_violation: Option<ApiError> = None;
    for (&field, spec) in &overrides.params {
        let provided = fields.sampling_field(field);
        if provided == SamplingValue::Absent {
            if let ParamSpec::Exact(value) = spec {
                defaults.push((field, value.clone()));
            }
            continue;
        }
        if overrides.conflict == ConflictPolicy::Allow {
            continue;
        }
        if let Some(detail) = sampling_violation(spec, provided) {
            let param = field.wire_name();
            metrics.record_sampling_contract_rejection(param);
            first_violation.get_or_insert(ApiError::SamplingContract { param, detail });
        }
    }
    match first_violation {
        Some(err) => Err(err),
        None => Ok(defaults),
    }
}

fn sampling_violation(spec: &ParamSpec, provided: SamplingValue) -> Option<String> {
    match (spec, provided) {
        (ParamSpec::Exact(expected), SamplingValue::Unusable) => Some(format!(
            "expected {expected} (or omit the field), got a non-numeric value"
        )),
        (ParamSpec::Range { lo, hi }, SamplingValue::Unusable) => Some(format!(
            "must be a number between {lo} and {hi}, got a non-numeric value"
        )),
        (ParamSpec::Exact(expected), SamplingValue::Number(provided))
            if Some(provided) != expected.as_f64() =>
        {
            Some(format!(
                "got {provided}, expected {expected} (or omit the field)"
            ))
        }
        (&ParamSpec::Range { lo, hi }, SamplingValue::Number(provided))
            if !(lo..=hi).contains(&provided) =>
        {
            Some(format!("must be between {lo} and {hi}, got {provided}"))
        }
        _ => None,
    }
}

#[cfg(test)]
pub(super) fn parse_routing_fields(body: &Bytes) -> Result<RoutingFields, ApiError> {
    parse_request_fields(body, CHAT_PATH)
}

/// Routing fields of an OpenAI chat, completions or Responses body.
pub(super) fn parse_request_fields(
    body: &Bytes,
    path: &'static str,
) -> Result<RoutingFields, ApiError> {
    let err = match parse_fields(body, true, path) {
        Ok(fields) => return Ok(fields),
        Err(e) => e,
    };
    // Retry without numeric conversion so sampling rules can handle values such as 1e400.
    if let Ok(fields) = parse_fields(body, false, path) {
        return Ok(fields);
    }
    // Keep deserialization details out of the client-visible error.
    tracing::debug!(error = %err, path, "routing-fields deserialize failed");
    Err(invalid_request())
}

fn invalid_request() -> ApiError {
    ApiError::BadRequest("invalid request: body must be a JSON object".into())
}

/// MiniMax-M3.1's thinking contract (its inspection manual and MiniMax's Provider
/// Verifier, `m3_a_reasoning_effort`), which the engine does not enforce:
///
/// - thinking is always adaptive, so `thinking: {"type": "disabled"}` and
///   `chat_template_kwargs.thinking_mode: "disabled"` are a 400;
/// - `reasoning_effort: "none"` is not accepted — a 400;
/// - `reasoning_effort: "minimal"` is accepted and mapped to `low`.
///
/// The effort is read wherever the engine reads it: `reasoning_effort`,
/// `reasoning.effort` / `reasoning.reasoning_effort` and
/// `chat_template_kwargs.reasoning_effort`. Returns whether the request was
/// rewritten, so the caller re-serializes the forwarded body.
pub(crate) fn enforce_minimax_m31_thinking(value: &mut Value) -> Result<bool, ApiError> {
    let Some(obj) = value.as_object_mut() else {
        return Ok(false);
    };
    let is = |v: Option<&Value>, want: &str| {
        v.and_then(Value::as_str)
            .is_some_and(|s| s.eq_ignore_ascii_case(want))
    };
    if is(obj.get("thinking").and_then(|t| t.get("type")), "disabled")
        || is(
            obj.get("chat_template_kwargs")
                .and_then(|c| c.get("thinking_mode")),
            "disabled",
        )
    {
        return Err(ApiError::BadRequest(
            "thinking cannot be disabled for MiniMax-M3.1: thinking is always adaptive \
             (set its depth with reasoning_effort: low, medium, high, xhigh or max)"
                .into(),
        ));
    }
    fn effort(slot: Option<&mut Value>) -> Result<bool, ApiError> {
        let Some(effort) = slot else {
            return Ok(false);
        };
        match effort.as_str() {
            Some(s) if s.eq_ignore_ascii_case("none") => Err(ApiError::BadRequest(
                "reasoning_effort \"none\" is not supported for MiniMax-M3.1: thinking is always \
                 adaptive; use one of low, medium, high, xhigh, max"
                    .into(),
            )),
            Some(s) if s.eq_ignore_ascii_case("minimal") => {
                *effort = Value::from("low");
                Ok(true)
            }
            _ => Ok(false),
        }
    }
    let mut changed = effort(obj.get_mut("reasoning_effort"))?;
    if let Some(reasoning) = obj.get_mut("reasoning").and_then(Value::as_object_mut) {
        changed |= effort(reasoning.get_mut("effort"))?;
        changed |= effort(reasoning.get_mut("reasoning_effort"))?;
    }
    if let Some(kwargs) = obj
        .get_mut("chat_template_kwargs")
        .and_then(Value::as_object_mut)
    {
        changed |= effort(kwargs.get_mut("reasoning_effort"))?;
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pd_prefill_body_asks_for_the_first_token_logprob_behind_internal_content() {
        let prefill = |body: Value| -> Value {
            let bytes = Bytes::from(serde_json::to_vec(&body).unwrap());
            serde_json::from_slice(&pd_prefill_body(CHAT_PATH, &bytes).unwrap()).unwrap()
        };
        // Internal content without client logprobs: selected logprob only.
        let v = prefill(json!({
            "stream": true,
            "top_logprobs": 5,
            "stream_options": {"include_internal_content": true, "include_usage": true},
        }));
        assert_eq!(v["stream"], false);
        assert!(v.get("stream_options").is_none());
        assert_eq!(v["logprobs"], true);
        assert!(v.get("top_logprobs").is_none());
        // The client's own logprobs request passes through untouched.
        let v = prefill(json!({
            "stream": true,
            "logprobs": true,
            "top_logprobs": 20,
            "stream_options": {"include_internal_content": true},
        }));
        assert_eq!(v["logprobs"], true);
        assert_eq!(v["top_logprobs"], 20);
        // Without internal content nothing is added.
        for body in [
            json!({"stream": true, "stream_options": {"include_usage": true}}),
            json!({"stream": true, "stream_options": {"include_internal_content": false}}),
            json!({"stream": true, "logprobs": false, "top_logprobs": 3}),
        ] {
            let v = prefill(body.clone());
            assert_eq!(v.get("logprobs"), body.get("logprobs"), "{body}");
            assert_eq!(v.get("top_logprobs"), body.get("top_logprobs"), "{body}");
        }
    }

    #[test]
    fn internal_logprobs_are_specific_to_streaming_chat() {
        for (path, stream) in [(CHAT_PATH, false), (COMPLETIONS_PATH, true)] {
            let body = json!({
                "stream": stream, "stream_options": {"include_internal_content": 1},
                "logprobs": 0, "top_logprobs": 5,
            });
            let p = pd_prefill_body(path, &Bytes::from(body.to_string())).unwrap();
            let p: Value = serde_json::from_slice(&p).unwrap();
            assert_eq!(p["logprobs"], 0);
            assert_eq!(p["top_logprobs"], 5);
            assert_eq!(p["stream"], false);
            assert!(p.get("stream_options").is_none());
        }
    }

    #[test]
    fn minimax_m31_thinking_contract() {
        let run = |mut v: Value| enforce_minimax_m31_thinking(&mut v).map(|changed| (changed, v));
        for bad in [
            json!({"thinking": {"type": "disabled"}}),
            json!({"thinking": {"type": "Disabled"}, "reasoning_effort": "high"}),
            json!({"chat_template_kwargs": {"thinking_mode": "disabled"}}),
            json!({"reasoning_effort": "none"}),
            json!({"reasoning": {"effort": "none"}}),
            json!({"chat_template_kwargs": {"reasoning_effort": "NONE"}}),
        ] {
            assert!(
                matches!(run(bad.clone()), Err(ApiError::BadRequest(_))),
                "{bad} must be a 400"
            );
        }
        // minimal -> low, wherever the effort is given.
        let (changed, v) = run(json!({"reasoning_effort": "minimal", "messages": []})).unwrap();
        assert!(changed);
        assert_eq!(v["reasoning_effort"], "low");
        let (changed, v) = run(json!({
            "reasoning": {"effort": "minimal"},
            "chat_template_kwargs": {"reasoning_effort": "minimal"},
        }))
        .unwrap();
        assert!(changed);
        assert_eq!(v["reasoning"]["effort"], "low");
        assert_eq!(v["chat_template_kwargs"]["reasoning_effort"], "low");
        // Accepted as-is.
        for ok in [
            json!({}),
            json!({"reasoning_effort": "high", "thinking": {"type": "adaptive"}}),
            json!({"chat_template_kwargs": {"thinking_mode": "adaptive"}}),
            json!({"reasoning_effort": "max"}),
        ] {
            assert_eq!(run(ok.clone()).unwrap(), (false, ok));
        }
    }
    use crate::tokenizer::TokenizerRegistry;
    use std::sync::Arc;

    #[test]
    fn requested_token_metadata_requires_tokenization() {
        assert!(should_tokenize_request(false, true));
        assert!(!should_tokenize_request(false, false));
    }

    #[test]
    fn rank_aligned_room_ids_map_back_to_their_rank() {
        for _ in 0..1_000 {
            let room = generate_room_id_for_rank(6, 7);
            assert!(room <= i64::MAX as u64 && room % 7 == 6);
        }
    }

    /// The stub context with the tiny tokenizer, whose post-processor prepends BOS (id 256).
    fn tokenizer_ctx() -> Preprocessor {
        let tokenizer = std::fs::read_to_string("tests/fixtures/tiny_tokenizer.json").unwrap();
        let mut tokenizer: Value = serde_json::from_str(&tokenizer).unwrap();
        tokenizer["post_processor"] = json!({"type": "TemplateProcessing", "pair": [], "single": [
            {"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}},
            {"Sequence": {"id": "A", "type_id": 0}}],
            "special_tokens": {"<|endoftext|>": {"id": "<|endoftext|>", "ids": [256], "tokens": ["<|endoftext|>"]}}});
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokenizer.json");
        std::fs::write(&path, tokenizer.to_string()).unwrap();
        std::fs::write(dir.path().join("tokenizer_config.json"), "{}").unwrap();
        let mut ctx = crate::server::app_context::AppContext::stub();
        ctx.config.model.tokenizer_path = Some(path.to_str().unwrap().into());
        Preprocessor::new(
            &ctx.config.model,
            Arc::new(TokenizerRegistry::load_from_config(&ctx.config).unwrap()),
            ctx.metrics,
        )
    }

    /// A `/generate` request prepared with the tiny test tokenizer loaded.
    fn prepare_generate(body: Value) -> PreparedRequest {
        let body = Bytes::from(body.to_string());
        tokenizer_ctx()
            .generate(ModelId("stub-model".into()), body)
            .unwrap()
    }

    fn prepare_embeddings(preprocessor: &Preprocessor, input: Value) -> (PreparedRequest, Value) {
        let body = Bytes::from(json!({"model": "stub-model", "input": input}).to_string());
        let (model, value) = parse_embedding_request(&body).unwrap();
        let r = preprocessor
            .embeddings(EMBEDDINGS_PATH, model, body, value)
            .unwrap();
        let input = serde_json::from_slice::<Value>(&r.body).unwrap()["input"].take();
        (r, input)
    }

    /// Only a whole output of at most one token may skip decode: a second
    /// token, a second sample or prompt, an unknown budget, or a route that
    /// generates nothing must keep the PD path.
    #[test]
    fn at_most_one_token_needs_one_prompt_one_sample_and_a_known_budget() {
        let generate = |params: Value, text: Value| {
            prepare_generate(json!({"text": text, "sampling_params": params}))
                .wants_at_most_one_token()
        };
        assert!(generate(json!({"max_new_tokens": 1}), json!("hi")));
        assert!(generate(json!({"max_new_tokens": 0}), json!("hi")));
        assert!(!generate(json!({"max_new_tokens": 2}), json!("hi")));
        assert!(!generate(json!({}), json!("hi")));
        assert!(!generate(json!({"max_new_tokens": 1, "n": 2}), json!("hi")));
        assert!(!generate(json!({"max_new_tokens": 1}), json!(["a", "b"])));

        let (embeddings, _) = prepare_embeddings(&tokenizer_ctx(), json!("hi"));
        assert_eq!(embeddings.output_tokens, Some(0));
        assert!(!embeddings.wants_at_most_one_token());
    }

    #[test]
    fn typed_generate_counts_the_contract_default_n() {
        let mut ctx = crate::server::app_context::AppContext::stub().preprocessor;
        ctx.sampling_overrides = overrides_of(ConflictPolicy::Allow, r#"{"n": 4}"#);
        let view = RoutingView {
            input_ids: Some(&[1, 2, 3]),
            text: None,
            sampling_params: Some(&sglang_api_types::api::v1::SamplingParams {
                max_new_tokens: Some(10),
                ..Default::default()
            }),
            stream: false,
            rid: None,
            media: MediaCounts::default(),
        };
        let model = ModelId("stub-model".into());
        let r = ctx.typed(model, &view).unwrap();
        assert_eq!((r.input_token_count, r.output_tokens), (12, Some(40)));
        assert!(r.fans_out);
    }

    #[test]
    fn embeddings_and_rerank_count_media_inputs() {
        let ctx = crate::server::app_context::AppContext::stub().preprocessor;
        let input = json!([{"text":"a","image":"x"},{"image":"y","video":"v"},{"text":"b"}]);
        let (r, _) = prepare_embeddings(&ctx, input);
        let want = MediaCounts {
            images: 2,
            videos: 1,
            audios: 0,
        };
        assert_eq!(r.media, want);
        assert_eq!(
            prepare_embeddings(&ctx, json!("hi")).0.media,
            MediaCounts::default()
        );

        let image = json!({"type":"image_url","image_url":{"url":"x"}});
        let video = json!({"type":"video_url","video_url":{"url":"v"}});
        let body = json!({
            "query":[{"type":"text","text":"q"},image],
            "documents":["text only",[image, video]]
        });
        let r = PreparedRequest::rerank(ModelId("stub-model".into()), body.to_string().into());
        assert_eq!(r.unwrap().media, want);
    }

    #[test]
    fn embeddings_forward_text_input_as_token_ids() {
        let ctx = tokenizer_ctx();
        let hi = ctx.tokenizers.encode_prompt("stub-model", "hi").unwrap();
        let n = hi.len();
        // (input, forwarded input, fans out, (input total, longest prompt))
        for (sent, forwarded, fans_out, counts) in [
            (json!("hi"), json!(hi), false, (n, n)),
            // The engine runs any text list as a batch, even of one.
            (json!(["hi"]), json!([hi]), true, (n, n)),
            (json!([[5, 6], [7]]), json!([[5, 6], [7]]), true, (3, 2)),
        ] {
            let (r, input) = prepare_embeddings(&ctx, sent);
            let got = (r.input_token_count, r.sequence_token_count);
            assert_eq!((input, r.fans_out, got), (forwarded, fans_out, counts));
            assert_eq!(r.tokens.is_some(), !fans_out);
        }
    }

    #[test]
    fn embeddings_estimate_fallback_text_per_prompt() {
        let ctx = crate::server::app_context::AppContext::stub().preprocessor;
        for (input, total, longest) in [
            (json!("abcdefgh"), 2, 2),
            (json!(["abcd", "abcdefgh"]), 3, 2),
            // An image's bytes are not prompt text.
            (json!([{"text": "abcd", "image": "x".repeat(4096)}]), 1, 1),
        ] {
            let (r, forwarded) = prepare_embeddings(&ctx, input.clone());
            assert_eq!(forwarded, input);
            assert!(r.tokens.is_none());
            assert_eq!(r.input_token_count, total);
            assert_eq!(r.sequence_token_count, longest);
            assert_eq!(r.expected_peak_sequence_tokens, Some(longest as u64));
        }
    }

    #[test]
    fn embeddings_leave_other_input_to_the_engine() {
        let mut ctx = tokenizer_ctx();
        // The engine rejects blank and mixed lists, and renders multimodal items.
        for sent in [
            json!(["hi", " \u{1c}"]),
            json!(["hi", 5]),
            json!([{"text": "hi"}]),
        ] {
            let (r, input) = prepare_embeddings(&ctx, sent.clone());
            assert!(input == sent && r.tokens.is_none());
        }
        // Without forwarding, routing still sees the engine's tokens.
        ctx.disable_input_ids_forwarding = true;
        let (r, input) = prepare_embeddings(&ctx, json!("hi"));
        let ids = ctx.tokenizers.encode_prompt("stub-model", "hi");
        assert_eq!((input, r.tokens.map(|t| t.ids)), (json!("hi"), ids));
    }

    #[test]
    fn rerank_estimates_each_query_document_pair() {
        let image = json!({"type": "image_url", "image_url": {"url": "x".repeat(4096)}});
        let documents = json!(["abcd", [{"type": "text", "text": "abcdefgh"}, image]]);
        for (instruct, total, longest) in [(json!(null), 5, 3), (json!("abcdefgh"), 9, 5)] {
            let body = json!({"query": "abcd", "documents": documents, "instruct": instruct});
            let r = PreparedRequest::rerank(ModelId("stub-model".into()), body.to_string().into());
            let r = r.unwrap();
            assert_eq!(
                (r.input_token_count, r.sequence_token_count),
                (total, longest)
            );
        }
    }

    #[test]
    fn generate_counts_batches_per_prompt() {
        // (fans out, (input total, longest prompt, output total, longest peak))
        for (body, fans_out, counts) in [
            (
                json!({"input_ids": [1, 2], "sampling_params": {"max_new_tokens": 8}}),
                false,
                (2, 2, Some(8), Some(10)),
            ),
            (
                json!({"input_ids": [[1], [2, 3, 4]], "sampling_params": [{"max_new_tokens": 9}, {"max_new_tokens": 1}]}),
                true,
                (4, 3, Some(10), Some(10)),
            ),
            (
                json!({"input_embeds": [[[0.5]], [[0.5], [0.5], [0.5]]], "sampling_params": {"max_new_tokens": 2}}),
                true,
                (4, 3, Some(4), Some(5)),
            ),
            // The engine default bounds the second prompt, unseen by the router.
            (
                json!({"input_ids": [[1], [2]], "sampling_params": [{"max_new_tokens": 8}, {}]}),
                true,
                (2, 1, None, None),
            ),
            // Each sample is its own engine request, with its own KV.
            (
                json!({"input_ids": [1], "sampling_params": {"n": 2, "max_new_tokens": 8}}),
                true,
                (2, 1, Some(16), Some(9)),
            ),
            (
                json!({"input_ids": [1], "sampling_params": {"n": 2, "beam_width": 2}}),
                false,
                (1, 1, None, None),
            ),
            // The engine ignores embeddings next to token IDs.
            (
                json!({"input_ids": [1], "input_embeds": [[[0.5]], [[0.5]]]}),
                false,
                (1, 1, None, None),
            ),
        ] {
            let r = prepare_generate(body);
            let actual = (
                r.input_token_count,
                r.sequence_token_count,
                r.output_tokens,
                r.expected_peak_sequence_tokens,
            );
            assert_eq!((r.fans_out, actual), (fans_out, counts));
        }
    }

    #[test]
    fn generate_forwards_text_as_input_ids() {
        let body =
            |request: &PreparedRequest| serde_json::from_slice::<Value>(&request.body).unwrap();
        let single = prepare_generate(json!({"text": "hi", "stream": true}));
        let ids = single.tokens.as_ref().unwrap().ids.clone();
        assert_eq!(ids[0], 256);
        assert_eq!(body(&single), json!({"stream": true, "input_ids": ids}));
        let batch = prepare_generate(json!({"text": ["hi", "hi"]}));
        assert_eq!(body(&batch)["input_ids"], json!([ids, ids]));
        assert_eq!(batch.input_token_count, 2 * ids.len());
        let empty = prepare_generate(json!({"text": []}));
        assert_eq!(body(&empty), json!({"text": []}));
        // The processor expands multimodal placeholders from the text itself.
        let image = prepare_generate(json!({"text": "hi", "image_data": "a.png"}));
        assert_eq!(body(&image)["text"], "hi");
        // Text left to the engine still routes on its tokens, in a batch as for one prompt.
        assert_eq!(image.tokens.unwrap().ids, ids);
        let images = prepare_generate(json!({"text": ["hi", "hi"], "image_data": ["a", "b"]}));
        assert_eq!(images.input_token_count, 2 * ids.len());
    }

    #[test]
    fn generate_room_id_stays_in_63_bit_range() {
        for _ in 0..10_000 {
            let r = generate_room_id();
            assert!(
                r <= i64::MAX as u64,
                "generate_room_id() returned {r} > i64::MAX; would wrap negative as torch.int64",
            );
        }
    }

    #[test]
    fn outgoing_body_injects_tokens_and_bootstrap_without_losing_messages() {
        let body =
            Bytes::from_static(br#"{"model":"x","messages":[{"role":"user","content":"hi"}]}"#);
        let original: Value = serde_json::from_slice(&body).unwrap();
        let bootstrap = |port| BootstrapFields {
            host: "h".into(),
            port,
            room: 42,
        };
        for (ids, bootstrap, fields) in [
            (Some(&[1, 2, 3][..]), None, json!({"input_ids": [1, 2, 3]})),
            (
                None,
                Some(bootstrap(None)),
                json!({"bootstrap_host": "h", "bootstrap_port": null, "bootstrap_room": 42}),
            ),
            (
                None,
                Some(bootstrap(Some(9))),
                json!({"bootstrap_host": "h", "bootstrap_port": 9, "bootstrap_room": 42}),
            ),
            (
                Some(&[7, 8][..]),
                Some(bootstrap(Some(9))),
                json!({"input_ids": [7, 8], "bootstrap_host": "h", "bootstrap_port": 9, "bootstrap_room": 42}),
            ),
        ] {
            let mut expected = original.clone();
            expected
                .as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            for value in [None, Some(original.clone())] {
                let out =
                    build_outgoing_body(&body, value, ids, bootstrap.as_ref(), &[], None).unwrap();
                assert_eq!(serde_json::from_slice::<Value>(&out).unwrap(), expected);
            }
        }
    }

    #[test]
    fn outgoing_body_without_injection_reuses_original_bytes() {
        for raw in [r#"{"model":"x"}"#, r#"{"model":"x","messages":[]}"#] {
            let body = Bytes::copy_from_slice(raw.as_bytes());
            for value in [None, Some(serde_json::from_slice(&body).unwrap())] {
                let out = build_outgoing_body(&body, value, None, None, &[], None).unwrap();
                assert_eq!(out, body);
                assert_eq!(out.as_ptr(), body.as_ptr());
            }
        }
    }

    #[test]
    fn request_has_tools_detects_tools_and_functions() {
        assert!(request_has_tools(&json!({"tools":[{"type":"function"}]})));
        assert!(request_has_tools(&json!({"functions":[{"name":"f"}]})));
        assert!(!request_has_tools(&json!({"tools":[]})));
        assert!(!request_has_tools(&json!({"messages":[]})));
        for message in [
            json!({"role":"system","content":"s","tools":[{"type":"function"}]}),
            json!({"role":"assistant","content":"","tool_calls":[{"function":{"name":"f","arguments":"{}"}}]}),
        ] {
            assert!(request_has_tools(&json!({"messages":[message]})));
        }
    }

    #[test]
    fn request_has_non_text_content_detects_non_string_content() {
        for content in [
            json!([{"type":"image_url","image_url":"x"}]),
            json!([{"type":"text","text":"a"},{"type":"text","text":"b"}]),
            Value::Null,
        ] {
            assert!(
                request_has_non_text_content(&json!({
                    "messages":[{"role":"user","content":"hi"},{"role":"assistant","content":content}]
                })),
                "content {content} must block"
            );
        }
        assert!(request_has_non_text_content(&json!({
            "messages":[{"role":"assistant","tool_calls":[]}]
        })));
        assert!(!request_has_non_text_content(&json!({
            "messages":[{"role":"user","content":"hello"}]
        })));
    }

    #[test]
    fn request_has_multimodal_content_detects_media_parts() {
        for part in [
            json!({"type":"image_url","image_url":{"url":"x"}}),
            json!({"type":"video_url","video_url":{"url":"x"}}),
            json!({"type":"audio_url","audio_url":{"url":"x"}}),
            json!({"type":"input_audio","input_audio":{"data":"x"}}),
        ] {
            assert!(
                request_has_multimodal_content(&json!({
                    "messages":[{"role":"user","content":"hi"},{"role":"user","content":[part]}]
                })),
                "part {part} is multimodal"
            );
        }
        for content in [
            json!("hello"),
            json!([{"type":"text","text":"a"},{"type":"text","text":"b"}]),
            json!([{"type":"refusal","refusal":"no"}]),
            json!([{"type":"thinking","thinking":"hmm"}]),
            json!([{"text":"untyped"}]),
            json!(["bare string"]),
            Value::Null,
        ] {
            assert!(
                !request_has_multimodal_content(&json!({
                    "messages":[{"role":"user","content":content}]
                })),
                "content {content} is not multimodal"
            );
        }
    }

    /// A media request is charged its text tokens plus a fixed allowance per
    /// media part, never the size of an inline base64 payload.
    #[test]
    fn prefill_work_charges_media_parts_not_payload_bytes() {
        let payload = "A".repeat(1_000_000); // ~1 MB inline image
        let value = json!({"messages":[{"role":"user","content":[
            {"type":"text","text":"describe"},
            {"type":"image_url","image_url":{"url":format!("data:image/png;base64,{payload}")}},
            {"type":"image_url","image_url":{"url":"https://x/y.png"}},
        ]}]});
        let body_len = value.to_string().len();
        let by_bytes = body_len / BYTES_PER_TOKEN_ESTIMATE;

        // Body-size fallback: payload bytes removed, two media allowances added.
        let est = estimate_prefill_work(Some(&value), None, body_len, by_bytes);
        assert!(est >= 2 * MEDIA_PART_TOKEN_ESTIMATE, "{est}");
        assert!(
            est < 2 * MEDIA_PART_TOKEN_ESTIMATE + 1_000,
            "{est} vs {by_bytes}"
        );

        // A known text token count (rendered ids or the text estimate) is used as is.
        assert_eq!(
            estimate_prefill_work(Some(&value), Some(40), body_len, 40),
            40 + 2 * MEDIA_PART_TOKEN_ESTIMATE
        );
        // The text estimate skips the inline payload too.
        let text = estimate_text_tokens(&value);
        assert!(text < 100, "{text}");
    }

    #[test]
    fn text_estimate_counts_text_not_json_or_media() {
        let ascii = "word ".repeat(2000); // 10_000 ASCII bytes
        let v = json!({"messages":[{"role":"user","content":ascii}]});
        let n = estimate_text_tokens(&v);
        assert!((2400..=2700).contains(&n), "{n}");

        // CJK: ~2/3 token per character, not 3 bytes / 4.
        let cjk = "中".repeat(3000);
        let n = estimate_text_tokens(&json!({"messages":[{"role":"user","content":cjk}]}));
        assert!((1900..=2100).contains(&n), "{n}");

        // Caller input_ids are counted exactly, not by their JSON digits.
        let ids: Vec<u32> = (100_000..102_000).collect();
        let v = json!({"input_ids": ids, "messages":[{"role":"user","content":"x"}]});
        assert_eq!(estimate_text_tokens(&v), 2000);

        // Schema keys (parameter names) count, not just values.
        let schema = |name_len: usize| {
            let props: serde_json::Map<String, Value> = (0..100)
                .map(|i| {
                    (
                        format!("{i}{}", "p".repeat(name_len)),
                        json!({"type": "string"}),
                    )
                })
                .collect();
            json!({"messages":[{"role":"user","content":"hi"}],
                "tools":[{"type":"function","function":{"name":"f",
                    "parameters":{"type":"object","properties":props}}}]})
        };
        let (short, long) = (
            estimate_text_tokens(&schema(2)),
            estimate_text_tokens(&schema(1000)),
        );
        assert!(long >= short + 20_000, "{short} vs {long}");

        // Numeric enum values count by their JSON text.
        let enum_schema = |n: u32| {
            json!({"messages":[{"role":"user","content":"hi"}],
                "tools":[{"type":"function","function":{"name":"f","parameters":{
                    "type":"object","properties":{"x":{"type":"integer",
                        "enum": (0..n).collect::<Vec<_>>()}}}}}]})
        };
        let (one, many) = (
            estimate_text_tokens(&enum_schema(1)),
            estimate_text_tokens(&enum_schema(20_000)),
        );
        assert!(many >= one + 20_000, "{one} vs {many}");

        // Tool schemas count; media payloads do not.
        let with_tools = json!({"messages":[{"role":"user","content":"hi"}],
            "tools":[{"type":"function","function":{"name":"f","description":"d".repeat(4000)}}]});
        assert!(estimate_text_tokens(&with_tools) >= 1000);
        let media = json!({"messages":[{"role":"user","content":[
            {"type":"text","text":"hi"},
            {"type":"image_url","image_url":{"url":"A".repeat(400_000)}}]}]});
        assert!(estimate_text_tokens(&media) < 10);
    }

    #[test]
    fn prefill_work_is_the_input_count_without_media() {
        let text = json!({"messages":[{"role":"user","content":"hello"}]});
        assert_eq!(estimate_prefill_work(Some(&text), None, 999, 123), 123);
        // Caller input_ids already are the engine's tokens.
        let ids = json!({"input_ids":[1,2,3],"messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":"x"}}]}]});
        assert_eq!(estimate_prefill_work(Some(&ids), None, 999, 3), 3);
        // Unparsed body keeps the existing estimate.
        assert_eq!(estimate_prefill_work(None, None, 999, 249), 249);
    }

    #[test]
    fn reasoning_history_is_an_expected_forwarding_omission() {
        let mut value = json!({"messages": [
            {"role":"user", "content":"hi"},
            {"role":"assistant", "content":"answer", "reasoning_content":"prior reasoning"},
            {"role":"user", "content":"next"}
        ]});
        assert!(!can_forward_chat_tokens(&value));
        assert_eq!(
            input_ids_forwarding(ForwardingScope::Guarded, Some(&value), None),
            InputIdsForwarding::Ineligible
        );
        value["messages"][1]["reasoning_content"] = Value::Null;
        assert!(can_forward_chat_tokens(&value));
        value["messages"][1]
            .as_object_mut()
            .unwrap()
            .remove("reasoning_content");
        assert!(can_forward_chat_tokens(&value));
        value["messages"][1]["reasoning"] = "prior reasoning".into();
        assert!(!can_forward_chat_tokens(&value));
    }

    #[test]
    fn role_rewrites_are_expected_forwarding_omissions() {
        for roles in [
            vec!["user", "user"],
            vec!["system", "system", "user"],
            vec!["user", "assistant", "system", "user"],
        ] {
            let messages: Vec<_> = roles
                .iter()
                .map(|role| json!({"role": role, "content": "text"}))
                .collect();
            let value = json!({"messages": messages});
            assert!(!can_forward_chat_tokens(&value), "{roles:?}");
            assert_eq!(
                input_ids_forwarding(ForwardingScope::Guarded, Some(&value), None),
                InputIdsForwarding::Ineligible
            );
        }
        assert!(can_forward_chat_tokens(&json!({"messages": [
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "next"}
        ]})));
    }

    #[test]
    fn can_forward_chat_tokens_allows_plain_text_chat() {
        assert!(can_forward_chat_tokens(&json!({
            "messages": [{"role": "user", "content": "hello"}]
        })));
    }

    #[test]
    fn can_forward_chat_tokens_blocks_unreplicated_signals() {
        let blockers = [
            json!({"messages":[{"role":"user","content":"hi"}],"input_ids":[7, 8]}),
            json!({"messages":[{"role":"user","content":"hi"}],"input_ids":"bad"}),
            json!({"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function"}]}),
            json!({"messages":[{"role":"user","content":[{"type":"image_url","image_url":"x"}]}]}),
            json!({"messages":[{"role":"user","content":"hi"}],"chat_template":"{{ custom }}"}),
            json!({"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":true}}),
            json!({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high"}),
            json!({"messages":[{"role":"user","content":"hi"}],"reasoning":{"enabled":true}}),
            json!({"messages":[{"role":"user","content":"hi"}],"task":"generate"}),
            json!({"messages":[{"role":"user","content":"hi"}],"continue_final_message":true}),
            json!({"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"partial"}]}),
        ];
        for b in blockers {
            assert!(
                !can_forward_chat_tokens(&b),
                "must NOT forward input_ids for: {b}"
            );
        }
    }

    #[test]
    fn can_forward_chat_tokens_ignores_null_and_false_fields() {
        assert!(can_forward_chat_tokens(&json!({
            "messages": [{"role": "user", "content": "hi"}],
            "input_ids": null,
            "chat_template": null,
            "reasoning_effort": null,
            "chat_template_kwargs": null,
            "continue_final_message": false
        })));
    }

    #[test]
    fn input_ids_forwarding_outcome_per_request() {
        use InputIdsForwarding::*;
        let chat = json!({"messages":[{"role":"user","content":"hi"}]});
        let tools = json!({"messages":[{"role":"user","content":"hi"}], "tools":[{"type":"function","function":{"name":"f"}}]});
        let prompt = json!({"prompt":"hi"});
        let image = json!({"messages":[{"role":"user","content":[
            {"type":"text","text":"what is this?"},
            {"type":"image_url","image_url":{"url":"x"}}
        ]}]});
        let text_parts =
            json!({"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]});
        let caller_ids = json!({"messages":[{"role":"user","content":"hi"}], "input_ids":[7]});
        let history = |assistant: Value| json!({"messages":[{"role":"user","content":"hi"}, assistant, {"role":"user","content":"next"}]});
        let reasoning_content =
            history(json!({"role":"assistant","content":"a","reasoning_content":"r"}));
        let reasoning_alias = history(json!({"role":"assistant","content":"a","reasoning":"r"}));
        let thinking_part = history(json!({"role":"assistant","content":[
            {"type":"thinking","thinking":"r"},
            {"type":"text","text":"a"}
        ]}));
        let (never, guarded, all) = (
            ForwardingScope::Never,
            ForwardingScope::Guarded,
            ForwardingScope::AllText,
        );
        for (scope, value, rendered, expected) in [
            (guarded, Some(&chat), Some(true), Forwarded),
            (guarded, Some(&chat), Some(false), TokenizeFailed),
            (guarded, Some(&chat), None, TokenizeFailed),
            (never, Some(&chat), Some(true), Disabled),
            (guarded, Some(&tools), Some(true), Ineligible),
            (guarded, Some(&prompt), None, Ineligible),
            (guarded, None, None, Ineligible),
            (guarded, Some(&image), None, IneligibleMultimodal),
            (never, Some(&image), None, Disabled),
            (guarded, Some(&text_parts), None, Ineligible),
            (all, Some(&tools), Some(true), Forwarded),
            (all, Some(&text_parts), Some(true), Forwarded),
            (all, Some(&image), None, IneligibleMultimodal),
            (all, Some(&caller_ids), Some(false), Ineligible),
            (all, Some(&reasoning_content), Some(true), Forwarded),
            (all, Some(&reasoning_alias), Some(true), Ineligible),
            (all, Some(&thinking_part), Some(true), Ineligible),
        ] {
            let tokens = rendered.map(|rendered_from_chat| RequestTokens {
                ids: vec![1, 2, 3],
                rendered_from_chat,
            });
            assert_eq!(
                input_ids_forwarding(scope, value, tokens.as_ref()),
                expected,
                "scope={scope:?}, request={value:?}, rendered={rendered:?}"
            );
        }
    }

    #[test]
    fn routing_fields_parse_with_nested_messages() {
        for stream in [true, false] {
            for messages in [
                json!([]),
                json!([{"role":"user","content":[{"type":"text","text":"hi"}]}]),
            ] {
                let body =
                    json!({"model":"tiny", "stream":stream, "messages":messages}).to_string();
                let fields = fields_of(&body);
                assert_eq!(fields.stream, Some(stream));
                assert_eq!(fields.model.as_deref(), Some("tiny"));
                assert_eq!(fields.requested_max_output_tokens(), None);
            }
        }
        let fields = fields_of(r#"{"model":"tiny","messages":[]}"#);
        assert_eq!(fields.stream, None);
        assert_eq!(fields.model.as_deref(), Some("tiny"));
    }

    #[test]
    fn routing_fields_count_media_parts_without_rejecting_odd_shapes() {
        let fields = fields_of(
            r#"{"model":"tiny","messages":[
                {"role":"system","content":"text only"},
                {"role":"user","content":[
                    {"type":"text","text":"what is this?"},
                    {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},
                    {"type":"image_url","image_url":"https://x/y.png"},
                    {"type":"input_audio","input_audio":{"data":"BBBB","format":"wav"}},
                    {"type":"video_url","video_url":{"url":"https://x/v.mp4"}},
                    {"type":"audio_url","audio_url":{"url":"https://x/a.wav"}}
                ]}
            ]}"#,
        );
        assert_eq!(
            fields.media,
            MediaCounts {
                images: 2,
                videos: 1,
                audios: 2
            }
        );
        assert_eq!(
            fields_of(r#"{"model":"tiny","messages":[]}"#).media,
            MediaCounts::default()
        );
        // The engine rejects these; the router still forwards them, counting nothing.
        for body in [
            r#"{"model":"tiny","messages":"hi"}"#,
            r#"{"model":"tiny","messages":[1,"x",null,[{"type":"image_url"}]]}"#,
            r#"{"model":"tiny","messages":[{"role":"user","content":[1,"x",[],{"type":7}]}]}"#,
            r#"{"model":"tiny","messages":{"type":"image_url"}}"#,
        ] {
            assert_eq!(fields_of(body).media, MediaCounts::default(), "{body}");
        }
    }

    #[test]
    fn generate_media_counts_single_list_and_batch_fields() {
        let single = json!({"text":"a","image_data":"x","audio_data":"data:audio/wav;base64,BB"});
        assert_eq!(
            generate_media(&single),
            MediaCounts {
                images: 1,
                videos: 0,
                audios: 1
            }
        );
        let batch = json!({
            "text":["a","b","c"],
            "image_data":[["x","y"],null,"z"],
            "video_data":["v1","v2","v3"]
        });
        assert_eq!(
            generate_media(&batch),
            MediaCounts {
                images: 3,
                videos: 3,
                audios: 0
            }
        );
        assert_eq!(generate_media(&json!({"text":"a"})), MediaCounts::default());
    }

    #[test]
    fn routing_fields_prefer_modern_output_budget() {
        for body in [
            r#"{"model":"tiny","messages":[],"max_completion_tokens":256}"#,
            r#"{"model":"tiny","max_tokens":128,"max_completion_tokens":256}"#,
        ] {
            assert_eq!(fields_of(body).requested_max_output_tokens(), Some(256));
        }
        let body = Bytes::from_static(
            br#"{"max_tokens":10,"max_output_tokens":27,"request_id":"resp_1"}"#,
        );
        let responses = parse_request_fields(&body, RESPONSES_PATH).unwrap();
        assert_eq!(responses.requested_max_output_tokens(), Some(27));
        assert!(responses.caller_set_rid);
        let chat = parse_routing_fields(&body).unwrap();
        assert_eq!(chat.requested_max_output_tokens(), Some(10));
        assert!(!chat.caller_set_rid);
    }

    #[test]
    fn routing_fields_reject_invalid_requests_without_exposing_parser_details() {
        for body in [
            "null",
            "[]",
            r#""hi""#,
            "42",
            "{not json}",
            r#"{"stream":"not-a-bool"}"#,
            r#"{"stream":true,"stream":false}"#,
        ] {
            let error = parse_routing_fields(&Bytes::copy_from_slice(body.as_bytes())).unwrap_err();
            assert!(
                matches!(error, ApiError::BadRequest(ref message)
                if message == "invalid request: body must be a JSON object"),
                "{body}: {error:?}"
            );
        }
    }

    fn fields_of(body: &str) -> RoutingFields {
        parse_routing_fields(&Bytes::copy_from_slice(body.as_bytes())).unwrap()
    }

    fn overrides_of(conflict: ConflictPolicy, json: &str) -> SamplingOverrides {
        crate::config::parse_sampling_overrides(json, conflict).expect("test config must parse")
    }

    fn metrics() -> Arc<MetricsRegistry> {
        MetricsRegistry::new()
    }

    fn assert_rejections(metrics: &MetricsRegistry, param: &str, count: usize) {
        let rendered = metrics.render();
        let expected =
            format!(r#"sgl_router_sampling_contract_rejections_total{{param="{param}"}} {count}"#);
        assert!(
            rendered.contains(&expected),
            "missing {expected}:\n{rendered}"
        );
    }

    #[test]
    fn unconfigured_sampling_overrides_inject_nothing() {
        let overrides = SamplingOverrides::default();
        let p = fields_of(r#"{"model":"x","temperature":0.7,"n":4}"#);
        assert_eq!(
            resolve_sampling_defaults(&overrides, &p, &metrics()).unwrap(),
            vec![]
        );
    }

    fn reject_overrides() -> SamplingOverrides {
        overrides_of(
            ConflictPolicy::Reject,
            r#"{"top_p": 0.95, "frequency_penalty": 0.0, "presence_penalty": 0.0,
                "n": 1, "temperature": {"min": 0, "max": 1}}"#,
        )
    }

    #[test]
    fn reject_mode_injects_missing_exact_values_but_not_ranges() {
        let inject = resolve_sampling_defaults(
            &reject_overrides(),
            &fields_of(r#"{"model":"x","messages":[]}"#),
            &metrics(),
        )
        .unwrap();
        assert_eq!(
            inject
                .iter()
                .map(|(f, v)| (f.wire_name(), v.to_string()))
                .collect::<Vec<_>>(),
            vec![
                ("top_p", "0.95".to_string()),
                ("frequency_penalty", "0.0".to_string()),
                ("presence_penalty", "0.0".to_string()),
                ("n", "1".to_string()),
            ]
        );
    }

    #[test]
    fn reject_mode_pins_configured_values_and_admits_a_band() {
        let overrides = reject_overrides();
        for (field, value, accepted) in [
            ("temperature", "0.0", true),
            ("temperature", "0.6", true),
            ("temperature", "1.0", true),
            ("temperature", "1.1", false),
            ("temperature", "2.0", false),
            ("temperature", "-0.1", false),
            ("top_p", "0.95", true),
            ("top_p", r#""0.95""#, true),
            ("top_p", "0.8", false),
            ("top_p", r#""0.8""#, false),
            ("top_p", r#""hot""#, false),
            ("presence_penalty", "0", true),
            ("presence_penalty", "0.5", false),
            ("frequency_penalty", "0", true),
            ("frequency_penalty", "0.5", false),
            ("n", "1", true),
            ("n", "true", true),
            ("n", "2", false),
        ] {
            let body = format!(r#"{{"model":"x","{field}":{value}}}"#);
            let result = resolve_sampling_defaults(&overrides, &fields_of(&body), &metrics());
            if accepted {
                let inject = result.unwrap_or_else(|error| panic!("{body}: {error:?}"));
                assert!(
                    !inject.iter().any(|(f, _)| f.wire_name() == field),
                    "{body}"
                );
            } else {
                assert!(
                    matches!(result, Err(ApiError::SamplingContract { .. })),
                    "{body}: {result:?}"
                );
            }
        }
    }

    #[test]
    fn exact_temperature_rejects_conflicts_and_injects_when_absent() {
        let exact = overrides_of(ConflictPolicy::Reject, r#"{"temperature": 1.0}"#);
        let p = fields_of(r#"{"model":"x","temperature":0.6}"#);
        assert!(resolve_sampling_defaults(&exact, &p, &metrics()).is_err());
        assert_eq!(
            resolve_sampling_defaults(&exact, &fields_of(r#"{"model":"x"}"#), &metrics()).unwrap(),
            vec![(SamplingField::Temperature, Number::from_f64(1.0).unwrap())]
        );
    }

    #[test]
    fn allow_mode_only_injects_missing_or_null_parameters() {
        let overrides = overrides_of(
            ConflictPolicy::Allow,
            r#"{"temperature":1,"top_p":0.95,"n":1}"#,
        );
        for (body, fields) in [
            (r#"{"model":"x"}"#, vec!["temperature", "top_p", "n"]),
            (r#"{"temperature":0.6,"top_p":0.8,"n":4}"#, vec![]),
            (r#"{"temperature":0.6}"#, vec!["top_p", "n"]),
            (
                r#"{"temperature":null,"top_p":0.95,"n":1}"#,
                vec!["temperature"],
            ),
            (r#"{"temperature":"abc","top_p":[1],"n":1}"#, vec![]),
        ] {
            let inject =
                resolve_sampling_defaults(&overrides, &fields_of(body), &metrics()).unwrap();
            assert_eq!(
                inject
                    .iter()
                    .map(|(f, _)| f.wire_name())
                    .collect::<Vec<_>>(),
                fields,
                "{body}"
            );
        }
    }

    #[test]
    fn outgoing_body_combines_sampling_defaults_and_input_ids() {
        let body =
            Bytes::from_static(br#"{"model":"x","messages":[{"role":"user","content":"hi"}]}"#);
        let overrides = overrides_of(
            ConflictPolicy::Reject,
            r#"{"top_p":0.95,"top_k":1000,"frequency_penalty":0.0,"presence_penalty":0.0,"n":1}"#,
        );
        let inject = resolve_sampling_defaults(
            &overrides,
            &parse_routing_fields(&body).unwrap(),
            &metrics(),
        )
        .unwrap();
        let out = build_outgoing_body(&body, None, Some(&[1, 2, 3]), None, &inject, None).unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&out).unwrap(),
            json!({
                "model":"x", "messages":[{"role":"user","content":"hi"}],
                "input_ids":[1,2,3], "top_p":0.95, "top_k":1000,
                "frequency_penalty":0.0, "presence_penalty":0.0, "n":1
            })
        );
    }

    #[test]
    fn duplicate_sampling_key_takes_the_last_value_like_the_engine() {
        let overrides = overrides_of(ConflictPolicy::Reject, r#"{"temperature": 1}"#);

        let p = fields_of(r#"{"model":"x","temperature":0.5,"temperature":1}"#);
        assert!(resolve_sampling_defaults(&overrides, &p, &metrics()).is_ok());

        let p = fields_of(r#"{"model":"x","temperature":1,"temperature":0.5}"#);
        let err = resolve_sampling_defaults(&overrides, &p, &metrics()).unwrap_err();
        assert!(
            format!("{err}").contains("got 0.5"),
            "must judge the last value; got {err}"
        );
    }

    #[test]
    fn duplicate_routing_key_still_rejects() {
        for body in [
            r#"{"model":"a","model":"b"}"#,
            r#"{"stream":true,"stream":false}"#,
            r#"{"max_tokens":1,"max_tokens":2}"#,
            r#"{"max_completion_tokens":1,"max_completion_tokens":2}"#,
            r#"{"stream":null,"stream":true}"#,
        ] {
            let b = Bytes::copy_from_slice(body.as_bytes());
            assert!(
                parse_routing_fields(&b).is_err(),
                "{body} must be rejected as ambiguous"
            );
        }
    }

    #[test]
    fn oversized_non_numeric_sampling_value_is_drained_not_materialized() {
        let big_array = format!("[{}]", "1,".repeat(50_000) + "1");
        let big_string = format!("\"{}\"", "x".repeat(200_000));
        let big_object = format!("{{{}\"k\":1}}", "\"j\":[[[1]]],".repeat(10_000));
        for value in [&big_array, &big_string, &big_object] {
            let body = format!(r#"{{"model":"x","temperature":{value}}}"#);
            let fields = fields_of(&body);
            assert_eq!(
                fields.sampling_field(SamplingField::Temperature),
                SamplingValue::Unusable,
                "a non-numeric value must collapse to Unusable"
            );
            let allow = overrides_of(ConflictPolicy::Allow, r#"{"temperature": 1}"#);
            let inject = resolve_sampling_defaults(&allow, &fields, &metrics()).unwrap();
            assert!(inject.is_empty(), "must not inject over a client value");
            let reject = overrides_of(ConflictPolicy::Reject, r#"{"temperature": 1}"#);
            assert!(
                resolve_sampling_defaults(&reject, &fields, &metrics()).is_err(),
                "reject must refuse a value it cannot read as a number"
            );
        }
    }

    #[test]
    fn sampling_values_normalize_to_numbers() {
        let p = fields_of(r#"{"model":"x","temperature":" 0.7 ","top_k":40,"min_p":0.05}"#);
        assert_eq!(
            p.sampling_field(SamplingField::Temperature),
            SamplingValue::Number(0.7)
        );
        assert_eq!(
            p.sampling_field(SamplingField::TopK),
            SamplingValue::Number(40.0)
        );
        assert_eq!(
            p.sampling_field(SamplingField::MinP),
            SamplingValue::Number(0.05)
        );
        assert_eq!(p.sampling_field(SamplingField::N), SamplingValue::Absent);
    }

    #[test]
    fn contract_rejection_has_its_own_error_code_and_counter() {
        let overrides = overrides_of(ConflictPolicy::Reject, r#"{"top_p": 0.95}"#);
        let metrics = metrics();
        let p = fields_of(r#"{"model":"x","top_p":0.5}"#);

        let err = resolve_sampling_defaults(&overrides, &p, &metrics).unwrap_err();
        let ApiError::SamplingContract { param, .. } = &err else {
            panic!("expected SamplingContract, got {err:?}");
        };
        assert_eq!(*param, "top_p");
        let msg = format!("{err}");
        assert!(msg.contains("top_p") && msg.contains("0.5"), "got {msg}");

        resolve_sampling_defaults(&overrides, &p, &metrics).unwrap_err();
        assert_rejections(&metrics, "top_p", 2);
    }

    #[test]
    fn sampling_splice_preserves_bytes_and_overrides_null_with_or_without_cached_json() {
        let config = overrides_of(ConflictPolicy::Reject, r#"{"temperature":1.0,"n":1}"#);
        for (raw, expected) in [
            (r#"{}"#, r#"{"temperature":1.0,"n":1}"#),
            (r#"{ }"#, r#"{ "temperature":1.0,"n":1}"#),
            (
                "\n\t {\"a\":1}",
                "\n\t {\"a\":1,\"temperature\":1.0,\"n\":1}",
            ),
            (r#"{"a":"}"}"#, r#"{"a":"}","temperature":1.0,"n":1}"#),
            ("{\"a\":1} \n", "{\"a\":1,\"temperature\":1.0,\"n\":1} \n"),
            (
                r#"{ "model" : "x" ,  "messages" : [ ] }"#,
                r#"{ "model" : "x" ,  "messages" : [ ] ,"temperature":1.0,"n":1}"#,
            ),
            (
                r#"{ "model" : "x" }"#,
                r#"{ "model" : "x" ,"temperature":1.0,"n":1}"#,
            ),
            (
                r#"{"model":"x","temperature":null}"#,
                r#"{"model":"x","temperature":null,"temperature":1.0,"n":1}"#,
            ),
        ] {
            let body = Bytes::copy_from_slice(raw.as_bytes());
            let inject = resolve_sampling_defaults(&config, &fields_of(raw), &metrics()).unwrap();
            assert_eq!(inject.len(), 2);
            for value in [None, Some(serde_json::from_slice(&body).unwrap())] {
                let out = build_outgoing_body(&body, value, None, None, &inject, None).unwrap();
                assert_eq!(std::str::from_utf8(&out).unwrap(), expected, "{raw}");
                let parsed: Value = serde_json::from_slice(&out).unwrap();
                assert_eq!(parsed["temperature"], json!(1.0));
                assert_eq!(parsed["n"], json!(1));
            }
        }
    }

    #[test]
    fn values_the_engine_reads_as_numbers_are_judged_not_waved_through() {
        for (body_value, engine_sees) in [("false", 0.0), ("true", 1.0), (r#""0.5_0""#, 0.5)] {
            let fields = fields_of(&format!(r#"{{"model":"x","temperature":{body_value}}}"#));
            assert_eq!(
                fields.sampling_field(SamplingField::Temperature),
                SamplingValue::Number(engine_sees),
                "{body_value} must be read as the number the engine will use"
            );

            let pinned_elsewhere = overrides_of(ConflictPolicy::Reject, r#"{"temperature": 2}"#);
            assert!(
                resolve_sampling_defaults(&pinned_elsewhere, &fields, &metrics()).is_err(),
                "{body_value} differs from the pin and must be rejected"
            );

            let pinned_here = overrides_of(
                ConflictPolicy::Reject,
                &format!(r#"{{"temperature": {engine_sees}}}"#),
            );
            assert!(
                resolve_sampling_defaults(&pinned_here, &fields, &metrics()).is_ok(),
                "{body_value} IS the pinned value to the engine, so it must pass"
            );
        }
    }

    #[test]
    // Expected values were checked against pydantic 2.13.5 with Optional[float].
    fn numeric_strings_are_read_the_way_the_engine_reads_them() {
        #[rustfmt::skip]
        let cases: &[(&str, Option<f64>)] = &[
            ("1_0", Some(10.0_f64)),
            ("1_000.5", Some(1000.5_f64)),
            ("0.5_0", Some(0.5_f64)),
            ("1_0.5_0", Some(10.5_f64)),
            ("0.5e1_0", Some(5000000000.0_f64)),
            ("1_2_3", Some(123.0_f64)),
            ("1_000_000", Some(1000000.0_f64)),
            ("0_1", Some(1.0_f64)),
            ("1_0.0_1", Some(10.01_f64)),
            ("-1_0", Some(-10.0_f64)),
            ("+1_0", Some(10.0_f64)),
            ("1_0e1_0", Some(100000000000.0_f64)),
            ("1._5", Some(1.5_f64)),
            ("1_.5", Some(1.5_f64)),
            ("1e_5", Some(100000.0_f64)),
            ("1_e5", Some(100000.0_f64)),
            ("-_1", Some(-1.0_f64)),
            ("+_1", Some(1.0_f64)),
            ("._5", Some(0.5_f64)),
            ("-_.5", Some(-0.5_f64)),
            ("1_._5", Some(1.5_f64)),
            ("+_.5", Some(0.5_f64)),
            ("1_.", Some(1.0_f64)),
            ("_1", None),
            ("1_", None),
            ("1__0", None),
            ("_", None),
            ("__", None),
            ("._", None),
            ("-_", None),
            ("_.5", None),
            ("1e5_", None),
            ("_1.5", None),
            ("1.5_", None),
            ("0_x10", None),
            ("1_0e_1_0", Some(100000000000.0_f64)),
            (" 1_0 ", None),
            ("_ 1", None),
            ("1 _0", None),
            (" __1 ", None),
            ("\t1_0\n", None),
            ("0.5", Some(0.5_f64)),
            ("  1.5  ", Some(1.5_f64)),
            ("1e-1", Some(0.1_f64)),
            ("+1.5", Some(1.5_f64)),
            (".5", Some(0.5_f64)),
            ("1.", Some(1.0_f64)),
            ("-0", Some(-0.0_f64)),
            ("1E5", Some(100000.0_f64)),
            ("inf", Some(f64::INFINITY)),
            ("-inf", Some(f64::NEG_INFINITY)),
            ("Infinity", Some(f64::INFINITY)),
            ("nan", Some(f64::NAN)),
            ("NaN", Some(f64::NAN)),
            ("0x10", None),
            ("0b101", None),
            ("0o17", None),
            ("1,5", None),
            ("1.5f", None),
            ("", None),
            (" ", None),
            ("abc", None),
            ("1e400", Some(f64::INFINITY)),
        ];
        for &(input, want) in cases {
            let got = parse_engine_numeric_string(input);
            match (got, want) {
                (Some(g), Some(w)) if g.is_nan() && w.is_nan() => {}
                _ => assert_eq!(got, want, "parse_engine_numeric_string({input:?})"),
            }
        }
    }

    #[test]
    fn overlong_numeric_string_is_not_normalized_and_is_refused() {
        let long = format!("1{}", "_0".repeat(MAX_SAMPLING_NUMERIC_LEN));
        assert!(long.len() > MAX_SAMPLING_NUMERIC_LEN);
        assert_eq!(parse_engine_numeric_string(&long), None);

        let fields = fields_of(&format!(r#"{{"model":"x","temperature":"{long}"}}"#));
        let overrides = overrides_of(ConflictPolicy::Reject, r#"{"temperature": 1}"#);
        assert!(resolve_sampling_defaults(&overrides, &fields, &metrics()).is_err());
    }

    #[test]
    fn unreadable_value_rejection_is_counted_and_named() {
        for (config, body, expected_detail) in [
            (
                r#"{"temperature": 1}"#,
                r#"{"model":"x","temperature":"abc"}"#,
                "expected 1 (or omit the field), got a non-numeric value",
            ),
            (
                r#"{"temperature": {"min": 0.5, "max": 1.5}}"#,
                r#"{"model":"x","temperature":{"a":1}}"#,
                "must be a number between 0.5 and 1.5, got a non-numeric value",
            ),
        ] {
            let overrides = overrides_of(ConflictPolicy::Reject, config);
            let metrics = metrics();
            let fields = fields_of(body);

            let err = resolve_sampling_defaults(&overrides, &fields, &metrics).unwrap_err();
            match &err {
                ApiError::SamplingContract { param, detail } => {
                    assert_eq!(*param, "temperature");
                    assert_eq!(detail, expected_detail);
                }
                other => panic!("expected SamplingContract, got {other:?}"),
            }
            assert_rejections(&metrics, "temperature", 1);
        }
    }

    #[test]
    fn out_of_range_number_literal_does_not_fail_parsing() {
        for body in [
            r#"{"model":"x","temperature":1e400}"#,
            r#"{"model":"x","temperature":-1e309}"#,
            r#"{"model":"x","top_k":1E1000,"stream":true}"#,
        ] {
            let fields = parse_routing_fields(&Bytes::copy_from_slice(body.as_bytes()))
                .unwrap_or_else(|e| panic!("{body} must still parse: {e:?}"));
            assert_eq!(fields.model.as_deref(), Some("x"), "{body}");
        }
        let fields = fields_of(r#"{"model":"x","temperature":1e400,"stream":true}"#);
        assert_eq!(fields.stream, Some(true));

        let fields = fields_of(r#"{"model":"x","temperature":1e400}"#);
        assert_eq!(
            fields.sampling_field(SamplingField::Temperature),
            SamplingValue::Unusable
        );
        let allow = overrides_of(ConflictPolicy::Allow, r#"{"temperature": 1}"#);
        assert!(resolve_sampling_defaults(&allow, &fields, &metrics())
            .unwrap()
            .is_empty());
        let reject = overrides_of(ConflictPolicy::Reject, r#"{"temperature": 1}"#);
        assert!(resolve_sampling_defaults(&reject, &fields, &metrics()).is_err());

        for bad in [
            r#"{"model":"x","stream":true,"stream":false}"#,
            "[]",
            "null",
            "{oops",
        ] {
            assert!(
                parse_routing_fields(&Bytes::copy_from_slice(bad.as_bytes())).is_err(),
                "{bad} must still be rejected"
            );
        }
    }

    #[test]
    fn every_violated_parameter_is_counted_not_just_the_first() {
        let overrides = overrides_of(
            ConflictPolicy::Reject,
            r#"{"temperature": 1, "top_p": 0.95, "n": 1}"#,
        );
        let metrics = metrics();
        let fields = fields_of(r#"{"model":"x","temperature":0.7,"top_p":0.8,"n":2}"#);

        let err = resolve_sampling_defaults(&overrides, &fields, &metrics).unwrap_err();
        let ApiError::SamplingContract { param, .. } = &err else {
            panic!("expected SamplingContract, got {err:?}");
        };
        assert_eq!(*param, "temperature");

        for name in ["temperature", "top_p", "n"] {
            assert_rejections(&metrics, name, 1);
        }
    }

    #[test]
    fn overlong_plain_numeric_string_is_not_parsed() {
        let long = "1".repeat(MAX_SAMPLING_NUMERIC_LEN + 1);
        assert_eq!(parse_engine_numeric_string(&long), None);
        assert_eq!(
            parse_engine_numeric_string(&"1".repeat(MAX_SAMPLING_NUMERIC_LEN)),
            "1".repeat(MAX_SAMPLING_NUMERIC_LEN).parse::<f64>().ok(),
            "a value at the cap is still read"
        );
    }

    #[test]
    fn abort_opt_outs_follow_caller_rid_and_effective_sample_count() {
        for raw in [r#"{"rid":"abc"}"#, r#"{"rid":["a","b"]}"#] {
            assert!(fields_of(raw).caller_set_rid);
        }
        assert!(!fields_of(r#"{"rid":null}"#).caller_set_rid);
        for (raw, fan_out) in [
            (r#"{}"#, false),
            (r#"{"n":1}"#, false),
            (r#"{"n":2}"#, true),
            (r#"{"n":"3"}"#, true),
            (r#"{"n":[2]}"#, true),
        ] {
            assert_eq!(
                requests_multiple_samples(&fields_of(raw), &[]),
                fan_out,
                "{raw}"
            );
        }
        for (config, fan_out) in [(r#"{"n":1}"#, false), (r#"{"n":4}"#, true)] {
            let fields = fields_of("{}");
            let defaults = resolve_sampling_defaults(
                &overrides_of(ConflictPolicy::Reject, config),
                &fields,
                &metrics(),
            )
            .unwrap();
            assert_eq!(requests_multiple_samples(&fields, &defaults), fan_out);
        }
    }

    #[test]
    fn cache_namespace_follows_sglang_resolution_per_route() {
        let ns = |path: &str, body: Value| {
            let ns = cache_namespace(path, &body);
            (ns.cache_salt, ns.lora_name, ns.ambiguous)
        };
        let some = |s: &str| Some(s.to_owned());
        let body = json!({"model": "m: b ", "lora_path": "a", "cache_salt": "t"});
        // `model: base:adapter` wins on OpenAI routes; only generation is salted.
        assert_eq!(ns(CHAT_PATH, body.clone()), (some("t"), some("b"), false));
        assert_eq!(
            ns(COMPLETIONS_PATH, body.clone()),
            (some("t"), some("b"), false)
        );
        assert_eq!(
            ns(GENERATE_PATH, body.clone()),
            (some("t"), some("a"), false)
        );
        assert_eq!(ns(EMBEDDINGS_PATH, body.clone()), (None, some("b"), false));
        assert_eq!(ns(CLASSIFY_PATH, body), (None, None, false));
        // Empty values mean none; a per-prompt list counts when uniform.
        let empty = json!({"model": "m:", "lora_path": "", "cache_salt": ""});
        assert_eq!(ns(CHAT_PATH, empty), (None, None, false));
        let uniform = json!({"lora_path": ["a", "a"], "cache_salt": ["t"]});
        assert_eq!(ns(GENERATE_PATH, uniform), (some("t"), some("a"), false));
        let mixed = json!({"lora_path": ["a", "b"]});
        assert_eq!(ns(GENERATE_PATH, mixed), (None, None, true));
    }
}
