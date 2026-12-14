// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use super::forward::SelectedWorkers;
use super::preparation::PreparedRequest;
use super::{
    nonempty_header, parse_optional_positive_f64_header, parse_optional_positive_u64_header,
    prefix_match_stats, record_prefill_route, X_SGL_TPS_SLO, X_SGL_TTFT_SLO_MS,
};
use crate::buckets_reorg::{BucketRequest, BucketResolver, SloPreference};
use crate::discovery::{ModelId, WorkerId};
use crate::policies_reorg::admission::EngineMetrics;
use crate::policies_reorg::{PickError, Rejection, Stage};
use crate::server::app_context::AppContext;
use crate::server::error::ApiError;
use crate::workers::HeavyGateRejection;
use axum::http::HeaderMap;
use std::collections::BTreeSet;
use std::time::Instant;

/// Bucket-first selection used when `AppContext::chat_routing` is reorg.
pub(super) async fn select_workers(
    ctx: &AppContext,
    resolver: &BucketResolver,
    request: &PreparedRequest,
    headers: &HeaderMap,
    excluded: &[WorkerId],
) -> Result<SelectedWorkers, ApiError> {
    let limits = &ctx.config.model.reorg_admission;
    let retry_after = limits.effective_overload_retry_after_secs();
    let base_is_heavy = request.is_heavy(limits);
    if base_is_heavy
        && limits.heavy_req_min_queue_ms.is_none()
        && ctx.radix_tree_prefix_provider.is_none()
        && ctx.heavy_gate.pool_saturated()
    {
        tracing::debug!(
            model = %request.model,
            reason = "heavy_req_pool_limit",
            "reorg selection rejected heavy request at pool variance-wall cap",
        );
        return Err(ApiError::PoolOverloaded {
            model: request.model.0.clone(),
            reason: "heavy_req_pool_limit".into(),
            retry_after_secs: Some(retry_after),
            upstream_status: None,
        });
    }
    let input_tokens = request.sequence_token_count as u64;
    if request
        .output_tokens
        .is_some_and(|output| input_tokens.checked_add(output).is_none())
    {
        return Err(ApiError::BadRequest(
            "input and output token counts overflow".into(),
        ));
    }
    let expected_peak_tokens = request.expected_peak_sequence_tokens;

    let ttft_ms = if resolver.ttft_slo != SloPreference::Disabled {
        parse_optional_positive_u64_header(headers, &X_SGL_TTFT_SLO_MS, "TTFT SLO")?
    } else {
        None
    };
    let tokens_per_second = if resolver.tps_slo != SloPreference::Disabled {
        parse_optional_positive_f64_header(headers, &X_SGL_TPS_SLO, "TPS SLO")?
    } else {
        None
    };
    let buckets = resolver
        .resolve(
            input_tokens,
            expected_peak_tokens,
            ttft_ms,
            tokens_per_second,
        )
        .map_err(|error| selection_error(error, &request.model, None, retry_after))?;
    if buckets.is_empty() {
        return Err(selection_error(
            PickError::NoMatchingBucket,
            &request.model,
            None,
            retry_after,
        ));
    }
    let prefix = crate::policies_reorg::cache_aware::PrefixMemo::default();
    let session_key = ctx
        .config
        .model
        .affinity
        .as_ref()
        .and_then(|config| nonempty_header(headers, &config.session_id_header));
    let routing_key = ctx
        .config
        .model
        .sticky
        .as_ref()
        .and_then(|config| nonempty_header(headers, &config.header_name));

    let mut local_excluded = excluded.to_vec();
    let mut rejections: Option<Vec<_>> = None;
    let mut missing_stage = None;

    loop {
        let bucket_request = BucketRequest {
            prefix: Some(&prefix),
            model: &request.model,
            input_tokens,
            total_input_tokens: request.input_token_count as u64,
            expected_peak_tokens,
            token_ids: request.tokens.as_ref().map(|tokens| tokens.ids.as_slice()),
            cache_namespace: &request.cache_namespace,
            session_key,
            routing_key,
            excluded: &local_excluded,
            is_heavy: base_is_heavy,
        };
        let mut contended_worker = None;
        for bucket in &buckets {
            match bucket.pick_engines(&ctx.registry, &bucket_request).await {
                Ok(picks) => {
                    let local_signal = prefix.local_signal();
                    let stats = prefix_match_stats(ctx, local_signal.as_deref())
                        .get(picks.prefill.engine.url.as_str())
                        .copied()
                        .unwrap_or_default();
                    let is_heavy = request.is_heavy_with_cached_tokens(
                        limits,
                        stats.cached_tokens,
                        stats.strong_cache_hit,
                    );
                    let heavy_active = if is_heavy {
                        if limits.heavy_req_min_queue_ms.is_some() {
                            let snap = ctx.engine_reported_load.capture_snapshot(Instant::now());
                            limits.heavy_gate_active_on(&EngineMetrics::observe(
                                &picks.prefill.engine,
                                &snap,
                            ))
                        } else {
                            true
                        }
                    } else {
                        false
                    };
                    let heavy_guard = if heavy_active {
                        match ctx.heavy_gate.try_acquire(&picks.prefill.engine) {
                            Ok(guard) => guard,
                            Err(HeavyGateRejection::WorkerLimit) => {
                                contended_worker = Some(picks.prefill.engine.id.clone());
                                rejections.get_or_insert_with(Vec::new).push(Rejection {
                                    engine: picks.prefill.engine.id.clone(),
                                    reason: HeavyGateRejection::WorkerLimit.as_str().into(),
                                });
                                break;
                            }
                            Err(HeavyGateRejection::PoolLimit) => {
                                return Err(ApiError::PoolOverloaded {
                                    model: request.model.0.clone(),
                                    reason: HeavyGateRejection::PoolLimit.as_str().into(),
                                    retry_after_secs: Some(retry_after),
                                    upstream_status: None,
                                });
                            }
                        }
                    } else {
                        None
                    };
                    record_prefill_route(
                        ctx,
                        local_signal.as_deref(),
                        &picks.prefill.engine.url,
                    );
                    // Dispatch only after this bucket supplies the entire plain or PD selection
                    // and the heavy slot (if needed) is claimed.
                    // Track timestamped prefill tokens so effective_prefill_queue_ms closes the
                    // ~1 s ZMQ LoadStat reporting blind window.
                    return Ok(SelectedWorkers {
                        prefill: picks.prefill.engine,
                        decode: picks.decode.map(|pick| pick.engine),
                        track_dispatch_timestamps: true,
                        heavy_guard,
                    });
                }
                Err((stage, error)) => {
                    tracing::debug!(bucket = %bucket.id, ?stage, %error, "bucket selection failed");
                    match error {
                        PickError::NoCandidates => missing_stage = Some(stage),
                        PickError::NoAdmissibleEngine(reasons) => {
                            rejections.get_or_insert_with(Vec::new).extend(reasons);
                        }
                        PickError::AdmissionRejected(reason) => {
                            rejections.get_or_insert_with(Vec::new).push(reason);
                        }
                        error => {
                            return Err(selection_error(
                                error,
                                &request.model,
                                Some(stage),
                                retry_after,
                            ))
                        }
                    }
                }
            }
        }
        if let Some(worker_id) = contended_worker {
            local_excluded.push(worker_id);
            continue;
        }
        break;
    }
    // Preserve admission exhaustion even if a later bucket has no candidates.
    let error = match rejections {
        Some(reasons) => PickError::NoAdmissibleEngine(reasons),
        None => PickError::NoCandidates,
    };
    Err(selection_error(
        error,
        &request.model,
        missing_stage,
        retry_after,
    ))
}

fn summarize_overload_reason(reasons: &[Rejection]) -> String {
    let unique: BTreeSet<&str> = reasons.iter().map(|r| r.reason.as_str()).collect();
    if unique.is_empty() {
        "pool_overloaded".to_owned()
    } else {
        unique.into_iter().collect::<Vec<_>>().join(",")
    }
}

fn selection_error(
    error: PickError,
    model: &ModelId,
    stage: Option<Stage>,
    retry_after_secs: u64,
) -> ApiError {
    if matches!(
        error,
        PickError::NoAdmissibleEngine(_) | PickError::AdmissionRejected(_)
    ) {
        tracing::debug!(%model, ?stage, %error, "reorg selection rejected by admission");
    } else {
        tracing::warn!(%model, ?stage, %error, "reorg selection failed");
    }
    match error {
        PickError::NoMatchingBucket => {
            ApiError::BadRequest("no bucket supports the requested token length".into())
        }
        PickError::NoCandidates => match stage {
            Some(Stage::Prefill) => ApiError::NoPrefillWorkersAvailable {
                model: model.0.clone(),
            },
            Some(Stage::Decode) => ApiError::NoDecodeWorkersAvailable {
                model: model.0.clone(),
            },
            _ => ApiError::NoHealthyWorkers {
                model: model.0.clone(),
            },
        },
        PickError::NoAdmissibleEngine(reasons) => ApiError::PoolOverloaded {
            model: model.0.clone(),
            reason: summarize_overload_reason(&reasons),
            retry_after_secs: Some(retry_after_secs),
            upstream_status: None,
        },
        PickError::AdmissionRejected(rejection) => ApiError::PoolOverloaded {
            model: model.0.clone(),
            reason: rejection.reason,
            retry_after_secs: Some(retry_after_secs),
            upstream_status: None,
        },
        error => ApiError::Internal(error.into()),
    }
}
