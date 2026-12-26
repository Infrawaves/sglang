// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use super::forward::SelectedWorkers;
use super::preparation::PreparedRequest;
use super::{
    nonempty_header, parse_optional_positive_f64_header, parse_optional_positive_u64_header,
    record_prefill_route, X_SGL_TPS_SLO, X_SGL_TTFT_SLO_MS,
};
use crate::buckets_reorg::{Bucket, BucketRequest, BucketResolver, SloPreference};
use crate::discovery::{ModelId, WorkerId};
use crate::policies_reorg::{PickError, Stage};
use crate::server::app_context::AppContext;
use crate::server::error::ApiError;
use axum::http::HeaderMap;

/// Bucket-first selection used when `AppContext::chat_routing` is reorg.
pub(super) async fn select_workers(
    ctx: &AppContext,
    resolver: &BucketResolver,
    request: &PreparedRequest,
    headers: &HeaderMap,
    excluded: &[WorkerId],
) -> Result<SelectedWorkers, ApiError> {
    select_workers_inner(ctx, resolver, request, headers, excluded, None)
        .await
        .map(|(workers, _)| workers)
}

pub(super) async fn select_workers_for_prefill<'a>(
    ctx: &AppContext,
    resolver: &'a BucketResolver,
    request: &PreparedRequest,
    headers: &HeaderMap,
    prefill: &std::sync::Arc<crate::workers::Worker>,
) -> Result<(SelectedWorkers, &'a Bucket), ApiError> {
    select_workers_inner(ctx, resolver, request, headers, &[], Some(prefill)).await
}

pub(super) fn matching_buckets<'a>(
    resolver: &'a BucketResolver,
    request: &PreparedRequest,
    headers: &HeaderMap,
) -> Result<Vec<&'a Bucket>, ApiError> {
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
        .map_err(|error| selection_error(error, &request.model, None))?;
    if buckets.is_empty() {
        return Err(selection_error(
            PickError::NoMatchingBucket,
            &request.model,
            None,
        ));
    }
    Ok(buckets)
}

async fn select_workers_inner<'a>(
    ctx: &AppContext,
    resolver: &'a BucketResolver,
    request: &PreparedRequest,
    headers: &HeaderMap,
    excluded: &[WorkerId],
    prefill: Option<&std::sync::Arc<crate::workers::Worker>>,
) -> Result<(SelectedWorkers, &'a Bucket), ApiError> {
    let buckets = matching_buckets(resolver, request, headers)?;
    let prefix = crate::policies_reorg::cache_aware::PrefixMemo::default();
    let bucket_request = BucketRequest {
        prefix: Some(&prefix),
        model: &request.model,
        input_tokens: request.sequence_token_count as u64,
        total_input_tokens: request.input_token_count as u64,
        expected_peak_tokens: request.expected_peak_sequence_tokens,
        token_ids: request.tokens.as_ref().map(|tokens| tokens.ids.as_slice()),
        cache_namespace: &request.cache_namespace,
        session_key: ctx
            .config
            .model
            .affinity
            .as_ref()
            .and_then(|config| nonempty_header(headers, &config.session_id_header)),
        routing_key: ctx
            .config
            .model
            .sticky
            .as_ref()
            .and_then(|config| nonempty_header(headers, &config.header_name)),
        excluded,
    };
    let mut rejections: Option<Vec<_>> = None;
    let mut missing_stage = None;
    for bucket in buckets {
        let selected = match prefill {
            Some(p) => {
                bucket
                    .pick_for_prefill(&ctx.registry, &bucket_request, p)
                    .await
            }
            None => {
                let fallback =
                    ctx.config.proxy.pull.mode == crate::config::PrefillDispatchMode::Pull;
                bucket
                    .pick_for_push(&ctx.registry, &bucket_request, fallback)
                    .await
            }
        };
        match selected {
            Ok(picks) => {
                record_prefill_route(
                    ctx,
                    prefix.local_signal().as_deref(),
                    &picks.prefill.engine.url,
                );
                // Dispatch only after this bucket supplies the entire plain or PD selection.
                return Ok((
                    SelectedWorkers {
                        prefill: picks.prefill.engine,
                        decode: picks.decode.map(|pick| pick.engine),
                        track_dispatch_timestamps: bucket.needs_dispatch_timestamps(),
                    },
                    bucket,
                ));
            }
            Err((stage, error)) => {
                tracing::debug!(bucket = %bucket.id, ?stage, %error, "bucket selection failed");
                match error {
                    PickError::NoCandidates => {
                        // A pinned P matched an earlier bucket. Preserve D's backoff
                        // even if this bucket does not contain that P.
                        if prefill.is_none() || missing_stage != Some(Stage::Decode) {
                            missing_stage = Some(stage);
                        }
                    }
                    PickError::NoAdmissibleEngine(reasons) => {
                        rejections.get_or_insert_with(Vec::new).extend(reasons);
                    }
                    PickError::AdmissionRejected(reason) => {
                        rejections.get_or_insert_with(Vec::new).push(reason);
                    }
                    error => return Err(selection_error(error, &request.model, Some(stage))),
                }
            }
        }
    }
    // Preserve admission exhaustion even if a later bucket has no candidates.
    let error = match rejections {
        Some(reasons) => PickError::NoAdmissibleEngine(reasons),
        None => PickError::NoCandidates,
    };
    Err(selection_error(error, &request.model, missing_stage))
}

fn selection_error(error: PickError, model: &ModelId, stage: Option<Stage>) -> ApiError {
    tracing::warn!(%model, ?stage, %error, "reorg selection failed");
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
        PickError::NoAdmissibleEngine(_) | PickError::AdmissionRejected(_) => {
            ApiError::PolicySelectionFailed {
                model: model.0.clone(),
            }
        }
        error => ApiError::Internal(error.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buckets_reorg::{BucketGroups, EngineGroup};
    use crate::discovery::WorkerSpec;
    use crate::policies_reorg::power_of_two::PowerOfTwoPolicy;
    use std::sync::Arc;

    use crate::config::PrefillDispatchMode;
    use crate::policies_reorg::{Pick, PickRequest, Policy};
    use crate::workers::{EngineProfile, WireProtocol, Worker};
    use futures::future::BoxFuture;

    #[derive(Debug)]
    struct DeferredPick {
        miss: bool,
    }

    impl Policy for DeferredPick {
        fn pick<'a>(
            &'a self,
            engines: &'a [Arc<Worker>],
            _: &'a PickRequest<'a>,
        ) -> BoxFuture<'a, Result<Pick, PickError>> {
            Box::pin(async move {
                tokio::task::yield_now().await;
                if self.miss {
                    return Err(PickError::NoCandidates);
                }
                Ok(Pick {
                    engine: engines[0].clone(),
                    reason: "deferred",
                })
            })
        }
    }

    fn register(ctx: &AppContext, id: &str, mode: Stage, accepts_push: bool) {
        ctx.registry
            .add_with_cb(
                WorkerSpec {
                    id: WorkerId(id.into()),
                    url: format!("http://{id}"),
                    mode,
                    model_ids: vec![ModelId(ctx.config.model.id.clone())],
                    bootstrap_port: Some(8997),
                    ..Default::default()
                },
                None,
                EngineProfile {
                    accepts_push: Some(accepts_push),
                    ..WireProtocol::default().into()
                },
            )
            .unwrap();
    }

    #[tokio::test]
    async fn fallback_filters_workers_registered_during_an_earlier_bucket_lookup() {
        let mut ctx = AppContext::stub();
        ctx.config.proxy.pull.mode = PrefillDispatchMode::Pull;
        ctx.config.proxy.pull.push_fallback = true;
        let model = ModelId(ctx.config.model.id.clone());
        register(&ctx, "p1", Stage::Prefill, true);
        register(&ctx, "d", Stage::Decode, true);
        let policy = Arc::new(PowerOfTwoPolicy::new(ctx.engine_reported_load.clone()));
        let mut spare = EngineGroup::new(policy.clone());
        spare.worker_ids = Some([WorkerId("p2".into())].into());
        let resolver = BucketResolver::new(vec![
            Bucket::new(
                "a",
                BucketGroups::Pd {
                    prefill: EngineGroup::new(Arc::new(DeferredPick { miss: true })),
                    decode: EngineGroup::new(policy.clone()),
                },
            ),
            Bucket::new(
                "b",
                BucketGroups::Pd {
                    prefill: spare,
                    decode: EngineGroup::new(policy),
                },
            ),
        ])
        .unwrap();
        let req = PreparedRequest::generate(
            &ctx,
            model.clone(),
            r#"{"input_ids":[1],"sampling_params":{"n":2}}"#.into(),
        )
        .unwrap();
        let headers = HeaderMap::new();
        let selection = select_workers(&ctx, &resolver, &req, &headers, &[]);
        tokio::pin!(selection);
        assert!(futures::poll!(selection.as_mut()).is_pending());
        register(&ctx, "p2", Stage::Prefill, false);
        assert!(matches!(
            selection.await,
            Err(ApiError::NoPrefillWorkersAvailable { .. })
        ));
    }

    #[tokio::test]
    async fn fallback_revalidates_the_current_bucket_after_its_policy_awaits() {
        for spare in [false, true] {
            let mut ctx = AppContext::stub();
            ctx.config.proxy.pull.mode = PrefillDispatchMode::Pull;
            ctx.config.proxy.pull.push_fallback = true;
            let model = ModelId(ctx.config.model.id.clone());
            register(&ctx, "avoided", Stage::Prefill, true);
            register(&ctx, "p", Stage::Prefill, true);
            register(&ctx, "d", Stage::Decode, true);
            let resolver = BucketResolver::new(vec![Bucket::new(
                "pd",
                BucketGroups::Pd {
                    prefill: EngineGroup::new(Arc::new(DeferredPick { miss: false })),
                    decode: EngineGroup::new(Arc::new(PowerOfTwoPolicy::new(
                        ctx.engine_reported_load.clone(),
                    ))),
                },
            )])
            .unwrap();
            let req = PreparedRequest::generate(
                &ctx,
                model.clone(),
                r#"{"input_ids":[1],"sampling_params":{"n":2}}"#.into(),
            )
            .unwrap();
            let excluded = [WorkerId("avoided".into())];
            let headers = HeaderMap::new();
            let selection = select_workers(&ctx, &resolver, &req, &headers, &excluded);
            tokio::pin!(selection);
            assert!(futures::poll!(selection.as_mut()).is_pending());
            // Same identity and address, but the new worker refuses Push.
            register(&ctx, "p", Stage::Prefill, false);
            if spare {
                register(&ctx, "spare", Stage::Prefill, true);
                assert_eq!(selection.await.unwrap().prefill.id.0, "spare");
            } else {
                assert!(matches!(
                    selection.await,
                    Err(ApiError::NoPrefillWorkersAvailable { .. })
                ));
            }
        }
    }

    #[tokio::test]
    async fn pinned_decode_miss_survives_unrelated_bucket_but_push_keeps_last_stage() {
        let ctx = AppContext::stub();
        let model = ModelId(ctx.config.model.id.clone());
        let id = WorkerId("p1".into());
        ctx.registry
            .add(WorkerSpec {
                id: id.clone(),
                url: "http://p1".into(),
                mode: Stage::Prefill,
                model_ids: vec![model.clone()],
                bootstrap_port: Some(8997),
                ..Default::default()
            })
            .unwrap();
        let policy = Arc::new(PowerOfTwoPolicy::new(ctx.engine_reported_load.clone()));
        let bucket = |name: &str| {
            let mut prefill = EngineGroup::new(policy.clone());
            prefill.worker_ids = Some([WorkerId(name.into())].into());
            Bucket::new(
                name,
                BucketGroups::Pd {
                    prefill,
                    decode: EngineGroup::new(policy.clone()),
                },
            )
        };
        let resolver = BucketResolver::new(vec![bucket("p1"), bucket("p2")]).unwrap();
        let req = PreparedRequest::generate(&ctx, model, r#"{"input_ids":[1]}"#.into()).unwrap();
        let headers = HeaderMap::new();
        let p = ctx.registry.get(&id).unwrap();
        assert!(matches!(
            select_workers_for_prefill(&ctx, &resolver, &req, &headers, &p).await,
            Err(ApiError::NoDecodeWorkersAvailable { .. })
        ));
        assert!(matches!(
            select_workers(&ctx, &resolver, &req, &headers, &[]).await,
            Err(ApiError::NoPrefillWorkersAvailable { .. })
        ));
    }
}
