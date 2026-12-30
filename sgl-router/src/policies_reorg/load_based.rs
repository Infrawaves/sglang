// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::time::Instant;

use futures::future::BoxFuture;

use crate::policies::load_based::LoadBasedPolicy as LoadBasedScores;
use crate::policies::scoring::ScoringPolicy;
use crate::policies::SelectionContext;
use crate::state::load_monitor::engine_reported_load::EngineReportedLoadTable;
use crate::workers::Worker;

use super::admission::{partition_admitted, AdmissionLimits, EngineAdmission};
use super::{Pick, PickError, PickRequest, Policy};

/// Selects the least-loaded admitted engine, scored like legacy `load_based`
/// (`--load-based-metric` and its token gate). Engines that fail admission are
/// never scored, so the pick fails only when no engine is admitted.
#[derive(Debug)]
pub struct LoadBasedPolicy {
    /// Shared application state; snapshots are local to each pick.
    engine_load: Arc<EngineReportedLoadTable>,
    scores: LoadBasedScores,
    pub admission: Arc<dyn EngineAdmission>,
}

impl LoadBasedPolicy {
    pub fn new(engine_load: Arc<EngineReportedLoadTable>, scores: LoadBasedScores) -> Self {
        Self {
            engine_load,
            scores,
            admission: Arc::new(AdmissionLimits::default()),
        }
    }
}

impl Policy for LoadBasedPolicy {
    fn pick<'a>(
        &'a self,
        engines: &'a [Arc<Worker>],
        request: &'a PickRequest<'a>,
    ) -> BoxFuture<'a, Result<Pick, PickError>> {
        Box::pin(async move {
            if engines.is_empty() {
                return Err(PickError::NoCandidates);
            }
            // Selection and admission use the same load observation.
            let load = self.engine_load.capture_snapshot(Instant::now());
            let (admitted, rejections) =
                partition_admitted(self.admission.as_ref(), engines, &load)?;
            if admitted.is_empty() {
                return Err(PickError::NoAdmissibleEngine(rejections));
            }
            let ctx = SelectionContext::new(request.model, None).with_load_snapshot(&load);
            let scores = self.scores.scores(&admitted, &ctx);
            let index = self
                .scores
                .selector()
                .pick(&admitted, &scores)
                .ok_or(PickError::NoCandidates)?;
            Ok(Pick {
                engine: Arc::clone(&admitted[index]),
                reason: "load_based",
            })
        })
    }

    /// Recent dispatches count toward load until the next engine report, so
    /// a burst between reports does not all land on the same engine.
    fn needs_dispatch_timestamps(&self) -> bool {
        ScoringPolicy::needs_dispatch_timestamps(&self.scores)
    }

    fn needs_token_count(&self) -> bool {
        ScoringPolicy::needs_token_count(&self.scores)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::LoadBasedMetric;
    use crate::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
    use crate::policies_reorg::Stage;

    fn worker(id: &str) -> Arc<Worker> {
        Arc::new(Worker::new(WorkerSpec {
            id: WorkerId(id.into()),
            url: format!("http://{id}:30000"),
            mode: WorkerMode::Prefill,
            model_ids: vec![ModelId("tiny".into())],
            ..Default::default()
        }))
    }

    #[tokio::test]
    async fn picks_the_least_loaded_engine_without_reports() {
        let policy = LoadBasedPolicy::new(EngineReportedLoadTable::new(), LoadBasedScores::new());
        let (a, b, c) = (worker("a"), worker("b"), worker("c"));
        let _a: Vec<_> = (0..3).map(|_| a.timestamped_load_guard(1)).collect();
        let _c: Vec<_> = (0..1).map(|_| c.timestamped_load_guard(1)).collect();
        let model = ModelId("tiny".into());
        let request = PickRequest::new(&model, Stage::Prefill, 16);
        let engines = [a, Arc::clone(&b), c];
        for _ in 0..8 {
            let pick = policy.pick(&engines, &request).await.unwrap();
            assert_eq!(pick.engine.id, b.id);
            assert_eq!(pick.reason, "load_based");
        }
    }

    #[test]
    fn requests_dispatch_timestamps_and_token_counts_by_metric() {
        let load = EngineReportedLoadTable::new();
        let requests = LoadBasedPolicy::new(Arc::clone(&load), LoadBasedScores::new());
        assert!(requests.needs_dispatch_timestamps());
        assert!(!requests.needs_token_count());
        let tokens =
            LoadBasedPolicy::new(load, LoadBasedScores::with_metric(LoadBasedMetric::Tokens));
        assert!(tokens.needs_token_count());
    }

    #[tokio::test]
    async fn empty_candidates_fail() {
        let policy = LoadBasedPolicy::new(EngineReportedLoadTable::new(), LoadBasedScores::new());
        let model = ModelId("tiny".into());
        let request = PickRequest::new(&model, Stage::Prefill, 16);
        assert!(matches!(
            policy.pick(&[], &request).await,
            Err(PickError::NoCandidates)
        ));
    }
}
