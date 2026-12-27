"""DFLASH on a pipelined PD prefill and the MLA-only draft backends.

- An earlier pipeline stage holds no draft: it runs the target forward with
  aux hidden capture (riding the PP proxy to the last stage) and skips every
  draft step.
- cute-dsl / TRT-LLM MLA serve only MLA layers, so a draft worker takes them
  only for DFLASH, whose hook admits them for MLA drafts.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative import draft_worker_common
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _earlier_stage_worker():
    runner = SimpleNamespace(
        spec_aux_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config={})
        ),
        spec_algorithm=SpeculativeAlgorithm.DFLASH,
        attn_backend=object(),
        prewarm_sampling=Mock(),
    )
    target = SimpleNamespace(
        device="cpu",
        model_runner=runner,
        forward_batch_generation=Mock(),
        random_seed=0,
    )
    with (
        get_context().override_server_args(pp_size=2) as server_args,
        get_parallel().override(
            tp_rank=0,
            tp_group=SimpleNamespace(world_size=1),
            pp_group=SimpleNamespace(is_last_rank=False),
        ),
        patch(
            "sglang.srt.model_loader.utils.get_model_architecture",
            return_value=(torch.nn.Module, "Draft"),
        ),
    ):
        return DFlashWorkerV2(server_args, gpu_id=0, nccl_port=0, target_worker=target)


class TestDFlashEarlierPipelineStage(CustomTestCase):
    def test_forward_runs_the_target_with_aux_capture_only(self):
        worker = _earlier_stage_worker()
        target_output = SimpleNamespace(new_seq_lens=None)
        worker._target_worker.forward_batch_generation.return_value = target_output
        batch = SimpleNamespace(seq_lens=object())
        proxy = object()
        published = []

        out = worker.forward_batch_generation(
            batch, on_publish=published.append, pp_proxy_tensors=proxy
        )

        worker._target_worker.forward_batch_generation.assert_called_once_with(
            batch,
            pp_proxy_tensors=proxy,
            capture_hidden_mode=CaptureHiddenMode.FULL,
        )
        self.assertIs(out, target_output)
        self.assertIs(out.new_seq_lens, batch.seq_lens)
        self.assertEqual(published, [batch.seq_lens])

    def test_draft_setup_is_skipped(self):
        worker = _earlier_stage_worker()
        self.assertIsNone(worker.alloc_memory_pool())
        self.assertIsNone(worker.init_attention_backends())
        self.assertIsNone(worker.init_cuda_graphs())
        self.assertEqual(worker.weight_update_runners(), [])
        self.assertEqual(
            worker.spec_v2_attn_backends,
            (worker._target_worker.model_runner.attn_backend,),
        )
        worker.prewarm_sampling()
        worker.model_runner.prewarm_sampling.assert_called_once_with()


class TestMlaOnlyDraftBackends(CustomTestCase):
    def _resolve(self, backend, algo_label):
        with (
            patch.object(
                draft_worker_common,
                "get_spec",
                return_value=SimpleNamespace(
                    speculative_draft_attention_backend=backend
                ),
            ),
            patch.object(
                draft_worker_common,
                "get_platform",
                return_value=SimpleNamespace(is_xpu=False),
            ),
        ):
            return draft_worker_common.resolve_draft_worker_attention_backend(
                algo_label=algo_label
            )

    def test_dflash_keeps_mla_only_backends(self):
        for backend in draft_worker_common.DFLASH_MLA_ONLY_DRAFT_BACKENDS:
            with self.subTest(backend=backend):
                self.assertEqual(self._resolve(backend, "DFLASH"), backend)

    def test_other_algorithms_fall_back(self):
        for algo_label in ("DSPARK", None):
            with self.subTest(algo_label=algo_label):
                self.assertEqual(self._resolve("cutedsl_mla", algo_label), "flashinfer")


if __name__ == "__main__":
    unittest.main()
