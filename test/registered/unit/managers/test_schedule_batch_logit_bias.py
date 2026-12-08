"""ScheduleBatch.filter_batch drops the dense logit_bias with its last biased request.

Before the release, the zero rows stayed on the running batch for as long as it
was nonempty, and every merge and filter reallocated them at the current batch
size. CPU-only.
"""

import types
import unittest
from unittest.mock import MagicMock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.schedule_batch import ScheduleBatch  # noqa: E402
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode  # noqa: E402
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo  # noqa: E402
from sglang.srt.sampling.sampling_params import TOP_K_ALL  # noqa: E402
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

VOCAB_SIZE = 32


def _make_req(rid, logit_bias=None):
    return types.SimpleNamespace(
        rid=rid,
        sampling_params=types.SimpleNamespace(logit_bias=logit_bias),
        return_logprob=False,
        grammar=None,
        return_hidden_states_mode=CaptureHiddenMode.NULL,
    )


def _make_batch(reqs, logit_bias):
    bs = len(reqs)
    batch = ScheduleBatch(
        reqs=reqs,
        model_config=types.SimpleNamespace(is_encoder_decoder=False),
        spec_algorithm=SpeculativeAlgorithm.NONE,
        device="cpu",
        req_pool_indices=torch.arange(bs, dtype=torch.int64),
        req_pool_indices_cpu=torch.arange(bs, dtype=torch.int64),
        seq_lens=torch.ones(bs, dtype=torch.int64),
        orig_seq_lens=torch.ones(bs, dtype=torch.int64),
    )
    batch.sampling_info = SamplingBatchInfo(
        temperatures=torch.ones(bs, 1),
        top_ps=torch.ones(bs),
        top_ks=torch.full((bs,), TOP_K_ALL, dtype=torch.int32),
        min_ps=torch.zeros(bs),
        is_all_greedy=False,
        is_any_greedy=False,
        need_top_p_sampling=False,
        need_top_k_sampling=False,
        need_min_p_sampling=False,
        vocab_size=VOCAB_SIZE,
        device="cpu",
        penalizer_orchestrator=MagicMock(is_required=False),
        logit_bias=logit_bias,
    )
    return batch


class TestFilterBatchLogitBias(CustomTestCase):
    def _batch_with_one_biased_request(self):
        reqs = [_make_req("biased", {"5": -100.0}), _make_req("a"), _make_req("b")]
        logit_bias = torch.zeros(3, VOCAB_SIZE)
        logit_bias[0, 5] = -100.0
        return _make_batch(reqs, logit_bias)

    def test_drops_logit_bias_when_the_last_biased_request_leaves(self):
        batch = self._batch_with_one_biased_request()
        batch.filter_batch(keep_indices=[1, 2])
        self.assertEqual([r.rid for r in batch.reqs], ["a", "b"])
        self.assertIsNone(batch.sampling_info.logit_bias)

    def test_keeps_logit_bias_rows_while_a_biased_request_remains(self):
        batch = self._batch_with_one_biased_request()
        batch.filter_batch(keep_indices=[0, 2])
        expected = torch.zeros(2, VOCAB_SIZE)
        expected[0, 5] = -100.0
        self.assertTrue(torch.equal(batch.sampling_info.logit_bias, expected))


if __name__ == "__main__":
    unittest.main()
