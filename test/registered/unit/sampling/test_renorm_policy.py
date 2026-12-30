"""Renorm policy and FlashInfer workspace requirements.

The fast kernels can leave TP ranks disagreeing in the last bits, and every
consumer (plain sampler, speculative verify) commits what it sampled from them
to per-rank state. The policy therefore turns deterministic on whenever the TP
group has more than one rank, whatever attention layout splits that group, and
under --enable-deterministic-inference; a single rank keeps the fast kernels.
"""

import unittest

from sglang.kernels.ops.sampling.renorm import _air_top_p_workspace_bytes
from sglang.srt.layers.sampling_renorm import renorm_deterministic
from sglang.srt.runtime_context import get_context, get_parallel, reset_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class TestRenormPolicy(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def test_single_rank_is_fast(self):
        with get_context().override_server_args(tp_size=1):
            self.assertFalse(renorm_deterministic())

    def test_multi_rank_is_deterministic(self):
        with get_context().override_server_args(tp_size=2):
            self.assertEqual(get_parallel().attn_tp_size, 2)
            self.assertTrue(renorm_deterministic())

    def test_follows_tp_size_not_attn_tp_size(self):
        # DP attention (and context parallelism, the same shape) leaves
        # attn_tp_size at 1 while the TP group still has ranks that must agree.
        with get_context().override_server_args(tp_size=2, attn_dp_size=2):
            self.assertEqual(get_parallel().attn_tp_size, 1)
            self.assertTrue(renorm_deterministic())

    def test_deterministic_inference_forces_on(self):
        with get_context().override_server_args(
            tp_size=1, enable_deterministic_inference=True
        ):
            self.assertTrue(renorm_deterministic())


class TestAirTopPWorkspace(CustomTestCase):
    def test_workspace_bytes(self):
        # Reference sizes from FlashInfer v0.7.2 sampling.py:top_p_renorm_probs.
        for capacity, vocab_size, fast, deterministic in (
            (1, 1, 18944, 27136),
            (3, 8223, 56576, 81152),
            (4, 8224, 83456, 116224),
            (5, 16415, 104448, 145408),
            (5, 16416, 114688, 155648),
            (20, 163840, 1154560, 1318400),
        ):
            for mode, expected in ((False, fast), (True, deterministic)):
                with self.subTest(
                    capacity=capacity, vocab_size=vocab_size, deterministic=mode
                ):
                    self.assertEqual(
                        _air_top_p_workspace_bytes(
                            capacity=capacity, vocab_size=vocab_size, deterministic=mode
                        ),
                        expected,
                    )


if __name__ == "__main__":
    unittest.main()
