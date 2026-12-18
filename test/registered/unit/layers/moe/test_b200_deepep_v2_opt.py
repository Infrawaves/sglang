"""CPU-only tests for B200 DeepEP v2 SP-MoE decode budget and overlap knob."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups.moe_hook import validate_deepep_v2_dispatch_token_budget
from sglang.srt.configs import moe_model_registry
from sglang.srt.environ import envs
from sglang.srt.layers.moe.token_dispatcher import deepep_v2
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import reset_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _make_decode_args(
    *,
    architecture: str,
    tp_size: int = 16,
    attn_dp_size: int = 2,
    cuda_graph_max_bs: int = 128,
    max_running_requests: int = 384,
    dspark_block_size: int = 4,
):
    cg_config = SimpleNamespace(
        decode=SimpleNamespace(backend=Backend.FULL, max_bs=cuda_graph_max_bs)
    )
    hf_config = SimpleNamespace(architectures=[architecture])
    return SimpleNamespace(
        moe_a2a_backend="deepep_v2",
        disaggregation_mode="decode",
        tp_size=tp_size,
        attn_dp_size=attn_dp_size,
        dp_size=attn_dp_size,
        cuda_graph_config=cg_config,
        max_running_requests=max_running_requests,
        speculative_algorithm="DSPARK",
        speculative_dspark_block_size=dspark_block_size,
        speculative_num_draft_tokens=dspark_block_size + 1,
        speculative_adaptive=False,
        max_prefill_tokens=0,
        chunked_prefill_size=0,
        _model_config=SimpleNamespace(hf_config=hf_config),
        _resolved_overrides=[],
    )


class TestK3DeepEPv2DecodeBudget(CustomTestCase):
    def test_kimi_k3_divides_decode_budget_by_attn_tp_scatter_ranks(self):
        # B200 Decode TP16 / Attn-DP2 -> scatter_ranks=8.
        # CG128 * DSpark-4 (5 tokens/req) = 640 / 8 = 80 tokens/rank.
        for arch in ("KimiK3ForConditionalGeneration", "KimiK3LinearForCausalLM"):
            with self.subTest(arch=arch):
                args = _make_decode_args(
                    architecture=arch,
                    tp_size=16,
                    attn_dp_size=2,
                    cuda_graph_max_bs=128,
                    dspark_block_size=4,
                )
                with patch(
                    "sglang.srt.arg_groups.moe_hook.max_speculative_num_draft_tokens",
                    return_value=5,
                ):
                    with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(
                        79
                    ):
                        with self.assertRaisesRegex(
                            ValueError,
                            r"required=80, capacity=79 .*scatter_ranks=8",
                        ):
                            validate_deepep_v2_dispatch_token_budget(args)
                    with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(
                        80
                    ):
                        validate_deepep_v2_dispatch_token_budget(args)
                    with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(
                        128
                    ):
                        validate_deepep_v2_dispatch_token_budget(args)

    def test_kimi_k3_dspark7_cg128_fits_in_128_per_rank(self):
        # CG128 * DSpark-7 (8 tokens/req) = 1024 / 8 = 128 tokens/rank.
        args = _make_decode_args(
            architecture="KimiK3ForConditionalGeneration",
            tp_size=16,
            attn_dp_size=2,
            cuda_graph_max_bs=128,
            dspark_block_size=7,
        )
        with patch(
            "sglang.srt.arg_groups.moe_hook.max_speculative_num_draft_tokens",
            return_value=8,
        ):
            with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(127):
                with self.assertRaisesRegex(ValueError, r"required=128, capacity=127"):
                    validate_deepep_v2_dispatch_token_budget(args)
            with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(128):
                validate_deepep_v2_dispatch_token_budget(args)

    def test_kimi_k3_non_divisible_tokens_uses_ceiling(self):
        # 13 * 5 = 65; ceil(65 / 8) = 9.
        args = _make_decode_args(
            architecture="KimiK3ForConditionalGeneration",
            tp_size=16,
            attn_dp_size=2,
            cuda_graph_max_bs=13,
            dspark_block_size=4,
        )
        with patch(
            "sglang.srt.arg_groups.moe_hook.max_speculative_num_draft_tokens",
            return_value=5,
        ):
            with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(8):
                with self.assertRaisesRegex(ValueError, r"required=9, capacity=8"):
                    validate_deepep_v2_dispatch_token_budget(args)
            with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(9):
                validate_deepep_v2_dispatch_token_budget(args)

    def test_non_sp_moe_model_does_not_divide_decode_budget(self):
        args = _make_decode_args(
            architecture="DeepseekV3ForCausalLM",
            tp_size=16,
            attn_dp_size=2,
            cuda_graph_max_bs=128,
            dspark_block_size=4,
        )
        with patch(
            "sglang.srt.arg_groups.moe_hook.max_speculative_num_draft_tokens",
            return_value=5,
        ):
            with envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(128):
                with self.assertRaisesRegex(
                    ValueError, r"required=640, capacity=128 .*scatter_ranks=1"
                ):
                    validate_deepep_v2_dispatch_token_budget(args)

    def test_kimi_k3_linear_supported_in_registry(self):
        hf = SimpleNamespace(architectures=["KimiK3LinearForCausalLM"])
        self.assertTrue(moe_model_registry.model_supports_deepep_v2(hf))
        self.assertEqual(
            moe_model_registry.model_deepep_v2_decode_scatter_ranks(
                hf, SimpleNamespace(tp_size=16, attn_dp_size=2)
            ),
            8,
        )


class _FakeGroup:
    pass


class _FakeElasticBuffer:
    instances = []

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.num_bytes = 1 << 20
        type(self).instances.append(self)


class TestDeepEPv2PreferOverlapEnv(CustomTestCase):
    def setUp(self):
        reset_context()
        _FakeElasticBuffer.instances = []
        self._patches = [
            patch.object(deepep_v2, "use_deepep_v2", True),
            patch.object(deepep_v2, "ElasticBuffer", _FakeElasticBuffer, create=True),
            patch.object(deepep_v2.dist, "get_world_size", return_value=16),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        reset_context()
        for p in reversed(self._patches):
            p.stop()

    def test_prefer_overlap_with_compute_env_and_cache_key(self):
        group = _FakeGroup()
        with envs.SGLANG_DEEPEP_V2_PREFER_OVERLAP_WITH_COMPUTE.override(False):
            buf_off = deepep_v2.DeepEPv2Buffer.get_buffer(
                group, 3584, 8, 128, True, allow_hybrid_mode=True
            )
            self.assertFalse(buf_off.kwargs["prefer_overlap_with_compute"])

        with envs.SGLANG_DEEPEP_V2_PREFER_OVERLAP_WITH_COMPUTE.override(True):
            buf_on = deepep_v2.DeepEPv2Buffer.get_buffer(
                group, 3584, 8, 128, True, allow_hybrid_mode=True
            )
            self.assertTrue(buf_on.kwargs["prefer_overlap_with_compute"])
            self.assertIsNot(buf_off, buf_on)
            # Second call with same flag reuses cached buffer.
            buf_on_2 = deepep_v2.DeepEPv2Buffer.get_buffer(
                group, 3584, 8, 128, True, allow_hybrid_mode=True
            )
            self.assertIs(buf_on, buf_on_2)
            self.assertEqual(len(_FakeElasticBuffer.instances), 2)


if __name__ == "__main__":
    unittest.main()
