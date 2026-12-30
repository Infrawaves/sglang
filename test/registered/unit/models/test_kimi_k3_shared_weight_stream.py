"""Shared-expert weight streaming must stage exactly the TP1 shared MLP weights."""

import types
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.srt.layers.communication.k3_shared_weight_stream import (
    WEIGHT_STREAM_AUTO,
    WEIGHT_STREAM_OFF,
    WEIGHT_STREAM_ON,
    SharedWeightStream,
    slot_copy_plan,
    weight_stream_policy,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _rank_pool(gate_ups, downs, rank, world):
    """Rank r's weight-stream pool: per layer its MergedColumnParallel gate_up
    shard [gate_r; up_r], then its pre-transposed RowParallel down shard
    (shard, hidden)."""
    parts = []
    for gate_up, down in zip(gate_ups, downs):
        full = down.shape[1]
        cols = slice(rank * full // world, (rank + 1) * full // world)
        parts += [
            gate_up[:full][cols],
            gate_up[full:][cols],
            down[:, cols].t().contiguous(),
        ]
    return torch.cat([p.reshape(-1) for p in parts])


class TestSharedWeightStreamPlan(CustomTestCase):
    def test_staging_matches_tp1_weights(self):
        # 1D contiguous pull copies of every rank's shards must rebuild the TP1
        # gate_up ([gate; up] rows) and down_T (transposed, (full, hidden)) of
        # the requested slot, on every destination rank.
        hidden, full, layers = 8, 12, 3
        for world in (2, 4):
            gate_ups = [torch.randn(2 * full, hidden) for _ in range(layers)]
            downs = [torch.randn(hidden, full) for _ in range(layers)]
            pools = [_rank_pool(gate_ups, downs, r, world) for r in range(world)]
            for slot in range(layers):
                for rank in range(world):
                    with self.subTest(world=world, slot=slot, rank=rank):
                        staging = {
                            "gate_up": torch.full((2 * full, hidden), float("nan")),
                            "down": torch.full((full, hidden), float("nan")),
                        }
                        plan = slot_copy_plan(
                            slot=slot,
                            rank=rank,
                            world_size=world,
                            shard=full // world,
                            hidden=hidden,
                        )
                        # Three 1D copies per rank: gate_r, up_r, down_r^T.
                        self.assertEqual(len(plan), 3 * world)
                        for op in plan:
                            dst = staging[op.dst].view(-1)
                            d = op.dst_offset
                            s = op.src_offset
                            dst[d : d + op.count] = pools[op.src_rank][s : s + op.count]
                        torch.testing.assert_close(staging["gate_up"], gate_ups[slot])
                        torch.testing.assert_close(staging["down"], downs[slot].t())

    def test_local_copies_last(self):
        # Peers are queued before the local rank's 3 copies.
        for world in (2, 4, 8):
            for rank in range(world):
                with self.subTest(world=world, rank=rank):
                    plan = slot_copy_plan(
                        slot=0, rank=rank, world_size=world, shard=2, hidden=4
                    )
                    sources = [op.src_rank for op in plan]
                    self.assertEqual(sources[-3:], [rank, rank, rank])
                    self.assertNotIn(rank, sources[:-3])


class TestWeightStreamPolicy(CustomTestCase):
    def test_prefill_pulls_weights_decode_pulls_activations(self):
        cases = {
            # (disaggregation_mode, env): policy
            ("prefill", None): WEIGHT_STREAM_AUTO,
            ("prefill", True): WEIGHT_STREAM_ON,
            ("prefill", False): WEIGHT_STREAM_OFF,
            ("decode", None): WEIGHT_STREAM_OFF,
            ("decode", True): WEIGHT_STREAM_OFF,
            ("decode", False): WEIGHT_STREAM_OFF,
            ("null", None): WEIGHT_STREAM_OFF,
            ("null", True): WEIGHT_STREAM_ON,
        }
        for (mode, env), want in cases.items():
            with self.subTest(mode=mode, env=env):
                self.assertEqual(
                    weight_stream_policy(disaggregation_mode=mode, env_value=env),
                    want,
                )


class TestSharedWeightStreamForward(CustomTestCase):
    def _make_stream_and_mlp(self, hidden: int, full: int, *, with_bias: bool):
        gate_up_w = torch.randn(2 * full, hidden, dtype=torch.float32)
        down_w = torch.randn(hidden, full, dtype=torch.float32)
        down_t = down_w.t().contiguous()
        bias = torch.randn(hidden, dtype=torch.float32) if with_bias else None

        stream = SharedWeightStream.__new__(SharedWeightStream)
        stream._gate_up = types.SimpleNamespace(weight=gate_up_w)
        stream._down = types.SimpleNamespace(weight=down_t)

        def act_fn(x):
            g, u = x.chunk(2, dim=-1)
            return F.silu(g) * u

        quant_method = types.SimpleNamespace(
            apply=lambda layer, x: F.linear(x, layer.weight)
        )
        mlp = types.SimpleNamespace(
            gate_up_proj=types.SimpleNamespace(quant_method=quant_method),
            act_fn=act_fn,
            down_proj=types.SimpleNamespace(weight=down_t.t(), bias=bias),
        )
        return stream, mlp, gate_up_w, down_w, bias

    def test_forward_2d_and_3d_with_and_without_bias(self):
        hidden, full = 8, 12
        for with_bias in (False, True):
            stream, mlp, gate_up_w, down_w, bias = self._make_stream_and_mlp(
                hidden, full, with_bias=with_bias
            )
            for shape in ((5, hidden), (2, 4, hidden)):
                with self.subTest(with_bias=with_bias, shape=shape):
                    x = torch.randn(*shape, dtype=torch.float32)
                    got = stream.forward(mlp, x)
                    ref_act = mlp.act_fn(F.linear(x, gate_up_w))
                    ref = F.linear(ref_act, down_w, bias)
                    self.assertEqual(got.shape, ref.shape)
                    torch.testing.assert_close(got, ref)

    def test_strided_down_skips_contiguous_only_kernels(self):
        from sglang.srt.layers.quantization import unquant

        x = torch.randn(4, 12, dtype=torch.bfloat16)
        weight = torch.randn(12, 8, dtype=x.dtype).t()
        expected = F.linear(x, weight.contiguous())
        with (
            patch.object(unquant, "_enable_bf16_splitk_gemm", True),
            patch.object(unquant, "use_bf16_splitk_gemm", return_value=True) as splitk,
            patch.object(unquant, "_use_cutedsl_bf16_gemm", return_value=True) as tgv,
        ):
            actual = unquant._bf16_gemm_dispatch_impl(x, weight, None)
        splitk.assert_not_called()
        tgv.assert_not_called()
        torch.testing.assert_close(actual, expected)

    def test_noncontiguous_down_t_fallback_matches_linear(self):
        # Below min_rows, SharedWeightStream binds down_proj.weight.data to the
        # non-contiguous transpose view down_t.t(); F.linear fallback must match
        # the contiguous reference weight with and without bias.
        hidden, full = 8, 12
        for with_bias in (False, True):
            _, mlp, _, down_w, bias = self._make_stream_and_mlp(
                hidden, full, with_bias=with_bias
            )
            down_view = mlp.down_proj.weight
            self.assertFalse(down_view.is_contiguous())
            self.assertEqual(tuple(down_view.shape), (hidden, full))
            for shape in ((3, full), (2, 3, full)):
                with self.subTest(with_bias=with_bias, shape=shape):
                    act = torch.randn(*shape, dtype=torch.float32)
                    got = F.linear(act, down_view, bias)
                    ref = F.linear(act, down_w, bias)
                    torch.testing.assert_close(got, ref)


if __name__ == "__main__":
    unittest.main()
