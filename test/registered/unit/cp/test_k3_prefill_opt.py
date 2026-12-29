"""CPU checks for the opt-in Kimi-K3 prefill-CP paths."""

import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.layers import radix_linear_attention
from sglang.srt.layers.attention import mqa_logits_utils
from sglang.srt.layers.attention.linear import (
    kda_cp_fast,
    kda_flashinfer_prefill_graph,
    kda_prefill_graph,
)
from sglang.srt.layers.communication.k3_shared_weight_stream import fp8_slot_copy_plan
from sglang.srt.layers.cp.tail_gather import plan_tail_rows
from sglang.srt.models.kimi_k3_expert_placement import ExpertPlacement
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

GIB = 1 << 30


class TestTailRows(CustomTestCase):
    def test_matches_brute_force(self):
        """Every kept row is found on its owner's shard and in the gathered rows."""
        rng = random.Random(0)
        for _ in range(200):
            size, span = rng.choice([1, 2, 4, 8]), rng.randint(1, 20)
            reqs = [
                (rng.randint(0, 40), rng.randint(1, 60))
                for _ in range(rng.randint(1, 5))
            ]
            # shard[r]: sequence rows of rank r, in the order it computes them.
            shard, kept, row = [[] for _ in range(size)], [], 0
            for prefix, extend in reqs:
                for i in range(extend):
                    shard[(prefix + i) % size].append(row)
                    if i >= extend - span:
                        kept.append(row)
                    row += 1
            plans = [
                plan_tail_rows(
                    [p for p, _ in reqs],
                    [e for _, e in reqs],
                    span=span,
                    rank=rank,
                    size=size,
                )
                for rank in range(size)
            ]
            gathered = np.full(size * plans[0].stride, -1)
            for rank, plan in enumerate(plans):
                sent = np.asarray(shard[rank], dtype=np.int64)[plan.local]
                gathered[rank * plan.stride :][: len(sent)] = sent
            for plan in plans:
                self.assertEqual(plan.rows.tolist(), kept)
                self.assertEqual(gathered[plan.gathered].tolist(), kept)


class TestSharedExpertFp8Slots(CustomTestCase):
    def test_assembles_the_full_weight(self):
        """The copies of all ranks' slots give the TP1 weight and scale layouts."""
        hidden, shard, size, slots = 256, 128, 4, 2
        full, groups = shard * size, hidden // 128
        rng = np.random.default_rng(0)

        def draw(shape, dtype):
            return rng.integers(0, 256, (*shape, np.dtype(dtype).itemsize)).astype(
                np.uint8
            )

        def layer():
            return {
                "gate_up": draw((2, size, shard, hidden), np.uint8),
                "down": draw((hidden, size, shard), np.uint8),
                "gate_up_scale": draw((groups, 2, size, shard), np.int32),
                "down_scale": draw((size, shard // 128, hidden), np.int32),
            }

        layers = [layer() for _ in range(slots)]
        pools = [
            np.concatenate(
                [
                    part.ravel()
                    for x in layers
                    for part in (
                        x["gate_up"][:, r],
                        x["down"][:, r],
                        x["gate_up_scale"][:, :, r],
                        x["down_scale"][r],
                    )
                ]
            )
            for r in range(size)
        ]
        self.assertEqual(layers[0]["down"].size, hidden * full)
        for slot, want in enumerate(layers):
            staging = {k: np.zeros(v.size, dtype=np.uint8) for k, v in want.items()}
            for op in fp8_slot_copy_plan(
                slot=slot, rank=1, world_size=size, shard=shard, hidden=hidden
            ):
                for i in range(op.height):
                    src = op.src_offset + i * op.src_pitch
                    dst = op.dst_offset + i * op.dst_pitch
                    staging[op.dst][dst : dst + op.width] = pools[op.src_rank][
                        src : src + op.width
                    ]
            for name, value in want.items():
                np.testing.assert_array_equal(staging[name], value.ravel(), name)


class TestExpertPlacement(CustomTestCase):
    def test_router_row_and_expert_move_together(self):
        order = [[2, 0, 1]]
        placement = ExpertPlacement(order, 3)
        gate = torch.arange(3.0)[:, None]
        _, moved = placement.apply("model.layers.0.block_sparse_moe.gate.weight", gate)
        for expert in range(3):
            name, _ = placement.apply(
                f"model.layers.0.block_sparse_moe.experts.{expert}.w1.weight", gate
            )
            slot = int(name.split("experts.")[1].split(".")[0])
            self.assertEqual(moved[slot].item(), expert)


class TestMqaLogitsBudget(CustomTestCase):
    def _budget(self, free_gib):
        with (
            envs.SGLANG_DSA_MQA_LOGITS_BUDGET_MB.override(2400),
            envs.SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION.override(0.025),
            patch.object(
                torch.cuda, "mem_get_info", lambda _: (int(free_gib * GIB), 280 * GIB)
            ),
        ):
            return mqa_logits_utils.mqa_logits_budget_bytes(
                device_index=0, allow_sync=True
            )

    def test_fixed_budget_yields_to_free_memory(self):
        self.assertEqual(self._budget(17), 2400 << 20)
        self.assertEqual(self._budget(3), 2 * GIB)
        # Never below what the fraction alone would give.
        self.assertEqual(self._budget(1), int(GIB * 0.025))


class TestKdaPrefillGraph(CustomTestCase):
    def test_eager_extend_has_no_sequence_limit(self):
        parallel = SimpleNamespace(attn_cp_size=8)
        for disabled, want in ((False, 32), (True, 100)):
            with (
                self.subTest(disabled=disabled),
                envs.SGLANG_KDA_PREFILL_GRAPH_LARGE_BUCKET_MAX_SEQS.override(32),
                envs.SGLANG_DISABLE_KDA_PREFILL_GRAPH_EXTEND.override(disabled),
                patch.object(kda_prefill_graph, "get_parallel", lambda: parallel),
            ):
                self.assertEqual(kda_prefill_graph.bucket_max_seqs(8192, 100), want)

    def test_offsets_are_shared_only_if_the_plan_keeps_them_alike(self):
        offsets = torch.zeros(5, dtype=torch.int64)
        share = kda_flashinfer_prefill_graph._share_offsets
        alike = SimpleNamespace(_impl=SimpleNamespace(cu_seqlens_buf=offsets.clone()))
        self.assertTrue(share(alike, offsets))
        self.assertIs(alike._impl.cu_seqlens_buf, offsets)
        for impl in (
            SimpleNamespace(),
            SimpleNamespace(cu_seqlens_buf=offsets.int()),
            SimpleNamespace(cu_seqlens_buf=offsets[:4]),
        ):
            before = dict(vars(impl))
            self.assertFalse(share(SimpleNamespace(_impl=impl), offsets))
            self.assertEqual(list(vars(impl)), list(before))


class TestKdaCpFast(CustomTestCase):
    def test_rank_major_needs_an_index_over_every_gathered_row(self):
        fast = object.__new__(kda_cp_fast.KdaCpFast)
        fast.fp8, fast.size = True, 8
        with (
            envs.SGLANG_K3_KDA_CP_ROWS_CONV.override(True),
            patch.object(
                radix_linear_attention, "linear_extend_reads_row_index", lambda: True
            ),
        ):
            # An 8200-row bucket is gathered as 8 * 1032 padded rows.
            for bucket, rows, want in ((8192, 1024, True), (8200, 1032, False)):
                metadata = SimpleNamespace(graph_gather_index=torch.empty(bucket))
                self.assertIs(fast._rank_major(metadata, rows), want)

    def test_second_post_load_keeps_the_converted_weight(self):
        """The loader and load_weights both run post_load_weights."""

        def quant(x):
            return x.to(torch.float8_e4m3fn), torch.zeros(1, dtype=torch.int32)

        linear = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        with patch.object(kda_cp_fast, "quant_mxfp8", quant):
            kda_cp_fast.quantize_linears(linear)
            weight = linear.weight.data
            kda_cp_fast.quantize_linears(linear)
        self.assertEqual(linear.weight.data.data_ptr(), weight.data_ptr())
        self.assertIsNotNone(linear._derived_weight_cache_error)
        self.assertIsNotNone(linear._weight_export_error)


if __name__ == "__main__":
    unittest.main()
