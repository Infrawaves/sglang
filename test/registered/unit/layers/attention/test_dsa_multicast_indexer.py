"""CPU coverage for prefill multicast planning, query slicing and replay."""

import contextlib
import random
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import dsa_prefill_cuda_graph as graph
from sglang.srt.layers.attention.dsa import multicast_indexer as mc
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import (
    DSAIndexerMetadata,
    RaggedPrefillLayout,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestMulticastPrefill(unittest.TestCase):
    def setUp(self):
        self.enterContext(envs.SGLANG_ENABLE_DSA_CANONICAL_TOPK.override(True))
        self.enterContext(envs.SGLANG_DSA_FUSE_TOPK.override(True))
        self.enterContext(envs.SGLANG_OPT_USE_TOPK_V2.override(True))
        self.tp = SimpleNamespace(
            rank_in_group=3, world_size=8, pynccl_comm=SimpleNamespace(available=True)
        )
        self.parallel = SimpleNamespace(
            dcp_enabled=True, dcp_size=8, attn_dcp_size=8, attn_tp_group=self.tp
        )
        self.indexer = SimpleNamespace(
            tp_split_min_rows=1024,
            num_init_tokens=0,
            num_local_tokens=0,
            _with_real_sm_count=contextlib.nullcontext,
            softmax_scale=128**-0.5,
            scale_fmt="ue8m0",
        )
        self.gemm = mock.Mock()
        self.enterContext(envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(False))
        self.gemm.get_num_sms.return_value = 147
        self.enterContext(mock.patch.dict(sys.modules, {"deep_gemm": self.gemm}))
        self.workspace = mock.Mock()
        self.enterContext(
            mock.patch.multiple(
                mc,
                dsa_shards_index_k=lambda: True,
                is_cp_active=lambda batch: False,
                get_parallel=lambda: self.parallel,
                get_workspace=self.workspace,
                resolve_fp8_mqa_logits_fn=lambda: self.gemm.fp8_mqa_logits,
            )
        )
        self.capture = self.enterContext(
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            )
        )
        self.batch_for(100000, 9888)

    def batch_for(self, width, rows):
        lengths = torch.tensor([width], dtype=torch.int32)
        self.batch = SimpleNamespace(
            batch_size=1,
            forward_mode=ForwardMode.EXTEND,
            attn_cp_metadata=None,
            seq_lens=lengths,
            seq_lens_cpu=lengths,
            extend_seq_lens_cpu=[rows],
        )
        offsets = torch.zeros(rows, dtype=torch.int32)
        visible = torch.arange(width - rows + 1, width + 1, dtype=torch.int32)
        layout = RaggedPrefillLayout((offsets, visible), offsets, visible, lengths)
        attn = SimpleNamespace(
            ragged_prefill_layout=layout,
            indexer_k_start_end=layout.bounds,
            topk_indices_offset=offsets,
            dsa_seqlens_expanded=visible,
            cache_seqlens_int32=lengths,
            pooled_index_kpool=1,
            kpool_extend_plan=None,
            indexer_seq_lens=lengths,
            indexer_seq_lens_cpu=lengths,
            dsa_extend_seq_lens_list=self.batch.extend_seq_lens_cpu,
            indexer_logical_page_table=torch.zeros(1, 200, dtype=torch.int32),
        )
        self.metadata = DSAIndexerMetadata(attn, TopkTransformMethod.RAGGED)
        self.rows = rows

    def plan(self):
        return mc.prepare_multicast(
            self.indexer, self.batch, self.metadata, self.rows, torch.device("cpu")
        )

    def test_bounds_match_original_split(self):
        rng = random.Random(888)
        for _ in range(60):
            extends = [rng.randrange(50) for _ in range(10)] + [0, 8]
            lengths = [rng.randint(1, 8192) + q for q in extends]
            self.assertEqual(
                mc._query_bounds(lengths, extends),
                Indexer._indexer_tp_split_bounds(
                    torch.tensor(lengths), extends, sum(extends), 8
                ),
            )

    def test_reject_before_collectives(self):
        attn = self.metadata.attn_metadata
        for obj, field, value in (
            (self.batch, "forward_mode", ForwardMode.DECODE),
            (self.batch, "attn_cp_metadata", object()),
            (self.parallel, "attn_dcp_size", 4),
            (self.tp.pynccl_comm, "available", False),
            (attn, "topk_indices_offset", attn.topk_indices_offset.clone()),
            (attn, "cache_seqlens_int32", attn.cache_seqlens_int32.clone()),
            (attn, "pooled_index_kpool", 2),
            (attn, "kpool_extend_plan", object()),
            (self, "rows", self.rows - 1),
            (self.capture, "return_value", True),
        ):
            with self.subTest(field=field), mock.patch.object(obj, field, value):
                self.assertIsNone(self.plan())
        with envs.SGLANG_ENABLE_DSA_CANONICAL_TOPK.override(False):
            self.assertIsNone(self.plan())
        self.batch_for(200000, 8192)
        self.assertIsNone(self.plan())
        self.workspace.assert_not_called()

    def test_local_quantization_global_offsets_and_padded_output(self):
        plan = self.plan()
        self.assertEqual((plan.start, plan.end), (3830, 5072))
        rows = torch.arange(self.rows)
        query = rows[:, None, None].to(torch.bfloat16)
        gate = rows[:, None].to(torch.bfloat16)
        output = torch.full((self.rows + 8, 2048), -77, dtype=torch.int32)
        seen = []

        def quant(q, g, *args):
            self.assertTrue(torch.equal(q, query[plan.start : plan.end]))
            self.assertTrue(torch.equal(g, gate[plan.start : plan.end]))
            return q, g.unsqueeze(-1)

        def score(q, kv, g, ks, ke, **kwargs):
            ids = ke - 90113
            self.assertTrue(torch.equal(q, query[ids.long()]))
            self.assertTrue(torch.equal(g, gate[ids.long()]))
            return ids

        def transform(
            ids, visible, *, out_offsets, out_indices, row_starts, deterministic
        ):
            self.assertTrue(deterministic)
            self.assertTrue(torch.equal(visible, ids + 90113))
            seen.extend(ids.tolist())
            out_indices.copy_(ids[:, None])

        def collect(local, start, dst, width):
            self.assertEqual((start, len(dst), width), (plan.start, self.rows, 100000))
            self.assertTrue(torch.equal(local[:, 0], rows[plan.start : plan.end]))
            dst.fill_(0)

        plan.workspace.collect_topk.side_effect = collect
        self.gemm.fp8_fp4_mqa_logits.side_effect = score
        with (
            mock.patch.object(
                mc.MulticastPlan,
                "_gather_keys",
                return_value=(torch.zeros((1, 128), dtype=torch.uint8), torch.zeros(1)),
            ),
            mock.patch.object(mc, "indexer_q_quant_head_gate", side_effect=quant),
            mock.patch.object(mc, "topk_transform_ragged_v2", side_effect=transform),
            mock.patch.object(mc, "mqa_logits_should_chunk") as chunk,
            mock.patch.object(
                torch.cuda,
                "current_stream",
                return_value=SimpleNamespace(cuda_stream=12),
            ),
        ):
            for layer, split in enumerate((False, False, True)):
                chunk.return_value = split, 400000 * 511
                seen.clear()
                self.assertIs(
                    plan.run(self.indexer, layer, None, query, gate, output), output
                )
                self.assertEqual(seen, list(range(plan.start, plan.end)))
                self.assertTrue(torch.all(output[self.rows :] == -77))

        # Two layers in one batch share one schedule. The three
        # chunks have their own schedules and do not replace the cached one.
        self.assertEqual(self.gemm.get_mqa_logits_metadata.call_count, 4)
        self.assertEqual(len(plan.layout.schedules), 1)
        self.batch_for(100000, 9888)
        self.assertFalse(self.plan().layout.schedules)

    def test_visible_rows_and_jit_fallback(self):
        from sglang.kernels.ops.attention.dsa import prefill_multicast

        self.batch_for(2048, 17)
        lengths = self.metadata.get_seqlens_expanded()
        mc._visible_kernel.cache_clear()
        self.addCleanup(mc._visible_kernel.cache_clear)
        with mock.patch.object(
            prefill_multicast, "get_module", side_effect=RuntimeError
        ) as build:
            for _ in range(2):
                self.assertIsNone(mc.visible_topk(self.batch, self.metadata, lengths))
            build.assert_called_once()
        self.workspace.assert_not_called()

    def test_graph_only_uses_live_eager_breaks(self):
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
            breakable_cuda_graph as bcg,
        )
        from sglang.srt.model_executor.runner_utils import capture_mode

        stream = object()
        with (
            mock.patch.object(graph, "is_in_breakable_cuda_graph", return_value=True),
            mock.patch.object(
                graph, "is_in_tc_piecewise_cuda_graph", return_value=False
            ),
            mock.patch.object(bcg, "_current_stream_var") as current,
            mock.patch.object(bcg, "_current_capture_var") as capture,
            mock.patch.object(
                bcg, "_is_stream_capturing", return_value=False
            ) as active,
            mock.patch.object(torch.cuda, "current_stream", return_value=stream),
            mock.patch.object(capture_mode, "is_capture_mode", False),
        ):
            current.get.return_value = stream
            capture.get.return_value = None
            self.assertTrue(graph._in_eager_replay_segment())
            capture.get.return_value = object()
            self.assertFalse(graph._in_eager_replay_segment())
            capture.get.return_value = None
            active.return_value = True
            self.assertFalse(graph._in_eager_replay_segment())


if __name__ == "__main__":
    unittest.main()
