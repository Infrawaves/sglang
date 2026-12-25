"""K3.1 ShardQ CPU tests. Exercise the indexer, mocking CUDA kernels and TP."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention.dsa import dsa_indexer as dsa
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _IndexedQuery:
    """Expose a device index for the logits budget without allocating on CUDA."""

    device = torch.device("cpu:0")

    def __init__(self, rows):
        self.rows = rows
        self.shape = rows.shape

    def __getitem__(self, item):
        return self.rows[item]


class _Indexer:
    # Bind the production methods without constructing GPU-resident projections.
    _prefill_shard_q_plan = dsa.Indexer._prefill_shard_q_plan
    _indexer_tp_split = dsa.Indexer._indexer_tp_split
    _indexer_tp_split_bounds = staticmethod(dsa.Indexer._indexer_tp_split_bounds)
    _get_topk_ragged = dsa.Indexer._get_topk_ragged
    _project_head_gates = dsa.Indexer._project_head_gates
    _fused_q_quant = dsa.Indexer._fused_q_quant
    forward_cuda = dsa.Indexer.forward_cuda

    _MQA_LOGITS_BYTES_PER_ELEM = dsa.Indexer._MQA_LOGITS_BYTES_PER_ELEM
    _with_real_sm_count = staticmethod(contextlib.nullcontext)
    _pad_heads_for_deep_gemm = staticmethod(lambda q, w: (q, w, q.shape[1]))
    use_prefill_shard_q = True
    use_prefill_multicast = False
    use_prefill_fast_index_k = False
    dsa_enable_prefill_cp = False
    use_gfx950_fused_indexer = False
    use_dsa_indexer_fusion = False
    skip_rope = bf16_head_gate = True
    alt_stream = _wk_gate_weight = None
    _aiter_fused_fp8_active = staticmethod(lambda _: False)
    index_topk = 2
    scale_fmt = "ue8m0"
    softmax_scale = 128**-0.5
    tp_split_min_rows = 8  # smaller fixtures for multi-chunk tests


class TestK31PrefillShardQ(unittest.TestCase):
    def setUp(self):
        self.ix = _Indexer()
        self.ix.wq_b = SimpleNamespace(set_lora=False)
        self.ix.weights_proj = SimpleNamespace(
            weight=torch.eye(2, dtype=torch.bfloat16)
        )
        self.group = SimpleNamespace(
            rank_in_group=1, world_size=3, pynccl_comm=SimpleNamespace(available=True)
        )
        self.meta = mock.Mock()
        self.fb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            attn_cp_metadata=None,
            seq_lens_cpu=torch.tensor([38, 71]),
            extend_seq_lens_cpu=[9, 10],
        )
        self.fb.seq_lens = self.fb.seq_lens_cpu
        self.rows = torch.arange(19, dtype=torch.int32)
        self.x = torch.stack((self.rows + 1, self.rows + 31), 1).to(torch.bfloat16)
        self.q = self.x + 3
        self.ks = self.rows + 50
        self.ke = self.rows * 2 + 120
        self.meta.get_indexer_kvcache_range.return_value = (self.ks, self.ke)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(
            mock.patch.multiple(
                dsa,
                _is_cuda=True,
                _is_npu=False,
                _is_hip=False,
                _is_xpu=False,
                _is_fp8_fnuz=False,
                _use_aiter=False,
                get_parallel=lambda: SimpleNamespace(attn_tp_group=self.group),
                is_cp_active=lambda fb: False,
                get_is_capture_mode=lambda: False,
                print_info_once=mock.Mock(),
            )
        )
        self.capture = stack.enter_context(
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            )
        )

    def plan(self):
        return self.ix._prefill_shard_q_plan(self.x, self.q, self.fb, self.meta)

    def test_cost_balanced_split_with_cached_prefix(self):
        # Each new row attends to the prefix and the preceding query rows.
        self.group.world_size = 8
        self.fb.seq_lens_cpu = torch.tensor([100000])
        self.fb.extend_seq_lens_cpu = [9888]
        self.q = self.x = torch.empty((9888, 2), dtype=torch.bfloat16)
        self.meta.get_indexer_kvcache_range.return_value = (self.x[:, 0], self.x[:, 1])
        cuts = [0, 1294, 2570, 3830, 5072, 6298, 7509, 8706, 9888]
        for rank in range(8):
            self.group.rank_in_group = rank
            group, lo, hi, sizes = self.plan()
            self.assertIs(group, self.group)
            self.assertEqual([lo, hi], cuts[rank : rank + 2])
            self.assertEqual(sizes, [b - a for a, b in zip(cuts, cuts[1:])])

    def test_ineligible_batches(self):
        self.assertIsNotNone(self.plan())
        for obj, field, value in (
            (self.group, "world_size", 1),
            (self.group, "pynccl_comm", None),
            (self.group.pynccl_comm, "available", False),
            (self.ix, "dsa_enable_prefill_cp", True),
            (self.ix, "tp_split_min_rows", None),
            (self.ix, "tp_split_min_rows", 20),
            (self.ix.wq_b, "set_lora", True),
            (self.fb, "forward_mode", ForwardMode.DECODE),
            (self.fb, "forward_mode", ForwardMode.MIXED),
            (self.fb, "forward_mode", ForwardMode.DLLM_EXTEND),
            (self.fb, "forward_mode", ForwardMode.TARGET_VERIFY),
            (self.fb, "forward_mode", ForwardMode.DRAFT_EXTEND_V2),
            (self.fb, "attn_cp_metadata", object()),
            (self.fb, "seq_lens_cpu", None),
            (self.fb, "extend_seq_lens_cpu", None),
            (self.fb, "extend_seq_lens_cpu", [9, 9]),
            (self, "q", self.q[:-1]),
            (self, "q", self.q.float()),
            (self, "x", self.x.unsqueeze(1)),
            (self, "x", (self.x,)),
        ):
            with (
                self.subTest(field=field, value=value),
                mock.patch.object(obj, field, value),
            ):
                self.assertIsNone(self.plan())
        for bounds in ((self.ks[:-1], self.ke), (self.ks, self.ke[:-1])):
            self.meta.get_indexer_kvcache_range.return_value = bounds
            self.assertIsNone(self.plan())

    def test_capture_falls_back(self):
        with mock.patch.object(dsa, "get_is_capture_mode", return_value=True):
            self.assertIsNone(self.plan())
        self.capture.return_value = True
        self.assertIsNone(self.plan())
        self.meta.get_indexer_kvcache_range.assert_not_called()

    def test_graph_dispatch_never_plans_shard_q(self):
        self.ix._prefill_shard_q_plan = mock.Mock(side_effect=AssertionError)
        for breakable in (False, True):
            dispatch = mock.Mock()
            with mock.patch.multiple(
                dsa,
                get_attn_backend=mock.Mock(side_effect=AssertionError),
                _is_in_piecewise_or_breakable_cuda_graph=lambda: True,
                is_graph_dsa_split_op_surface=lambda fb: True,
                is_in_breakable_cuda_graph=lambda: breakable,
                bcg_dsa_indexer_prefill_split=dispatch if breakable else None,
                pcg_dsa_indexer_prefill_split=None if breakable else dispatch,
                _broadcast_indexer_topk_from_rank0=lambda result: result,
                maybe_capture_indexer_topk=lambda layer, result: result,
            ):
                result = self.ix.forward_cuda(self.x, self.q, self.rows, self.fb, 3)
            dispatch.assert_called_once()
            self.assertIs(dispatch.call_args.kwargs["q_lora"], self.q)
            self.assertIs(dispatch.call_args.kwargs["topk_result"], result)
            self.assertEqual(tuple(result.shape), (19, self.ix.index_topk))
        self.ix._prefill_shard_q_plan.assert_not_called()

    def test_forward_projects_local_queries_but_full_keys_and_gates(self):
        plan = self.plan()
        _, lo, hi, _ = plan
        self.assertGreater(lo, 0)
        self.ix._should_skip_logits_computation = mock.Mock(return_value=False)
        self.ix._get_q_k_bf16 = mock.Mock(return_value=(self.q[lo:hi], self.x, None))
        self.ix._store_index_k_cache = mock.Mock()
        self.ix._get_topk_ragged = mock.Mock(return_value=self.rows)
        backend = mock.Mock()
        backend.get_indexer_metadata.return_value = self.meta
        quant = mock.Mock(return_value=(self.q[lo:hi], self.x[lo:hi]))
        with (
            mock.patch.multiple(
                dsa,
                get_attn_backend=lambda: backend,
                _is_in_piecewise_or_breakable_cuda_graph=lambda: False,
                indexer_q_quant_head_gate=quant,
                _broadcast_indexer_topk_from_rank0=lambda result: result,
                maybe_capture_indexer_topk=lambda layer, result: result,
            ),
            mock.patch.object(torch, "mm", wraps=torch.mm) as mm,
        ):
            result = self.ix.forward_cuda(self.x, self.q, self.rows, self.fb, 3)
        self.assertIs(result, self.rows)
        q, x, *_ = self.ix._get_q_k_bf16.call_args.args
        self.assertTrue(torch.equal(q, self.q[lo:hi]))
        self.assertIs(x, self.x)
        self.ix._store_index_k_cache.assert_called_once()
        self.assertIs(self.ix._store_index_k_cache.call_args.kwargs["key"], self.x)
        mm.assert_called_once()
        self.assertIs(mm.call_args.args[0], self.x)
        query, gate, scale, fmt = quant.call_args.args
        self.assertTrue(torch.equal(query, self.q[lo:hi]))
        self.assertTrue(torch.equal(gate, self.x[lo:hi]))
        self.assertEqual((scale, fmt), (self.ix.softmax_scale, "ue8m0"))
        call = self.ix._get_topk_ragged.call_args
        self.assertEqual(call.kwargs["shard_q_plan"], plan)
        self.assertIs(call.args[3], quant.return_value[0])
        self.assertIs(call.args[4], quant.return_value[1])

    def test_multicast_preserves_projection_shape_when_both_paths_enabled(self):
        from sglang.srt.layers.attention.dsa import multicast_indexer

        self.ix.use_prefill_multicast = True
        self.ix._should_skip_logits_computation = mock.Mock(return_value=False)
        self.ix._prefill_shard_q_plan = mock.Mock(side_effect=AssertionError)
        self.ix._get_q_k_bf16 = mock.Mock(return_value=(self.q, self.x, None))
        self.ix._store_index_k_cache = mock.Mock()
        backend = mock.Mock()
        backend.get_indexer_metadata.return_value = self.meta
        plan = mock.Mock()
        with (
            mock.patch.multiple(
                dsa,
                get_attn_backend=lambda: backend,
                _is_in_piecewise_or_breakable_cuda_graph=lambda: False,
                _broadcast_indexer_topk_from_rank0=lambda result: result,
                maybe_capture_indexer_topk=lambda layer, result: result,
            ),
            mock.patch.object(
                multicast_indexer, "prepare_multicast", return_value=plan
            ),
        ):
            result = self.ix.forward_cuda(self.x, self.q, self.rows, self.fb, 3)
        self.assertIs(result, plan.run.return_value)
        self.assertIs(self.ix._get_q_k_bf16.call_args.args[0], self.q)
        self.ix._store_index_k_cache.assert_called_once()
        self.assertIs(plan.run.call_args.args[3], self.q)
        self.assertTrue(torch.equal(plan.run.call_args.args[4], self.x))

    def test_local_logits_and_global_topk(self):
        self.meta.get_logical_page_table.return_value = [0, 1]
        self.meta.get_indexer_seq_len_cpu.return_value = self.fb.seq_lens_cpu
        lengths = self.ke - self.ks
        self.meta.get_seqlens_expanded.return_value = lengths
        batch_ids = (self.rows >= 9).int()
        self.meta.get_token_to_batch_idx.return_value = batch_ids
        self.ix._mask_init_and_local_tokens = mock.Mock()
        self.ix._dcp_gather_index_k = mock.Mock(
            return_value=(torch.zeros(170, dtype=torch.uint8), torch.ones(170, 1))
        )
        expected = torch.stack((self.ks, self.ke), 1)
        for paged in (False, True):
            for chunked in (False, True):
                self.meta.attn_metadata.topk_indices_offset = (
                    None if paged else self.rows
                )
                with self.subTest(paged=paged, chunked=chunked):
                    for rank in range(3):
                        self.group.rank_in_group = rank
                        self._check_rank(batch_ids, expected, chunked, paged)

    def _check_rank(self, batch_ids, expected, chunked, paged):
        plan = self.plan()
        _, lo, hi, _ = plan
        offsets = []

        def logits(q, kv, w, ks, ke, *, clean_logits):
            # The local inputs encode global row IDs. Any second subtraction
            # or missing subtraction at a chunk boundary changes the result.
            self.assertFalse(clean_logits)
            self.assertTrue(torch.equal(q[:, 0, 0] + 50, ks))
            self.assertTrue(torch.equal(w[:, 0] * 2 + 120, ke))
            offsets.extend(q[:, 0, 0].tolist())
            return torch.stack((ks, ke), 1)

        def transform(scores, topk, **kw):
            idx = scores[:, 0].long() - 50
            self.assertTrue(torch.equal(kw["ks"], self.ks[idx]))
            self.assertTrue(torch.equal(kw["ke_offset"], self.ke[idx] - self.ks[idx]))
            if paged:
                self.assertIsNone(kw["topk_indices_offset_override"])
                self.assertTrue(torch.equal(kw["batch_idx_list"], batch_ids[idx]))
                self.assertTrue(torch.all(kw["cu_seqlens_q"] == 1))
            else:
                self.assertIsNone(kw["batch_idx_list"])
                self.assertTrue(
                    torch.equal(kw["topk_indices_offset_override"], self.rows[idx])
                )
            return scores

        def gather(local, *, sizes, output):
            self.assertEqual(sizes, plan[3])
            self.assertEqual(tuple(output.shape), (19, 2))
            self.assertTrue(torch.equal(local, expected[lo:hi]))
            output[lo:hi] = local

        self.meta.topk_transform.side_effect = transform
        self.group.all_gatherv = mock.Mock(side_effect=gather)
        data = self.rows[lo:hi, None, None]
        budget = 2 * 170 * self.ix._MQA_LOGITS_BYTES_PER_ELEM
        with (
            mock.patch.multiple(
                dsa,
                dsa_shards_index_k=lambda: True,
                get_token_to_kv_pool=lambda: SimpleNamespace(index_page_size=64),
                mqa_logits_should_chunk=lambda **kw: (chunked, budget),
                resolve_fp8_mqa_logits_fn=lambda: logits,
            ),
            mock.patch.object(self.ix, "_indexer_tp_split", side_effect=AssertionError),
        ):
            result = self.ix._get_topk_ragged(
                False,
                self.fb,
                3,
                _IndexedQuery(data),
                data,
                self.meta,
                shard_q_plan=plan,
            )
        self.group.all_gatherv.assert_called_once()
        self.assertEqual(offsets, list(range(lo, hi)))
        self.assertEqual(
            self.meta.topk_transform.call_count, (hi - lo + 1) // 2 if chunked else 1
        )
        self.meta.topk_transform.reset_mock()
        self.assertTrue(torch.equal(result[lo:hi], expected[lo:hi]))
        self.assertTrue(torch.all(result[:lo] == -1))
        self.assertTrue(torch.all(result[hi:] == -1))


if __name__ == "__main__":
    unittest.main()
