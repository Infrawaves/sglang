"""Kimi-K3.1 trtllm DSA under sharded DCP: fused q concat-cast into a head-padded
fp8 buffer, and per-rank trtllm-gen partials (owned top-k rows compacted, seq_lens =
owned count, base-2 LSE) merging to the single-rank result. The prims_ts backend
reads the same raw FP8 rows and owned-row tables; its partials carry a natural-log
LSE."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.attention.merge_state import merge_state_into_triton
from sglang.kernels.ops.attention.mla_qk_prep import concat_and_cast_q_fp8_heads
from sglang.kernels.ops.kvcache.mla_buffer import set_mla_kv_buffer_cast_triton
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import dsa_indexer
from sglang.srt.layers.attention.dsa.dsa_dcp import dcp_trtllm_sparse_attention
from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import _localize_compact_kernel
from sglang.srt.layers.attention.dsa.dsa_indexer import (
    _INDEXER_TP_SPLIT_MIN_ROWS,
    Indexer,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsa.prims_ts import (
    _EXACT_PLAN_MAX_ROWS,
    PrimsTSSparseMLA,
    check_prims_ts_sparse_mla_support,
)
from sglang.srt.layers.attention.dsa.utils import resolve_fp8_mqa_logits_fn
from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnBackend,
    _dcp_prefill_window_rows,
    _validate_dcp_backend,
    _validate_prims_ts_dcp,
)
from sglang.srt.layers.dcp import layout as dcp_layout
from sglang.srt.layers.dp_attention import DpPaddingMode
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import get_device_sm, is_blackwell
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

FP8 = torch.float8_e4m3fn
KV_LORA, ROPE, QK_NOPE, PAGE, TOPK = 512, 64, 128, 64, 2048
DIM = KV_LORA + ROPE
SM_SCALE = (QK_NOPE + ROPE) ** -0.5


def _sm100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


def _nope_attention(q, keys, indices, lengths):
    """FP32 oracle over the NoPE part of the selected rows. -1 and columns past a
    row's length are holes; a row without keys gives zero output and -inf LSE,
    as Prims-TS does."""
    cols = torch.arange(indices.shape[1], device=indices.device)
    valid = (indices >= 0) & (cols < lengths[:, None])
    k = keys[indices.clamp_min(0).long()]
    scores = torch.einsum("rkd,rd->rk", k, q) * SM_SCALE
    scores = scores.masked_fill(~valid, -torch.inf)
    lse = torch.logsumexp(scores, dim=1)
    weights = torch.exp(scores - lse[:, None]).nan_to_num(0.0)
    return torch.einsum("rk,rkd->rd", weights, k), lse


class TestDcpPrefillWindowRows(CustomTestCase):
    def test_page_aligned_receive_within_budget(self):
        budget = 512 << 20
        rows = _dcp_prefill_window_rows(
            budget_mib=512, dcp_size=8, row_bytes=DIM, page_size=PAGE
        )
        self.assertEqual(rows % PAGE, 0)
        self.assertLessEqual(rows * 8 * DIM, budget)
        self.assertGreater((rows + PAGE) * 8 * DIM, budget)
        # Zero is the documented rollback to one full receive.
        self.assertIsNone(
            _dcp_prefill_window_rows(
                budget_mib=0, dcp_size=8, row_bytes=DIM, page_size=PAGE
            )
        )
        # A budget below one page per rank still makes progress.
        self.assertEqual(
            _dcp_prefill_window_rows(
                budget_mib=1, dcp_size=64, row_bytes=DIM, page_size=PAGE
            ),
            PAGE,
        )
        with self.assertRaises(ValueError):
            _dcp_prefill_window_rows(
                budget_mib=-1, dcp_size=8, row_bytes=DIM, page_size=PAGE
            )


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestMergeStateInto(CustomTestCase):
    def test_merges_natural_log_states_and_empty_rows(self):
        gen = torch.Generator(device="cuda").manual_seed(4)
        rows, heads = 6, 3

        def randn(*shape):
            return torch.randn(*shape, generator=gen, device="cuda")

        out = randn(rows, heads, KV_LORA).to(torch.bfloat16)
        part = randn(rows, heads, KV_LORA).to(torch.bfloat16)
        lse, part_lse = randn(rows, heads) * 4, randn(rows, heads) * 4
        # Row 0 is empty in both states, row 1 in the accumulator and row 2 in
        # the suffix; non-finite outputs of empty states must not leak.
        lse[0] = part_lse[0] = lse[1] = part_lse[2] = -torch.inf
        out[0], part[0], out[1], part[2] = 0, torch.nan, torch.nan, torch.nan
        lses = torch.stack([lse, part_lse])
        ref_lse = torch.logsumexp(lses, dim=0)
        w = torch.exp(lses - ref_lse).nan_to_num(0.0)
        vals = torch.stack([out.float(), part.float()]).nan_to_num(0.0)
        ref = (w[..., None] * vals).sum(0)

        merge_state_into_triton(out, lse, part, part_lse)
        self.assertFalse(out.isnan().any().item())
        self.assertFalse(out[0].any().item())
        torch.testing.assert_close(out.float(), ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(lse, ref_lse)

    def test_equal_weights_reach_every_column(self):
        """All columns of a row must use the pre-merge LSE. A warp that reads the
        LSE after another warp stored log(2) would weight 1 and 3 as 2:1, not 1:1."""
        out = torch.ones(1025, 12, KV_LORA, dtype=torch.bfloat16, device="cuda")
        part = torch.full_like(out, 3.0)
        lse = torch.zeros(1025, 12, device="cuda")
        part_lse = torch.zeros_like(lse)

        merge_state_into_triton(out, lse, part, part_lse)
        self.assertTrue(torch.equal(out, torch.full_like(out, 2.0)))
        torch.testing.assert_close(lse, torch.full_like(lse, 2.0).log())


class TestConcatCastQFp8Heads(CustomTestCase):
    def test_matches_cast_and_keeps_pad_heads(self):
        if not torch.cuda.is_available():
            self.skipTest("needs CUDA")
        gen = torch.Generator(device="cuda").manual_seed(0)
        for heads, target in ((12, 12), (48, 48), (96, 128)):
            with self.subTest(heads=heads):
                q = torch.randn(37, heads, DIM, generator=gen, device="cuda")
                q = (q * 4).to(torch.bfloat16)
                # strided views of one [T, H, 576] q, as the model passes them
                q_nope, q_rope = q[..., :KV_LORA], q[..., KV_LORA:]
                out = torch.zeros(37, target, DIM, dtype=FP8, device="cuda")
                concat_and_cast_q_fp8_heads(out, q_nope, q_rope)
                ref = q.to(FP8)
                self.assertTrue(
                    torch.equal(out[:, :heads].view(torch.uint8), ref.view(torch.uint8))
                )
                self.assertFalse(out[:, heads:].view(torch.uint8).any().item())


class TestKvWriteCastOnStore(CustomTestCase):
    def test_matches_cast_and_owner_rule(self):
        if not torch.cuda.is_available():
            self.skipTest("needs CUDA")
        gen = torch.Generator(device="cuda").manual_seed(2)
        n, slots = 300, 4096
        # strided nope / rope views of one latent row, as the model passes them
        latent = (torch.randn(n, DIM, generator=gen, device="cuda") * 3).to(
            torch.bfloat16
        )
        nope, rope = latent[:, :KV_LORA], latent[:, KV_LORA:]
        loc = torch.randperm(slots, generator=gen, device="cuda")[:n].to(torch.int64)
        loc[0] = 0  # reserved padding slot: skipped
        for world in (1, 8):
            for rank in range(world):
                with self.subTest(world=world, rank=rank):
                    buf = torch.zeros(slots // world, DIM, dtype=FP8, device="cuda")
                    set_mla_kv_buffer_cast_triton(
                        buf, loc, nope, rope, dcp_world_size=world, dcp_rank=rank
                    )
                    ref = torch.zeros_like(buf)
                    own = (loc != 0) & (loc % world == rank)
                    ref[loc[own] // world] = latent[own].to(FP8)
                    self.assertTrue(
                        torch.equal(buf.view(torch.uint8), ref.view(torch.uint8))
                    )


def _localize(slots: torch.Tensor, dcp: int, rank: int):
    out = torch.empty_like(slots)
    lens = torch.empty(slots.shape[0], dtype=torch.int32, device=slots.device)
    _localize_compact_kernel[(slots.shape[0],)](
        slots, slots.stride(0), out, out.stride(0), lens, dcp, rank, TOPK=TOPK
    )
    return out, lens


class TestShardedDcpPartials(CustomTestCase):
    def _attend(self, kv, q8, table, seq_lens, workspace, counter):
        rows, heads, _ = q8.shape
        return dcp_trtllm_sparse_attention(
            query=q8.view(rows, 1, heads, DIM),
            block_tables=table.unsqueeze(1),
            seq_lens=seq_lens,
            cu_seqlens_q=torch.arange(rows + 1, dtype=torch.int32, device="cuda"),
            kv_cache=kv.view(-1, 1, PAGE, DIM),
            workspace_buffer=workspace,
            qk_nope_head_dim=QK_NOPE,
            kv_lora_rank=KV_LORA,
            qk_rope_head_dim=ROPE,
            max_seq_len=kv.shape[0],
            sparse_mla_top_k=TOPK,
            bmm1_scale=SM_SCALE,
            backend="trtllm-gen",
            multi_ctas_kv_counter_buffer=counter,
        )

    def test_dcp8_partials_merge_to_full(self):
        if not _sm100():
            self.skipTest("trtllm-gen sparse MLA needs SM100")
        from sglang.srt.layers.attention.trtllm_mla_backend import (
            make_persistent_multi_ctas_kv_counter_buffer,
        )

        dcp, heads, padded, rows, ctx = 8, 96, 128, 24, 16384
        gen = torch.Generator(device="cuda").manual_seed(1)
        kv = (torch.randn(ctx, DIM, generator=gen, device="cuda") * 0.5).to(FP8)
        q = (torch.randn(rows, heads, DIM, generator=gen, device="cuda")).to(
            torch.bfloat16
        )
        q8 = torch.zeros(rows, padded, DIM, dtype=FP8, device="cuda")
        concat_and_cast_q_fp8_heads(q8, q[..., :KV_LORA], q[..., KV_LORA:])

        # global top-k slots, valid first then -1; row 0 has keys on rank 0
        # only, so the other ranks see an empty row
        slots = torch.full((rows, TOPK), -1, dtype=torch.int32, device="cuda")
        counts = torch.randint(1, TOPK + 1, (rows,), generator=gen, device="cuda")
        counts[1] = TOPK
        for r in range(rows):
            n = int(counts[r])
            pick = torch.randperm(ctx, generator=gen, device="cuda")[:n]
            if r == 0:
                pick = torch.arange(0, ctx, dcp, device="cuda")[:n]
            slots[r, :n] = pick.to(torch.int32)
        counts = (slots >= 0).sum(1).to(torch.int32)

        workspace = torch.zeros(384 << 20, dtype=torch.uint8, device="cuda")
        counter = make_persistent_multi_ctas_kv_counter_buffer(
            torch.device("cuda"), padded, max_batch_size=rows
        )
        full, full_lse = self._attend(kv, q8, slots, counts, workspace, counter)
        full = full.view(rows, padded, KV_LORA)[:, :heads].float()

        outs, lses = [], []
        for rank in range(dcp):
            local_kv = kv[rank::dcp].contiguous()
            table, lens = _localize(slots, dcp, rank)
            o, lse = self._attend(local_kv, q8, table, lens, workspace, counter)
            outs.append(o.view(rows, padded, KV_LORA)[:, :heads].float())
            lses.append(lse[:, :heads])
        lse = torch.stack(lses)  # base 2
        w = torch.exp2(lse - lse.max(0).values)
        merged = (w.unsqueeze(-1) * torch.stack(outs)).sum(0) / w.sum(0).unsqueeze(-1)
        merged_lse = torch.log2(w.sum(0)) + lse.max(0).values

        # fp32 attention over the same fp8 q / KV: trtllm-gen's own error
        # (fp8 P) is ~2%, so compare both paths against it, not each other.
        qf, kvf = q8[:, :heads].float(), kv.float()
        ref = torch.empty_like(full)
        for r in range(rows):
            k = kvf[slots[r, : counts[r]].long()]
            p = torch.softmax((qf[r] @ k.T) * SM_SCALE, dim=-1)
            ref[r] = p @ k[:, :KV_LORA]

        def rel(a):
            return ((a - ref).norm() / ref.norm()).item()

        self.assertLess(rel(full), 0.03)
        self.assertLess(rel(merged), rel(full) * 1.2)
        torch.testing.assert_close(
            merged_lse, full_lse[:, :heads], atol=1e-3, rtol=1e-3
        )


class TestShardedDcpPrimsTs(CustomTestCase):
    def _require_prims_ts(self):
        if not _sm100():
            self.skipTest("Prims-TS sparse MLA needs SM100/SM103")
        try:
            check_prims_ts_sparse_mla_support(
                device=torch.device("cuda"),
                num_heads=96,
                kv_lora_rank=KV_LORA,
                qk_rope_head_dim=ROPE,
            )
        except ValueError as exc:
            self.skipTest(str(exc))
        except RuntimeError as exc:
            # The image's FlashInfer 0.7.2 lacks the D576 native-FP8 kernel.
            self.skipTest(f"Skipped until the FlashInfer bump: {exc}")

    def _check_dcp8_partials_merge_to_full(self, rows: int):
        """Per-rank Prims-TS partials (natural-log LSE; a rank owning none of a
        row's keys returns zero output and -inf LSE) merge by exp weights, the base
        TestPrimsTsDcpLseBase pins for the combine, to the single-rank result."""
        self._require_prims_ts()
        dcp, heads, ctx = 8, 96, 16384
        gen = torch.Generator(device="cuda").manual_seed(3)
        kv = (torch.randn(ctx, DIM, generator=gen, device="cuda") * 0.5).to(FP8)
        q8 = torch.randn(rows, heads, DIM, generator=gen, device="cuda").to(FP8)
        slots = torch.full((rows, TOPK), -1, dtype=torch.int32, device="cuda")
        counts = torch.randint(1, TOPK + 1, (rows,), generator=gen, device="cuda")
        counts[1] = TOPK
        for r in range(rows):
            n = int(counts[r])
            pick = torch.randperm(ctx, generator=gen, device="cuda")[:n]
            if r == 0:
                pick = torch.arange(0, ctx, dcp, device="cuda")[:n]
            slots[r, :n] = pick.to(torch.int32)
        counts = (slots >= 0).sum(1).to(torch.int32)

        runner = PrimsTSSparseMLA(torch.device("cuda"))

        def attend(cache, table, lens):
            return runner.forward(
                q=q8,
                kv_cache=cache,
                indices=table,
                lengths=lens,
                sm_scale=SM_SCALE,
                kv_scale=1.0,
            )

        full, full_lse = attend(kv, slots, counts)
        outs, lses = [], []
        for rank in range(dcp):
            table, lens = _localize(slots, dcp, rank)
            o, lse = attend(kv[rank::dcp].contiguous(), table, lens)
            if rank:
                self.assertTrue(torch.isneginf(lse[0]).all().item())
                self.assertFalse(o[0].any().item())
            outs.append(o.float())
            lses.append(lse)
        # (rows, heads, width, packed) plan keys: rows past the exact limit pack
        packed = rows > _EXACT_PLAN_MAX_ROWS
        self.assertEqual({key[3] for key in runner._plans}, {packed})
        lse = torch.stack(lses)  # natural log
        w = torch.exp(lse - lse.max(0).values)
        merged = (w.unsqueeze(-1) * torch.stack(outs)).sum(0) / w.sum(0).unsqueeze(-1)
        merged_lse = torch.log(w.sum(0)) + lse.max(0).values

        qf, kvf = q8.float(), kv.float()
        ref = torch.empty_like(full, dtype=torch.float32)
        ref_lse = torch.empty_like(full_lse)
        for r in range(rows):
            k = kvf[slots[r, : counts[r]].long()]
            s = (qf[r] @ k.T) * SM_SCALE
            ref_lse[r] = torch.logsumexp(s, dim=-1)
            ref[r] = torch.softmax(s, dim=-1) @ k[:, :KV_LORA]

        def rel(a):
            return ((a.float() - ref).norm() / ref.norm()).item()

        self.assertLess(rel(full), 0.03)
        self.assertLess(rel(merged), rel(full) * 1.2)
        torch.testing.assert_close(full_lse, ref_lse, atol=2e-2, rtol=2e-3)
        torch.testing.assert_close(merged_lse, full_lse, atol=1e-3, rtol=1e-3)

    def test_dcp8_partials_merge_to_full(self):
        self._check_dcp8_partials_merge_to_full(rows=24)

    def test_packed_rows_dcp8_partials_merge_to_full(self):
        # Past the exact-plan limit: power-of-two packed capacity with qo_indptr.
        self._check_dcp8_partials_merge_to_full(rows=_EXACT_PLAN_MAX_ROWS + 1)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestPrimsTsDcpPrefill(CustomTestCase):
    def setUp(self):
        self.enterContext(published_topology(tp_size=8, dcp_size=8))
        self.enterContext(
            envs.SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD.override(TOPK)
        )

    def _make_prefill(self, rank, lens, extend, rows_of_slots=None, window_rows=None):
        """rows_of_slots maps widened slots to their 576-byte cache rows; by
        default each row repeats its slot as int32. window_rows is the local
        receive limit the metadata plans against; None is unlimited."""
        device = "cuda"
        batch = ForwardBatch(
            input_ids=torch.zeros(sum(extend), device=device, dtype=torch.int64),
            out_cache_loc=None,
            forward_mode=ForwardMode.EXTEND,
            batch_size=len(lens),
            req_pool_indices=torch.arange(len(lens), device=device),
            seq_lens_cpu=torch.tensor(lens, dtype=torch.int32),
            seq_lens=torch.tensor(lens, device=device),
            seq_lens_sum=sum(lens),
            extend_seq_lens_cpu=extend,
            extend_seq_lens=torch.tensor(extend, device=device),
            extend_prefix_lens_cpu=[n - e for n, e in zip(lens, extend)],
            global_num_tokens_cpu=[sum(extend) + 1],
            dp_padding_mode=DpPaddingMode.MAX_LEN,
        )
        # Disjoint, reversed allocator pages. Each row encodes its widened slot.
        span = PAGE * 8
        pages = (max(lens) + span - 1) // span
        slots = torch.arange(len(lens) * pages * span, device=device, dtype=torch.int32)
        table = slots.view(-1, span).flip(0).view(len(lens), -1)
        if rows_of_slots is None:
            rows = slots[:, None].expand(-1, DIM // 4).contiguous().view(torch.uint8)
        else:
            rows = rows_of_slots(slots)
        cache = rows.view(-1, 8, DIM)[:, rank].contiguous().view(FP8)
        backend = object.__new__(DeepseekSparseAttnBackend)
        backend.device = device
        backend.attn_dcp_size, backend.attn_dcp_rank, backend.dcp_size = 8, rank, 1
        backend.physical_page_size, backend.real_page_span = PAGE, span
        backend.kv_cache_dim, backend.qk_rope_head_dim, backend.kv_lora_rank = (
            DIM,
            ROPE,
            KV_LORA,
        )
        backend._dcp_prefill_window_rows = window_rows
        backend.dsa_index_kpool, backend.dsa_index_topk = 1, TOPK
        backend.dsa_prefill_impl = "prims_ts"
        backend.dsa_topk_backend = DSATopKBackend.SGL_KERNEL
        backend.use_fused_topk = True
        backend._trtllm_fused_q = backend.dsa_kv_cache_store_fp8 = False
        backend.kv_cache_dtype = FP8
        backend._kv_shard_pool = None
        backend._arange_buf = torch.arange(128, device=device, dtype=torch.int32)
        backend.req_to_token_pool = SimpleNamespace(req_to_token=table)
        router = SimpleNamespace(read=lambda _: SimpleNamespace(key=lambda: cache))
        backend.token_to_kv_pool = SimpleNamespace(
            layer_router=router,
            size=len(cache),
            page_size=PAGE,
            dtype=FP8,
            index_page_size=PAGE,
        )
        backend._is_in_breakable_cuda_graph = is_in_breakable_cuda_graph
        backend._is_in_tc_piecewise_cuda_graph = is_in_tc_piecewise_cuda_graph
        backend._get_device_sm = get_device_sm
        backend._is_blackwell = is_blackwell
        backend.supports_mha_one_shot = True
        backend.enable_auto_select_prefill_impl = False
        backend.hisparse_coordinator = None
        backend.dsa_packed_extend_topk = True
        backend.init_forward_metadata(batch)
        return backend, batch

    def test_tp_ragged_topk_with_padding(self):
        # Identical dot products and increasing K scales select the last TOPK visible slots.
        rank = 7
        lens, extend = [20480, 20480], [1024, 1024]
        rows, keys = sum(extend), sum(lens)
        self.enterContext(get_parallel().override(dcp_rank=rank, attn_dcp_rank=rank))
        backend, batch = self._make_prefill(rank, lens, extend)
        metadata = backend.get_indexer_metadata(layer_id=0, forward_batch=batch)
        k = torch.ones(keys, 128, device="cuda").to(FP8)
        scales = torch.arange(1, keys + 1, device="cuda", dtype=torch.float32)
        backend.token_to_kv_pool.get_index_k_scale_buffer = lambda *args: (k, scales)
        q = torch.ones(rows + 1, 32, 128, device="cuda").to(FP8)
        weights = torch.ones(rows + 1, 32, 1, device="cuda")
        cols = torch.arange(TOPK, device="cuda", dtype=torch.int32)
        # Peers send the first TOPK slots of each request. Rank 7 scores the tail.
        peers = torch.cat(
            [cols.expand(extend[0], -1), (cols + lens[0]).expand(extend[1], -1)]
        )

        def gather(local, *, sizes, output):
            nonlocal start
            self.assertTrue(local.is_contiguous())
            self.assertEqual(local.dtype, torch.int32)
            self.assertEqual(local.shape, (sizes[rank], TOPK))
            start = sum(sizes[:rank])
            output[:start].copy_(peers[:start])
            output[start:].copy_(local)

        group = SimpleNamespace(
            world_size=8,
            rank_in_group=rank,
            pynccl_comm=SimpleNamespace(available=True),
            all_gatherv=gather,
        )
        indexer = object.__new__(Indexer)
        indexer.index_topk = TOPK
        indexer.tp_split_min_rows = _INDEXER_TP_SPLIT_MIN_ROWS
        indexer.dsa_enable_prefill_cp = indexer.logits_with_pp_recv = False
        indexer.num_init_tokens = indexer.num_local_tokens = 0
        self.enterContext(get_parallel().override(attn_tp_group=group))
        self.enterContext(forward_context(ForwardContext(backend)))
        self.enterContext(envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(True))
        resolve_fp8_mqa_logits_fn.cache_clear()
        self.addCleanup(resolve_fp8_mqa_logits_fn.cache_clear)
        # The last rank's logits occupy about 39 MiB, above the budget-check floor.
        for budget_mib in (64, 8):
            with self.subTest(budget_mib=budget_mib):
                start = rows
                indexer._mqa_logits_budget_bytes = {q.device.index: budget_mib << 20}
                ids = indexer._get_topk_ragged(
                    enable_dual_stream=False,
                    forward_batch=batch,
                    layer_id=0,
                    q_fp8=q,
                    weights=weights,
                    metadata=metadata,
                )
                self.assertEqual(ids.shape, (rows + 1, TOPK))
                self.assertLess(start, rows)
                torch.testing.assert_close(ids[:start], peers[:start])
                ends = torch.arange(
                    keys - (rows - start) + 1,
                    keys + 1,
                    device="cuda",
                    dtype=torch.int32,
                )
                expected = ends[:, None] - TOPK + cols
                torch.testing.assert_close(ids[start:rows].sort(dim=1).values, expected)
                self.assertTrue((ids[rows] == -1).all().item())

    def test_rank_major_prefill(self):
        # Both batches exceed the dense cutoff. Only the first gather is page-aligned.
        for rank, lens in ((7, [1, 9, 2535]), (3, [7, 8, 513, 2051])):
            with (
                self.subTest(rank=rank),
                get_parallel().override(dcp_rank=rank, attn_dcp_rank=rank),
            ):
                self._check_prefill(rank, lens, [min(n, 3) for n in lens])

    def test_short_kv_prefill(self):
        # The ragged batch fills 33 logical pages. Stripe gaps spill into a 34th.
        for rank, lens, extend in (
            (3, [2051], [2051]),
            (7, [1, 9, 2102], [1, 9, 287]),
        ):
            with (
                self.subTest(rank=rank),
                get_parallel().override(dcp_rank=rank, attn_dcp_rank=rank),
            ):
                self._check_prefill(rank, lens, extend, logical_kv=True)

    def _check_prefill(self, rank, lens, extend, *, logical_kv=False):
        device = "cuda"
        backend, batch = self._make_prefill(rank, lens, extend)
        table = backend.req_to_token_pool.req_to_token
        logical = torch.cat([row[:n] for row, n in zip(table, lens)])
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=1,
            head_dim=DIM,
            scaling=SM_SCALE,
            is_cross_attention=False,
        )
        lengths = [p for n, e in zip(lens, extend) for p in range(n - e + 1, n + 1)]
        visible = torch.tensor(lengths + [0], dtype=torch.int32, device=device)
        offsets = [sum(lens[:i]) for i, e in enumerate(extend) for _ in range(e)]
        cols = torch.arange(TOPK, device=device, dtype=torch.int32)
        ids = (
            torch.tensor(offsets + [0], device=device, dtype=torch.int32)[:, None]
            + visible[:, None]
            - 1
            - cols
        )
        ids[:, 2] = -1
        tail = cols >= visible[:, None]
        ids[tail] = 10**7
        ids[0, -1] = 0  # A valid ID outside the per-query length.
        original = ids.clone()
        received = []

        def gather(out, local):
            received.append(out)
            padded = torch.cat(
                [
                    torch.nn.functional.pad(row[:n], (0, -n % 8), value=-1)
                    for row, n in zip(table, lens)
                ]
            )
            for peer, dst in enumerate(out.chunk(8)):
                if peer == rank:
                    dst.copy_(local)
                else:
                    dst.view(torch.int32).copy_(padded[peer::8, None])

        def attend(*, kv_cache, indices, lengths, **kwargs):
            self.assertEqual(len(received), 1)
            self.assertEqual(len(received[0]), sum(n + (-n % 8) for n in lens))
            rows = kv_cache.view(torch.int32).reshape(-1, DIM // 4)
            count = len(logical) if logical_kv else len(received[0])
            self.assertEqual(len(rows), count + (-count % PAGE))
            self.assertFalse(rows[count:].any())
            self.assertTrue(torch.equal(lengths, visible.clamp_max(TOPK)))
            valid = ~tail & (original >= 0)
            if logical_kv:
                self.assertEqual(indices.data_ptr(), ids.data_ptr())
                self.assertTrue(
                    torch.equal(rows[:count], logical[:, None].expand_as(rows[:count]))
                )
            else:
                self.assertEqual(kv_cache.data_ptr(), received[0].data_ptr())
                self.assertTrue(torch.equal(indices == -1, ~valid))
            self.assertTrue(
                torch.equal(rows[indices[valid], 0], logical[original[valid]])
            )
            return kwargs["q"], None

        backend._prims_ts = SimpleNamespace(forward=attend)
        group = SimpleNamespace(all_gather_into_tensor=gather)
        q = torch.empty(len(ids), 1, DIM, dtype=FP8, device=device)
        with get_parallel().override(dcp_group=group):
            backend.forward_extend(
                q, q, q, layer, batch, save_kv_cache=False, k_rope=q, topk_indices=ids
            )
        self.assertTrue(torch.equal(ids, original))
        self.assertEqual(len(received), 1)

    def test_grouped_prefill_matches_single_receive(self):
        """Above the receive limit, consecutive whole requests share a bounded
        receive and their queries attend once, straight into the output; a
        request above the limit alone attends in stripes merged by LSE. Local rows
        per rank are [1, 2, 317, 75] (395)."""
        for rank in (3, 7):
            for narrow_q in (False, True):
                with (
                    self.subTest(rank=rank, narrow_q=narrow_q),
                    get_parallel().override(dcp_rank=rank, attn_dcp_rank=rank),
                ):
                    self._check_grouped_prefill(rank, narrow_q)

    def test_indexer_groups_feed_grouped_attention(self):
        """With prefixes, the indexer gathers index K for the metadata's request
        groups, keeps the global top-k of the rollback and hands it to grouped
        attention."""
        rank = 3
        with (
            mock.patch.object(dcp_layout, "_dsa_shards_index_k", True),
            get_parallel().override(dcp_rank=rank, attn_dcp_rank=rank),
        ):
            self._check_grouped_prefill(rank, narrow_q=False, indexed=True)

    def _indexer_topk(self, backend, batch, rank, lens, scores):
        """The real indexer on the backend's metadata. Index K rows are ones with
        per-key scale ``scores``, so logits rank keys by score. The paged pool
        read and the all-gather of index K are stand-ins."""
        device = "cuda"
        metadata = backend.get_indexer_metadata(layer_id=0, forward_batch=batch)
        starts = [sum(lens[:i]) for i in range(len(lens))]
        firsts = metadata.get_logical_page_table()[:, 0].tolist()
        k = torch.ones(len(scores), 128, device=device).to(FP8).view(torch.uint8)
        index_rows = torch.cat([k, scores[:, None].view(torch.uint8)], dim=1)
        reqs, calls = [], []

        def positions(rs, step=1, first=0):
            spans = zip(starts[rs], lens[rs])
            return torch.cat(
                [torch.arange(s, s + n, device=device)[first::step] for s, n in spans]
            )

        def read(layer_id, seq_lens, pages, total, max_len):
            lo = firsts.index(int(pages[0, 0]))
            reqs.append(slice(lo, lo + len(pages)))
            local = index_rows[positions(reqs[-1], 8, rank)]
            self.assertEqual(total, len(local))
            return local[:, :128], local[:, 128:]

        def gather(local, seq_lens_cpu):
            calls.append(tuple(seq_lens_cpu.tolist()))
            return index_rows[positions(reqs[-1])]

        backend.token_to_kv_pool.get_index_k_scale_buffer = read
        indexer = object.__new__(Indexer)
        indexer.index_topk = TOPK
        indexer.tp_split_min_rows = None
        indexer.dsa_enable_prefill_cp = indexer.logits_with_pp_recv = False
        indexer.num_init_tokens = indexer.num_local_tokens = 0
        indexer._mqa_logits_budget_bytes = {torch.cuda.current_device(): 1 << 40}
        rows = len(batch.input_ids) + 1  # DP padding row
        resolve_fp8_mqa_logits_fn.cache_clear()
        self.addCleanup(resolve_fp8_mqa_logits_fn.cache_clear)
        with (
            forward_context(ForwardContext(backend)),
            envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(True),
            mock.patch.object(dsa_indexer, "dcp_gather_request_rows", gather),
        ):
            ids = indexer._get_topk_ragged(
                enable_dual_stream=False,
                forward_batch=batch,
                layer_id=0,
                q_fp8=torch.ones(rows, 32, 128, device=device).to(FP8),
                weights=torch.ones(rows, 32, 1, device=device),
                metadata=metadata,
            )
        return ids, calls

    def _check_grouped_prefill(self, rank, narrow_q, indexed=False):
        device = "cuda"
        lens = [1, 9, 2535, 600]
        extend = [min(n, 3) for n in lens]
        local_rows = sum((n + 7) // 8 for n in lens)
        q_lo = [sum(extend[:i]) for i in range(len(lens))]
        features = None

        def rows_of_slots(slots):
            nonlocal features
            gen = torch.Generator(device=device).manual_seed(5)
            features = torch.empty(len(slots), DIM, dtype=torch.uint8, device=device)
            nope = torch.randn(len(slots), KV_LORA, generator=gen, device=device)
            features[:, :KV_LORA] = (nope * 0.5).to(FP8).view(torch.uint8)
            # The RoPE bytes carry the slot so simulated peers find their rows.
            tag = slots[:, None].expand(-1, ROPE // 4).contiguous()
            features[:, KV_LORA:] = tag.view(torch.uint8)
            return features

        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=1,
            head_dim=DIM,
            scaling=SM_SCALE,
            is_cross_attention=False,
        )
        lengths = [p for n, e in zip(lens, extend) for p in range(n - e + 1, n + 1)]
        visible = torch.tensor(lengths + [0], dtype=torch.int32, device=device)
        offsets = [sum(lens[:i]) for i, e in enumerate(extend) for _ in range(e)]
        cols = torch.arange(TOPK, device=device, dtype=torch.int32)
        ids = (
            torch.tensor(offsets + [0], device=device, dtype=torch.int32)[:, None]
            + visible[:, None]
            - 1
            - cols
        )
        ids[:, 2] = -1
        tail = cols >= visible[:, None]
        ids[tail] = 10**7
        ids[0, -1] = 0  # A valid ID outside the per-query length.
        ids[4] = -1  # A live query without keys.
        if indexed:
            # Distinct exact scores give one global top-k, sorted by ID.
            scores = torch.randperm(
                sum(lens),
                generator=torch.Generator(device=device).manual_seed(7),
                device=device,
            ).float()
            scores += 1
            ids.fill_(-1)
            for i, (lo, n) in enumerate(zip(offsets, lengths)):
                top = scores[lo : lo + n].topk(min(n, TOPK)).indices
                ids[i, : len(top)] = top.sort().values + lo
            tail.zero_()
        rows = len(ids) - narrow_q  # Metadata rows may exceed the query rows.
        ids = ids[:rows]
        original = ids.clone()
        gen = torch.Generator(device=device).manual_seed(6)
        q = torch.randn(rows, 1, DIM, generator=gen, device=device).to(FP8)
        q_bytes = q.view(torch.uint8)

        received, attended = [], []

        def gather(out, local):
            received.append((out.data_ptr(), len(out)))
            slot = local.view(torch.int32)[:, KV_LORA // 4].long()
            self.assertTrue((slot % 8 == rank).all().item())
            for peer, dst in enumerate(out.chunk(8)):
                dst.copy_(local if peer == rank else features[slot - rank + peer])

        def attend(*, q, kv_cache, indices, lengths, out=None, lse=None, **kwargs):
            cache_rows = kv_cache.view(torch.uint8).view(-1, DIM)
            self.assertEqual(kv_cache.data_ptr(), received[-1][0])
            self.assertTrue((indices < len(cache_rows)).all().item())
            o, o_lse = _nope_attention(
                q[:, 0, :KV_LORA].float(),
                cache_rows[:, :KV_LORA].view(FP8).float(),
                indices,
                lengths,
            )
            if out is None:
                return o.to(torch.bfloat16)[:, None], o_lse[:, None]
            # Grouped calls: kernel inputs aligned, the batch's packed plan.
            self.assertEqual(kwargs["plan_rows"], rows)
            self.assertEqual(lse.data_ptr() % 16, 0)
            self.assertEqual(lengths.data_ptr() % 16, 0)
            first = next(
                i
                for i in range(rows)
                if torch.equal(q_bytes[i : i + len(q)], q.view(torch.uint8))
            )
            attended.append((first, len(q)))
            out.copy_(o.to(torch.bfloat16)[:, None])
            lse.copy_(o_lse[:, None])
            return out, lse

        group = SimpleNamespace(all_gather_into_tensor=gather)
        outputs = {}
        # Unlimited, equal to the local rows, one row under it, and small groups:
        # (local rows per receive, query rows per attend) for each limit.
        cases = {
            None: ([local_rows], []),
            local_rows: ([local_rows], []),
            local_rows - 1: ([320, 75], [(0, 7), (7, 3)]),
            64: (
                [3, 64, 64, 64, 64, 61, 64, 11],
                [(0, 4)] + [(q_lo[2], 3)] * 5 + [(q_lo[3], 3)] * 2,
            ),
        }
        for window, (receives, attends) in cases.items():
            backend, batch = self._make_prefill(
                rank, lens, extend, rows_of_slots, window_rows=window
            )
            backend._prims_ts = SimpleNamespace(forward=attend)
            topk = ids
            if indexed:
                topk, index_calls = self._indexer_topk(
                    backend, batch, rank, lens, scores
                )
                self.assertTrue(torch.equal(topk.sort(1).values, ids.sort(1).values))
                groups = backend.forward_metadata.dcp_prefill_groups or ()
                spans = [(g.req_lo, g.req_hi) for g in groups] or [(0, len(lens))]
                self.assertEqual(index_calls, [tuple(lens[a:b]) for a, b in spans])
            snapshot = topk.clone()
            received.clear()
            attended.clear()
            with get_parallel().override(dcp_group=group):
                out = backend.forward_extend(
                    q,
                    q,
                    q,
                    layer,
                    batch,
                    save_kv_cache=False,
                    k_rope=q,
                    topk_indices=topk,
                )
            self.assertTrue(torch.equal(topk, snapshot))
            self.assertEqual([n // 8 for _, n in received], receives)
            self.assertEqual(len({ptr for ptr, _ in received}), 1)
            self.assertEqual(attended, attends)
            out = out.view(rows, KV_LORA).float()
            self.assertFalse(out.isnan().any().item())
            if not indexed:
                self.assertFalse(out[4].any().item())
            if not narrow_q:
                self.assertFalse(out[-1].any().item())  # DP padding row
            outputs[window] = out

        table = backend.req_to_token_pool.req_to_token
        logical = torch.cat([row[:n] for row, n in zip(table, lens)])
        valid = ~tail[:rows] & (original >= 0)
        slots = logical[original.clamp(0, len(logical) - 1).long()]
        keys = features[:, :KV_LORA].view(FP8).float()
        qf = q[:, 0, :KV_LORA].float()
        width = torch.full((rows,), TOPK, device=device)
        ref, _ = _nope_attention(qf, keys, torch.where(valid, slots, -1), width)

        def rel(a, b):
            return ((a - b).norm() / b.norm()).item()

        # BF16 rounding of each merged partial is the only expected difference.
        for window, out in outputs.items():
            self.assertLess(rel(out, ref), 1e-2, window)
        # Groups that fit attend exactly as the single receive does, up to the
        # summation order of top-k IDs the indexer may order differently.
        tol = dict(atol=1e-2, rtol=1e-2) if indexed else {}
        torch.testing.assert_close(outputs[local_rows - 1], outputs[None], **tol)
        torch.testing.assert_close(
            outputs[64][: q_lo[2]], outputs[None][: q_lo[2]], **tol
        )


class TestPrimsTsDcpLseBase(CustomTestCase):
    """Prims-TS partials carry a natural-log LSE, and the DCP combine picks the LSE
    base per DSA DCP mode; each mode must merge them base e or reject prims_ts."""

    def _combine_base_e(self, *, shards_index_k: bool, decode_backend: str) -> bool:
        exec_ = SimpleNamespace(
            kernel=SimpleNamespace(dsa_decode_backend=decode_backend)
        )
        with (
            mock.patch.object(
                forward_mla, "dsa_shards_index_k", return_value=shards_index_k
            ),
            mock.patch.object(forward_mla, "get_exec", return_value=exec_),
        ):
            return forward_mla.is_mla_dcp_lse_base_on_e("dsa")

    def test_sharded_index_k_merges_base_e(self):
        _validate_prims_ts_dcp(dcp_size=8, shards_index_k=True)
        self.assertTrue(
            self._combine_base_e(shards_index_k=True, decode_backend="prims_ts")
        )
        # trtllm-gen partials are base 2
        self.assertFalse(
            self._combine_base_e(shards_index_k=True, decode_backend="trtllm")
        )

    def test_replicated_index_k_rejects_prims_ts(self):
        # Replicated index-K (non-K3.1 DSA models) merges base 2 for every kernel.
        self.assertFalse(
            self._combine_base_e(shards_index_k=False, decode_backend="prims_ts")
        )
        with self.assertRaisesRegex(ValueError, "sharded index-K"):
            _validate_prims_ts_dcp(dcp_size=2, shards_index_k=False)
        # Without DCP there is no merge.
        _validate_prims_ts_dcp(dcp_size=1, shards_index_k=False)


class TestValidateDcpBackend(CustomTestCase):
    def test_both_phases_one_backend(self):
        common = dict(kimi_k31=True, use_fused_topk=True, use_topk_v2=True)
        for impl in ("flashmla_kv", "trtllm", "prims_ts"):
            _validate_dcp_backend(prefill_impl=impl, decode_impl=impl, **common)
        for prefill, decode in (
            ("flashmla_kv", "trtllm"),
            ("trtllm", "prims_ts"),
        ):
            with self.assertRaisesRegex(ValueError, "both flashmla_kv, both trtllm"):
                _validate_dcp_backend(
                    prefill_impl=prefill, decode_impl=decode, **common
                )


if __name__ == "__main__":
    unittest.main()
