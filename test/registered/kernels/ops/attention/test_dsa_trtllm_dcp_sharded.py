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

from sglang.kernels.ops.attention.mla_qk_prep import concat_and_cast_q_fp8_heads
from sglang.kernels.ops.kvcache.mla_buffer import set_mla_kv_buffer_cast_triton
from sglang.srt.environ import envs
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
    _validate_dcp_backend,
    _validate_prims_ts_dcp,
)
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

    def _make_prefill(self, rank, lens, extend):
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
        cache = slots.view(-1, 8)[:, rank, None].expand(-1, DIM // 4).contiguous()
        cache = cache.view(FP8)
        backend = object.__new__(DeepseekSparseAttnBackend)
        backend.device = device
        backend.attn_dcp_size, backend.attn_dcp_rank, backend.dcp_size = 8, rank, 1
        backend.physical_page_size, backend.real_page_span = PAGE, span
        backend.kv_cache_dim, backend.qk_rope_head_dim, backend.kv_lora_rank = (
            DIM,
            ROPE,
            KV_LORA,
        )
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
                self._check_prefill(rank, lens)

    def _check_prefill(self, rank, lens):
        device = "cuda"
        extend = [min(n, 3) for n in lens]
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
            self.assertEqual(kv_cache.data_ptr(), received[0].data_ptr())
            rows = kv_cache.view(torch.int32).reshape(-1, DIM // 4)
            self.assertEqual(len(rows), len(received[0]) + (-len(received[0]) % PAGE))
            self.assertFalse(rows[len(received[0]) :].any())
            self.assertTrue(torch.equal(lengths, visible.clamp_max(TOPK)))
            valid = ~tail & (original >= 0)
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
