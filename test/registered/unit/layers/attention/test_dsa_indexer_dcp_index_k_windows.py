"""Kimi-K3.1 sharded DCP prefill: the indexer gathers index K for the attention's
groups of whole requests and keeps global ragged top-k IDs. Collectives, the paged
pool read and the top-k kernel are CPU doubles of their contracts; logits use the
torch path."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import dsa_indexer
from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import plan_dcp_prefill_groups
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.layers.attention.dsa.prims_ts import (
    _EXACT_PLAN_MAX_ROWS,
    _plan_capacity,
)
from sglang.srt.layers.attention.dsa.utils import resolve_fp8_mqa_logits_fn
from sglang.srt.layers.dcp.layout import get_dcp_lens
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

DCP, HEADS, DIM, TOPK, PAGE = 8, 32, 128, 16, 64
FP8 = torch.float8_e4m3fn


class _IndexedCpu(torch.Tensor):
    # The indexer needs an indexed device; CPU tensors report index None.
    @property
    def device(self):
        return torch.device("cpu", 0)


class _Cluster:
    """Global index K of a batch, split by position over DCP ranks."""

    def __init__(self, lens, extend, seed):
        gen = torch.Generator().manual_seed(seed)
        self.lens, self.extend = lens, extend
        total, rows = sum(lens), sum(extend)
        # Small integers keep every logit exact, and ties are common.
        k = torch.randint(0, 4, (total, DIM), generator=gen).float()
        k[:, 8:] = 0
        self.k = k.to(FP8).view(torch.uint8)
        scale = torch.randint(1, 4, (total,), generator=gen).float() / 2
        self.scale = scale.view(torch.uint8).view(total, 4)
        q = torch.randint(0, 2, (rows + 2, HEADS, DIM), generator=gen).float()
        q[:, :, 8:] = 0
        self.q = q.to(FP8).as_subclass(_IndexedCpu)
        self.weights = torch.rand(rows + 2, HEADS, 1, generator=gen).round()
        self.starts = [sum(lens[:i]) for i in range(len(lens))]
        ks, ke = [], []
        for start, n, e in zip(self.starts, lens, extend):
            ks += [start] * e
            ke += [start + p for p in range(n - e + 1, n + 1)]
        self.ks = torch.tensor(ks, dtype=torch.int32)
        self.ke = torch.tensor(ke, dtype=torch.int32)
        self.gathers = []

    def local_rows(self, reqs, rank):
        idx = torch.cat(
            [
                torch.arange(start, start + n)[rank::DCP]
                for start, n in zip(self.starts[reqs], self.lens[reqs])
            ]
        )
        return self.k[idx], self.scale[idx]

    def global_rows(self, reqs):
        idx = torch.cat(
            [
                torch.arange(start, start + n)
                for start, n in zip(self.starts[reqs], self.lens[reqs])
            ]
        )
        return torch.cat([self.k[idx], self.scale[idx]], dim=-1)


class _Pool:
    """Paged index-K read: page_indices[i, 0] carries request i's batch index."""

    index_page_size = PAGE

    def __init__(self, cluster, rank, sharded):
        self.cluster, self.rank, self.sharded = cluster, rank, sharded
        self.reqs = None

    def get_index_k_scale_buffer(self, layer, seq_lens, pages, total, max_len):
        lo, hi = int(pages[0, 0]), int(pages[-1, 0]) + 1
        self.reqs = slice(lo, hi)
        lens = torch.tensor(self.cluster.lens[lo:hi])
        if self.sharded:
            lens = get_dcp_lens(lens, DCP, self.rank)
            k, s = self.cluster.local_rows(self.reqs, self.rank)
        else:
            k, s = self.cluster.global_rows(self.reqs).split([DIM, 4], dim=-1)
        assert torch.equal(seq_lens.cpu(), lens) and total == int(lens.sum())
        return k.contiguous(), s.contiguous()


def _ragged_topk(logits, topk, ks, ke_offset, topk_indices_offset_override):
    # The ragged kernel contract: the top-k of logits[i, ks : ks + len] plus
    # out_offsets - ks, -1 padded; ties go to the smaller column (canonical).
    out = torch.full((logits.shape[0], topk), -1, dtype=torch.int32)
    for i in range(logits.shape[0]):
        lo, n = int(ks[i]), int(ke_offset[i])
        order = torch.sort(logits[i, lo : lo + n], descending=True, stable=True)
        sel = order.indices[:topk].sort().values
        out[i, : sel.numel()] = sel + int(topk_indices_offset_override[i])
    return out


class TestDcpIndexKWindows(CustomTestCase):
    def setUp(self):
        self.enterContext(envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(True))
        resolve_fp8_mqa_logits_fn.cache_clear()
        self.addCleanup(resolve_fp8_mqa_logits_fn.cache_clear)

    def _run(
        self,
        cluster,
        rank,
        *,
        groups,
        tp=None,
        sharded=True,
        logits_budget=None,
    ):
        lens, extend = cluster.lens, cluster.extend
        rows = sum(extend)
        pool = _Pool(cluster, rank, sharded)
        table = torch.arange(len(lens), dtype=torch.int32)[:, None].repeat(1, 4)
        metadata = SimpleNamespace(
            attn_metadata=SimpleNamespace(
                dcp_prefill_groups=groups,
                topk_indices_offset=cluster.ks,
            ),
            get_logical_page_table=lambda: table,
            get_indexer_kvcache_range=lambda: (cluster.ks, cluster.ke),
            get_indexer_seq_len_cpu=lambda: torch.tensor(lens, dtype=torch.int32),
            get_indexer_seq_len=lambda: torch.tensor(lens, dtype=torch.int32),
            get_seqlens_expanded=lambda: cluster.ke - cluster.ks,
            get_token_to_batch_idx=lambda: torch.repeat_interleave(
                torch.arange(len(lens), dtype=torch.int32), torch.tensor(extend)
            ),
            # The unchunked call takes lengths and offsets from the metadata.
            topk_transform=lambda logits, topk, ks, ke_offset=None, **kw: _ragged_topk(
                logits,
                topk,
                ks,
                cluster.ke - cluster.ks if ke_offset is None else ke_offset,
                kw.get("topk_indices_offset_override", cluster.ks),
            ),
        )
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: True),
            seq_lens_cpu=torch.tensor(lens),
            extend_seq_lens_cpu=list(extend),
        )
        calls = []

        def gather(local, seq_lens_cpu):
            # Every rank sends its own shares of the same requests.
            ref_k, ref_s = cluster.local_rows(pool.reqs, rank)
            self.assertTrue(torch.equal(local, torch.cat([ref_k, ref_s], dim=-1)))
            calls.append(tuple(seq_lens_cpu.tolist()))
            return cluster.global_rows(pool.reqs)

        indexer = object.__new__(Indexer)
        indexer.index_topk = TOPK
        indexer.num_init_tokens = indexer.num_local_tokens = 0
        indexer.logits_with_pp_recv = False
        indexer._mqa_logits_budget_bytes = {0: 1 << 40}
        sent = []
        split = None
        if tp is not None:
            bounds = Indexer._indexer_tp_split_bounds(
                batch.seq_lens_cpu, extend, rows, tp
            )

            def all_gatherv(dst, *, sizes, output):
                self.assertEqual(dst.shape, (sizes[rank], TOPK))
                self.assertEqual(output.shape[0], rows)
                sent.append(dst.clone())

            group = SimpleNamespace(all_gatherv=all_gatherv)
            sizes = [b - a for a, b in zip(bounds[:-1], bounds[1:])]
            split = (group, bounds[rank], bounds[rank + 1], sizes)
        indexer._indexer_tp_split = lambda forward_batch, q_offset: split
        parallel = SimpleNamespace(attn_dcp_size=DCP, attn_dcp_rank=rank)
        with ExitStack() as stack:
            for name, value in (
                ("dsa_shards_index_k", lambda: sharded),
                ("get_parallel", lambda: parallel),
                ("get_token_to_kv_pool", lambda: pool),
                ("dcp_gather_request_rows", gather),
            ):
                stack.enter_context(mock.patch.object(dsa_indexer, name, value))
            if logits_budget is not None:
                # Force the existing row chunking inside each window.
                stack.enter_context(
                    mock.patch.object(
                        dsa_indexer,
                        "mqa_logits_should_chunk",
                        lambda **kw: (True, logits_budget),
                    )
                )
            out = indexer._get_topk_ragged(
                False, batch, 0, cluster.q, cluster.weights, metadata
            )
        return out.as_subclass(torch.Tensor), calls, sent

    def _reference(self, cluster):
        k = cluster.k.view(FP8)
        s = cluster.scale.view(torch.float32).squeeze(-1)
        rows = sum(cluster.extend)
        logits = resolve_fp8_mqa_logits_fn()(
            cluster.q[:rows].as_subclass(torch.Tensor),
            (k, s),
            cluster.weights[:rows].squeeze(-1),
            cluster.ks,
            cluster.ke,
            clean_logits=False,
        )
        return _ragged_topk(
            logits, TOPK, cluster.ks, cluster.ke - cluster.ks, cluster.ks
        )

    def _check(self, out, expected, rows):
        self.assertEqual(out.shape, (rows + 2, TOPK))
        self.assertTrue(torch.equal(out[:rows], expected))
        self.assertTrue((out[rows:] == -1).all())

    # A long request alone over budget, then tiny ones that leave ranks empty.
    CASES = (
        ([5, 70, 1, 30, 33, 2, 100, 1], [3, 10, 1, 8, 12, 2, 20, 1]),
        ([130, 1], [40, 1]),
        ([3, 9, 64, 7], [3, 9, 6, 7]),
    )

    def test_windows_keep_global_ids(self):
        for seed, (lens, extend) in enumerate(self.CASES):
            cluster = _Cluster(lens, extend, seed)
            expected = self._reference(cluster)
            plan = _plan(lens, extend, 8)
            self.assertGreater(len(plan), 1)
            for rank in (0, 3, 7):
                for budget in (None, 4096):
                    with self.subTest(lens=lens, rank=rank, logits_budget=budget):
                        out, calls, _ = self._run(
                            cluster, rank, groups=plan, logits_budget=budget
                        )
                        self._check(out, expected, sum(extend))
                        self.assertEqual(calls, _requests(lens, plan))

    def test_tp_split_every_rank_joins_every_gather(self):
        lens, extend = self.CASES[0]
        rows = sum(extend)
        cluster = _Cluster(lens, extend, 7)
        expected = self._reference(cluster)
        plan = _plan(lens, extend, 8)
        for budget in (None, 4096):
            sent, sequences, idle = [], set(), 0
            for rank in range(DCP):
                out, calls, rank_sent = self._run(
                    cluster, rank, groups=plan, tp=DCP, logits_budget=budget
                )
                self.assertTrue((out[rows:] == -1).all())
                sequences.add(tuple(calls))
                sent += rank_sent
                lo, hi = Indexer._indexer_tp_split_bounds(
                    torch.tensor(lens), extend, rows, DCP
                )[rank : rank + 2]
                idle += sum(1 for g in plan if g.q_hi <= lo or g.q_lo >= hi)
            self.assertEqual(sequences, {tuple(_requests(lens, plan))})
            self.assertGreater(idle, 0)
            self.assertTrue(torch.equal(torch.cat(sent), expected))

    def test_fallbacks_gather_once(self):
        lens, extend = self.CASES[0]
        cluster = _Cluster(lens, extend, 11)
        expected = self._reference(cluster)
        rows = sum(extend)
        # No limit, or the whole batch fits: one gather.
        for limit in (None, 35):
            with self.subTest(limit=limit):
                plan = _plan(lens, extend, limit)
                self.assertIsNone(plan)
                out, calls, _ = self._run(cluster, 7, groups=plan)
                self._check(out, expected, rows)
                self.assertEqual(calls, [tuple(lens)])
        out, calls, _ = self._run(
            cluster, 7, groups=_plan(lens, extend, 8), sharded=False
        )
        self._check(out, expected, rows)
        self.assertEqual(calls, [])

    def test_plan(self):
        # Local rows per rank: [1, 9, 1, 4, 5, 1, 13, 1], 35 in all.
        lens, extend = self.CASES[0]
        plan = _plan(lens, extend, 8)
        self.assertEqual(
            [(g.req_lo, g.req_hi) for g in plan],
            [(0, 1), (1, 2), (2, 4), (4, 6), (6, 7), (7, 8)],
        )
        self.assertEqual(
            [(g.local_lo, g.local_rows) for g in plan],
            [(0, 1), (1, 9), (10, 5), (15, 6), (21, 13), (34, 1)],
        )
        for g in plan:
            self.assertEqual(
                (g.q_lo, g.q_hi), (sum(extend[: g.req_lo]), sum(extend[: g.req_hi]))
            )
            self.assertEqual(g.kv_lo, sum(lens[: g.req_lo]))
        self.assertIsNone(_plan(lens, extend, None))
        self.assertIsNone(_plan(lens, extend, 35))
        self.assertEqual(len(_plan(lens, extend, 34)), 2)
        # A request without queries keeps its rows and an empty query range.
        plan = _plan([16, 9, 16], [2, 0, 1], 2)
        self.assertEqual(
            [(g.q_lo, g.q_hi, g.local_lo, g.local_rows) for g in plan],
            [(0, 2, 0, 2), (2, 2, 2, 2), (2, 3, 4, 2)],
        )


class TestPrimsTsPlanCapacity(CustomTestCase):
    def test_group_slices_share_the_batch_plan(self):
        # Small eager batches plan exactly; larger ones share power-of-two plans.
        self.assertIsNone(_plan_capacity(_EXACT_PLAN_MAX_ROWS))
        self.assertEqual(_plan_capacity(_EXACT_PLAN_MAX_ROWS + 1), 2048)
        # Any slice of a 3000-row batch, even one row, uses the batch's plan.
        for rows in (1, 5, 3000):
            self.assertEqual(_plan_capacity(rows, plan_rows=3000), 4096)
        self.assertEqual(_plan_capacity(3, plan_rows=24), 32)


def _plan(lens, extend, max_local_rows):
    return plan_dcp_prefill_groups(
        seq_lens=lens, extend_lens=extend, dcp_size=DCP, max_local_rows=max_local_rows
    )


def _requests(lens, plan):
    return [tuple(lens[g.req_lo : g.req_hi]) for g in plan]


if __name__ == "__main__":
    unittest.main()
