"""--pp-min-chunked-prefill-size uses the small PP prefill chunk unless a
pending request, waiting or being chunked, has a full chunk of uncached tokens.
Waiting requests are probed about once while they wait: later steps read their
uncached hint."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.configs.model_config import ModelImpl
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import empty_request_lists
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_MOD = "sglang.srt.managers.scheduler"


def _req(input_len, matched, prefix_len=0, hint=None):
    return SimpleNamespace(
        owner_list=None,
        bidir_prefix_len=-1,
        seqlen=input_len,
        num_matched_prefix_tokens=matched,
        prefix_len=prefix_len,
        pp_uncached_hint=hint,
    )


def _scheduler(
    waiting, min_chunk=4096, chunked_req=None, policy_matched=True, overhead=None
):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.pp_min_chunked_prefill_size = min_chunk
    scheduler.pp_chunk_overhead_tokens = overhead
    scheduler._pp_pending_tokens = 0
    scheduler._pp_held_chunk = 0
    scheduler._pp_dip_steps = 0
    scheduler.page_size = 64
    scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    if chunked_req is not None:
        move([chunked_req], scheduler.chunked_reqs)
    scheduler.waiting_queue = waiting
    scheduler.tree_cache = None
    scheduler.schedule_planner = SimpleNamespace(
        waiting_queue_prefix_matched=lambda q: policy_matched
    )
    return scheduler


def _chunk(waiting, chunk=16384, pp_size=8, **kwargs):
    scheduler = _scheduler(waiting, **kwargs)
    parallel = SimpleNamespace(pp_size=pp_size)
    with patch(f"{_MOD}.get_parallel", return_value=parallel):
        return scheduler._pp_chunk_size_for_pending(chunk)


class _FakeTree:
    """Stands in for peek_uncached_tokens: answers from a per-request table of
    cached tokens and counts the probes. It never touches the request's match
    fields, as the real probe never changes cache or request state."""

    def __init__(self, cached):
        self.cached = cached
        self.calls = 0

    def peek(self, req, tree_cache):
        self.calls += 1
        cached = self.cached[id(req)]
        if cached is None:
            return None
        return max(1, req.seqlen - cached)


def _chunk_unmatched(waiting, tree, chunk=16384, **kwargs):
    scheduler = _scheduler(waiting, policy_matched=False, **kwargs)
    parallel = SimpleNamespace(pp_size=8)
    with (
        patch(f"{_MOD}.get_parallel", return_value=parallel),
        patch(f"{_MOD}.peek_uncached_tokens", side_effect=tree.peek),
    ):
        return scheduler._pp_chunk_size_for_pending(chunk)


class TestPPChunkByPending(CustomTestCase):
    def test_high_hit_batch_uses_small_chunk(self):
        # bs4 x 128K at 95% hit: 6554 uncached tokens each.
        waiting = [_req(131072, 124518) for _ in range(4)]
        self.assertEqual(_chunk(waiting), 4096)
        self.assertEqual(_chunk(waiting, min_chunk=1024), 1024)
        # Many short requests still use the small chunk, whatever their total.
        waiting = [_req(32768, 26214) for _ in range(64)]
        self.assertEqual(_chunk(waiting), 4096)

    def test_large_prefill_keeps_full_chunk(self):
        self.assertEqual(_chunk([_req(1040000, 0)]), 16384)
        # Cold 32K requests have more uncached tokens than a chunk.
        self.assertEqual(_chunk([_req(32768, 0) for _ in range(3)]), 16384)
        # One cold request among high-hit ones keeps the full chunk too.
        waiting = [_req(32768, 31130), _req(32768, 0), _req(32768, 31130)]
        self.assertEqual(_chunk(waiting), 16384)

    def test_long_chunked_req_keeps_full_chunk(self):
        long_req = _req(262144, 0, prefix_len=262144 - 40000)
        self.assertEqual(_chunk([], chunked_req=long_req), 16384)
        tail = _req(262144, 0, prefix_len=262144 - 10000)
        self.assertEqual(_chunk([], chunked_req=tail), 4096)

    def test_new_requests_are_probed_once(self):
        waiting = [_req(32768, 0) for _ in range(64)]
        tree = _FakeTree({id(r): 31130 for r in waiting})
        self.assertEqual(_chunk_unmatched(waiting, tree), 4096)
        self.assertEqual(tree.calls, 64)
        self.assertEqual(waiting[0].pp_uncached_hint, 1638)
        # The next step reads the hints and probes nothing.
        self.assertEqual(_chunk_unmatched(waiting[8:], tree), 4096)
        self.assertEqual(tree.calls, 64)

    def test_long_hint_is_probed_again(self):
        # Matched cold, then its prefix was cached: the long hint is rechecked.
        cached = _req(32768, 0, hint=32768)
        short = _req(32768, 0, hint=1638)
        tree = _FakeTree({id(cached): 31130})
        self.assertEqual(_chunk_unmatched([cached, short], tree), 4096)
        self.assertEqual((tree.calls, cached.pp_uncached_hint), (1, 1638))
        # A request that is still cold keeps the full chunk after one probe.
        cold = _req(32768, 0, hint=32768)
        tree = _FakeTree({id(cold): 0})
        self.assertEqual(_chunk_unmatched([short, cold, short], tree), 16384)
        self.assertEqual(tree.calls, 1)

    def test_unsupported_probe_keeps_full_chunk(self):
        waiting = [_req(32768, 0) for _ in range(4)]
        tree = _FakeTree({id(r): None for r in waiting})
        self.assertEqual(_chunk_unmatched(waiting, tree), 16384)
        self.assertEqual(tree.calls, 1)
        self.assertIsNone(waiting[0].pp_uncached_hint)

    def test_admission_restores_full_chunk_for_stale_hint(self):
        scheduler = _scheduler([])
        # The hint said 1638 tokens, but the admission match found none cached.
        req = _req(32768, 0, hint=1638)
        adder = SimpleNamespace(rem_chunk_tokens=4096 - 1638)
        chunk = scheduler._pp_restore_full_chunk(req, adder, 4096, 16384)
        self.assertEqual((chunk, adder.rem_chunk_tokens), (16384, 16384 - 1638))
        self.assertEqual(req.pp_uncached_hint, 32768)
        # A short request, or a batch that already has the full chunk, is kept.
        adder = SimpleNamespace(rem_chunk_tokens=4096)
        hit = _req(32768, 31130)
        self.assertEqual(
            scheduler._pp_restore_full_chunk(hit, adder, 4096, 16384), 4096
        )
        self.assertEqual(adder.rem_chunk_tokens, 4096)
        cold = _req(32768, 0)
        self.assertEqual(
            scheduler._pp_restore_full_chunk(cold, adder, 16384, 16384), 16384
        )
        self.assertEqual(adder.rem_chunk_tokens, 4096)


class TestPPChunkByLoad(CustomTestCase):
    """--pp-chunk-overhead-tokens sizes the chunk from the total pending
    uncached tokens U: 1500 tokens of overhead at pp4 moves from 4K to 8K at
    U = 2 * 3 * 4096^2 / 1500 (67109) and from 8K to 16K at 268436."""

    def _load(self, waiting, **kwargs):
        return _chunk(waiting, pp_size=4, overhead=1500, **kwargs)

    def test_chunk_follows_total_load(self):
        self.assertEqual(self._load([_req(8192, 0)]), 4096)
        self.assertEqual(self._load([_req(67108, 0)]), 4096)
        self.assertEqual(self._load([_req(67109, 0)]), 8192)
        self.assertEqual(self._load([_req(131000, 0)]), 8192)
        self.assertEqual(self._load([_req(131000, 0), _req(131000, 0)]), 8192)
        self.assertEqual(self._load([_req(524000, 0)]), 16384)
        # Many mostly cached requests add up: 32 x 13100 uncached tokens.
        waiting = [_req(131000, 117900) for _ in range(32)]
        self.assertEqual(self._load(waiting), 16384)
        self.assertEqual(self._load(waiting[:8]), 8192)
        self.assertEqual(self._load(waiting[:1]), 4096)

    def test_chunked_req_keeps_its_size(self):
        # Admitted with 131000 uncached tokens: 8K to the end of its prefill.
        req = _req(131000, 0, prefix_len=131000 - 20000, hint=131000)
        self.assertEqual(self._load([], chunked_req=req), 8192)
        # Without a hint the rest is all that is known.
        req = _req(1040000, 0, prefix_len=1040000 - 300000)
        self.assertEqual(self._load([], chunked_req=req), 16384)
        req.prefix_len = 1040000 - 20000
        self.assertEqual(self._load([], chunked_req=req), 4096)
        # Waiting requests add to the chunked request's load.
        self.assertEqual(self._load([_req(65536, 0)], chunked_req=req), 8192)

    def test_sum_stops_at_the_full_chunk(self):
        waiting = [_req(524000, 0)] + [_req(32768, 0) for _ in range(8)]
        tree = _FakeTree({id(r): 0 for r in waiting})
        scheduler = _scheduler(waiting, policy_matched=False, overhead=1500)
        with (
            patch(f"{_MOD}.get_parallel", return_value=SimpleNamespace(pp_size=4)),
            patch(f"{_MOD}.peek_uncached_tokens", side_effect=tree.peek),
        ):
            self.assertEqual(scheduler._pp_chunk_size_for_pending(16384), 16384)
        self.assertEqual(tree.calls, 1)

    def test_dip_keeps_the_larger_chunk(self):
        # Two 131K requests at a time: between one prefill's end and the next
        # request only one is pending, which alone would take 8K chunks
        # (2000 tokens of overhead: 8K up to 201327 pending, 16K above).
        scheduler = _scheduler([], overhead=2000)
        two = [_req(131000, 0), _req(131000, 0)]
        one = two[:1]

        def size(waiting):
            scheduler.waiting_queue = waiting
            with patch(f"{_MOD}.get_parallel", return_value=SimpleNamespace(pp_size=4)):
                return scheduler._pp_chunk_size_for_pending(16384)

        self.assertEqual(size(two), 16384)
        self.assertEqual([size(one) for _ in range(16)], [16384] * 16)
        self.assertEqual(size(two), 16384)
        # A lasting drop shrinks the chunk after 4 steps per stage.
        self.assertEqual([size(one) for _ in range(17)], [16384] * 16 + [8192])
        self.assertEqual(size(one), 8192)

    def test_admission_adds_undercounted_tokens(self):
        scheduler = _scheduler([], overhead=1500)
        scheduler._pp_pending_tokens = 13100
        # The hint said 13100 uncached tokens; the admission match found 131000.
        req = _req(131000, 0, hint=13100)
        adder = SimpleNamespace(rem_chunk_tokens=4096)
        with patch(f"{_MOD}.get_parallel", return_value=SimpleNamespace(pp_size=4)):
            chunk = scheduler._pp_restore_full_chunk(req, adder, 4096, 16384)
        self.assertEqual((chunk, adder.rem_chunk_tokens), (8192, 8192))
        self.assertEqual(scheduler._pp_pending_tokens, 131000)


def _prompt(length, token=1, **kwargs):
    return Req(
        str(token),
        "",
        array("q", [token]) * length,
        SamplingParams(max_new_tokens=1),
        **kwargs,
    )


def _topology(stages=4, minimum=4096, overhead=None):
    return published_topology(
        pp_size=stages,
        pp_max_micro_batch_size=8,
        chunked_prefill_size=16384,
        pp_min_chunked_prefill_size=minimum,
        pp_chunk_overhead_tokens=overhead,
    )


def _admission_scheduler():
    s = _scheduler([])
    empty_request_lists(s)
    s.model_config = SimpleNamespace(
        is_multimodal=False,
        _resolved_model_impl=ModelImpl.SGLANG,
        token_id_vocab_size=128,
    )
    s.page_size = 64
    s.init_chunked_prefill()
    s.dynamic_chunk_sizer = None
    s.truncation_align_size = None
    s.grammar_manager.has_waiting_grammars = lambda: False
    s.enable_priority_scheduling = s.enable_priority_preemption = False
    s.enable_hierarchical_cache = s.enable_hicache_storage = s.enable_lmcache = False
    s.enable_lora = s.enable_unified_cache_external_linker = s.is_hybrid_swa = False
    s.schedule_low_priority_values_first = False
    s.schedule_policy = "fcfs"
    s.processed_tokens_counter = 0
    s.tree_cache = RadixCache.create_simulated(page_size=s.page_size)
    s.init_schedule_planner()
    s.min_free_slots_delayer = s.prefill_delayer = None
    s.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(attn_backend=None, prefill_aware_swa=False)
    )
    s.token_to_kv_pool_allocator = PagedTokenToKVPoolAllocator(
        size=1 << 20,
        page_size=s.page_size,
        dtype=torch.float16,
        device="cpu",
        kvcache=None,
        need_sort=False,
    )
    s.req_to_token_pool = SimpleNamespace(available_size=lambda: 8, device="cpu")
    s.beam_coordinator = SimpleNamespace(
        pending_member_rows=lambda batch: 0, pending_member_rows_of=lambda reqs: 0
    )
    s.new_token_ratio_tracker = SimpleNamespace(current=1.0)
    s.max_prefill_tokens = 16384
    s.priority_scheduling_preemption_threshold = 0
    s.max_prefill_bs = s.max_running_requests = 8
    s.spec_algorithm = SpeculativeAlgorithm.NONE
    s.invariant_checker = Mock()
    s.sampling_params_pool = Mock()
    s.load_inquirer = SimpleNamespace(_get_num_pending_tokens=lambda **kwargs: 0)
    return s


class TestPPChunkAdmission(CustomTestCase):
    def _run(self, s, *waiting):
        move(waiting, s.waiting_queue)
        sizes = []

        def new_adder(*args, **kwargs):
            adder = PrefillAdder(*args, **kwargs)
            sizes.append(adder.rem_chunk_tokens)
            return adder

        # Run ranking, matching, admission and ownership transitions. Stop
        # short of materializing device rows for the selected batch.
        with (
            patch.object(s, "get_prefill_adder_class", return_value=new_adder),
            patch.object(ScheduleBatch, "prepare_for_extend"),
        ):
            plan = s.get_new_batch_prefill(ScheduleBatch(reqs=[]))
        self.assertEqual(len(sizes), 1)
        self.assertIsNotNone(plan.batch_to_run)
        return sizes[0], plan.batch_to_run

    def test_pp_size_and_flag_gate_the_admission_budget(self):
        for stages, minimum, expected in (
            (4, 4096, 4096),
            (1, 4096, 16384),
            (4, None, 16384),
        ):
            with (
                self.subTest(stages=stages, minimum=minimum),
                _topology(stages, minimum),
            ):
                s = _admission_scheduler()
                req = _prompt(8192)
                with patch.object(
                    s.tree_cache, "supports_fast_match_prefix", return_value=True
                ):
                    size, batch = self._run(s, req)
                self.assertEqual(size, expected)
                self.assertEqual(req.extend_end, min(expected, 8192))
                if expected == 4096:
                    self.assertIs(batch.chunked_req, req)
                    self.assertIs(req.owner_list, s.chunked_reqs)
                else:
                    self.assertIsNone(batch.chunked_req)
                    self.assertIs(req.owner_list, s.prefill_launched_reqs)

    def test_load_boundary_after_a_real_prefix_match(self):
        with _topology(overhead=1500):
            for uncached, expected in ((67108, 4096), (67109, 8192)):
                with self.subTest(uncached=uncached):
                    s = _admission_scheduler()
                    req = _prompt(uncached + 256)
                    s.tree_cache.insert(
                        InsertParams(key=RadixKey(req.origin_input_ids[:256]))
                    )
                    with patch.object(
                        s.tree_cache, "supports_fast_match_prefix", return_value=True
                    ):
                        size, batch = self._run(s, req)
                    self.assertEqual(
                        (size, req.prefix_len, req.extend_len),
                        (expected, 256, expected),
                    )
                    self.assertIs(batch.chunked_req, req)
                    self.assertEqual(req.pp_uncached_hint, uncached)
                    req.reset_for_retract()
                    self.assertIsNone(req.pp_uncached_hint)

    def test_repricing_preserves_rows_already_admitted(self):
        with _topology(overhead=1500):
            s = _admission_scheduler()
            head, stale = _prompt(1024), _prompt(70000, 2)
            stale.pp_uncached_hint = 512
            with patch.object(s.tree_cache, "peek_prefix_len", return_value=0) as peek:
                size, batch = self._run(s, head, stale)
            self.assertEqual(peek.call_count, 1)
            self.assertEqual(size, 4096)
            self.assertEqual(batch.reqs, [head, stale])
            self.assertEqual((head.extend_len, stale.extend_len), (1024, 7168))
            self.assertIs(stale.owner_list, s.chunked_reqs)
            self.assertEqual(stale.pp_uncached_hint, 70000)
            self.assertEqual(s._pp_pending_tokens, 71024)

    def test_continuation_respects_the_dynamic_ceiling_and_held_row(self):
        with _topology(overhead=1500):
            s = _admission_scheduler()
            req = _prompt(8192)
            req.prefix_len = 4096
            req.kv.req_pool_idx = 0
            req.pp_uncached_hint = 8192
            move([req], s.chunked_reqs)
            s.dynamic_chunk_sizer = Mock()
            s.dynamic_chunk_sizer.predict.return_value = 2048
            size, batch = self._run(s)
            self.assertEqual((size, req.extend_end), (2048, 6144))
            self.assertIs(batch.chunked_req, req)
            self.assertIs(req.owner_list, s.chunked_reqs)
            self.assertEqual(req.pp_uncached_hint, 8192)

    def test_short_budget_does_not_strand_an_indivisible_prompt(self):
        with _topology():
            s = _admission_scheduler()
            req = _prompt(8192, bidir_prefix_len=2048)
            with patch.object(s.tree_cache, "peek_prefix_len", return_value=0):
                size, batch = self._run(s, req)
            self.assertEqual((size, req.extend_end), (4096, 8192))
            self.assertIsNone(batch.chunked_req)
            self.assertIs(req.owner_list, s.prefill_launched_reqs)

    def test_binary_hint_recovery_keeps_the_cut_grid(self):
        with _topology():
            s = _admission_scheduler()
            s.truncation_align_size = 1024
            s.check_truncation_align_fits_chunk()
            head, stale = _prompt(256), _prompt(32768, 2)
            stale.pp_uncached_hint = 1024
            with patch.object(s.tree_cache, "peek_prefix_len", return_value=0):
                size, batch = self._run(s, head, stale)
            # The first 256 tokens are already charged. The 16128 remaining
            # tokens allow a 15360-token cut, keeping the same 1024 grid.
            self.assertEqual(
                (size, head.extend_len, stale.extend_len), (4096, 256, 15360)
            )
            self.assertIs(batch.chunked_req, stale)
            self.assertIs(head.owner_list, s.prefill_launched_reqs)
            self.assertIs(stale.owner_list, s.chunked_reqs)

    def test_small_pp_chunk_below_truncation_grid_is_rejected(self):
        with _topology(minimum=2048):
            s = _admission_scheduler()
            s.truncation_align_size = 4096
            with self.assertRaisesRegex(ValueError, "--pp-min-chunked-prefill-size"):
                s.check_truncation_align_fits_chunk()


if __name__ == "__main__":
    unittest.main()
