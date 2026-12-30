import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.dllm.mixin.scheduler import DllmManager, SchedulerDllmMixin
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import CacheAwarePolicy, SchedulePolicy
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_req(rid, origin_input_text, origin_input_ids, sampling_params=None, **kwargs):
    if sampling_params is None:
        sampling_params = SamplingParams()
    return Req(
        rid,
        origin_input_text,
        array("q", origin_input_ids),
        sampling_params,
        **kwargs,
    )


class TestSchedulePolicyHRRN(CustomTestCase):
    def test_calc_priority_hrrn(self):
        """For equal positive waits, less uncached work gives a higher ratio."""
        tree_cache = RadixCache.create_simulated()

        r_short = _make_req("short", "a", [1])
        r_long = _make_req("long", "a" * 10, list(range(10)))
        r_aged = _make_req("aged", "a" * 3, [1, 2, 3])

        # Fresh reqs arrived with the counter still at 0.
        r_short.arrival_processed_tokens = 0
        r_long.arrival_processed_tokens = 0
        r_aged.arrival_processed_tokens = 0

        waiting_queue = [r_long, r_aged, r_short]

        policy = SchedulePolicy(
            policy="hrrn",
            tree_cache=tree_cache,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        # processed_tokens=1000 -> waited_tokens is 1000 for every req here.
        # Ratios: short = 1000/1 = 1000; aged = 1000/3 ~= 333; long = 1000/10 = 100.
        # Highest ratio first -> short, aged, long.
        waiting_queue = policy.calc_priority(waiting_queue, processed_tokens=1000)

        self.assertEqual(waiting_queue[0].rid, "short")
        self.assertEqual(waiting_queue[1].rid, "aged")
        self.assertEqual(waiting_queue[2].rid, "long")

    def test_hrrn_ties_prefer_less_uncached_work(self):
        """A smaller RID must not put a large prefill ahead of a tied short one."""
        cold = _make_req("a", "x" * 80, range(80))
        cached = _make_req("b", "y" * 100, range(100))
        cached.num_matched_prefix_tokens = 90

        # The longer prompt needs only 10 tokens of work. Tie both requests
        # on arrival and again with different waits but equal positive ratios.
        for ratio in (0, 1):
            with self.subTest(ratio=ratio):
                cold.arrival_processed_tokens = 100 - ratio * 80
                cached.arrival_processed_tokens = 100 - ratio * 10
                queue = [cold, cached]
                SchedulePolicy._sort_by_hrrn(queue, set(), processed_tokens=100)
                self.assertEqual([r.rid for r in queue], ["b", "a"])

    def test_dllm_hrrn_ages_requests_between_admissions(self):
        """With one dLLM slot, a fresh short request must not keep winning
        after the long request has waited through a prefill."""
        scheduler = SchedulerDllmMixin()
        scheduler.enable_priority_preemption = False
        scheduler.get_num_allocatable_reqs = lambda running_bs: 1
        scheduler.dllm_config = SimpleNamespace(max_running_requests=1)
        scheduler.dllm_manager = DllmManager(scheduler.dllm_config, abort=self.fail)
        scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
        scheduler.policy = SchedulePolicy(
            policy="hrrn",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=False,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        running = SimpleNamespace(reqs=[], batch_is_full=False)
        long_req = _make_req("long", "x" * 100, range(100))
        scheduler.waiting_queue.join([long_req])

        # Exercise admission into the dLLM manager without allocating KV or a batch.
        with (
            patch.object(
                scheduler,
                "_create_dllm_prefill_adder",
                return_value=SimpleNamespace(can_run_list=[]),
            ),
            patch.object(scheduler, "_process_dllm_batches"),
        ):
            for counter, expected in [(0, "short0"), (8, "long")]:
                scheduler.processed_tokens_counter = counter
                fresh = _make_req(f"short{counter}", "y" * 8, range(100, 108))
                fresh.arrival_processed_tokens = counter
                scheduler.waiting_queue.join([fresh])
                scheduler.get_new_batch_dllm(running)
                admitted = scheduler.dllm_manager.waiting_queue.take()
                self.assertEqual([req.rid for req in admitted], [expected])

    def test_calc_priority_hrrn_aging_overtakes_short(self):
        """A long request that has waited enough should overtake a
        just-arrived short request."""
        tree_cache = RadixCache.create_simulated()

        r_long_old = _make_req("long_old", "a" * 100, list(range(100)))
        r_short_new = _make_req("short_new", "a", [1])

        # long_old arrived at counter=0 and has been waiting; short_new
        # just arrived (its snapshot equals the current counter).
        r_long_old.arrival_processed_tokens = 0
        r_short_new.arrival_processed_tokens = 100000

        waiting_queue = [r_short_new, r_long_old]

        policy = SchedulePolicy(
            policy="hrrn",
            tree_cache=tree_cache,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        # processed_tokens=100000 -> long_old.waited = 100000, ratio = 100000/100 = 1000.
        #                            short_new.waited = 0, ratio = 0.
        # long_old should now be first.
        waiting_queue = policy.calc_priority(waiting_queue, processed_tokens=100000)

        self.assertEqual(waiting_queue[0].rid, "long_old")
        self.assertEqual(waiting_queue[1].rid, "short_new")

    def test_calc_priority_hrrn_cached_length_affects_order(self):
        """Cached prefix length shortens uncached, so reqs with the same input
        length can sort differently by HRRN. Also verifies the RID tie-break
        for requests with equal ratios and equal uncached lengths.

        Uses _sort_by_hrrn directly to bypass the prefix-match pass inside
        calc_priority, which would overwrite num_matched_prefix_tokens.
        """
        r_more_cached = _make_req("a", "x" * 100, list(range(100)))
        r_less_cached = _make_req("b", "x" * 100, list(range(100)))
        r_tie = _make_req("c", "x" * 100, list(range(100)))

        # r_more_cached: 90 cached -> uncached = 10 -> ratio = 1000 / 10 = 100.
        # r_less_cached:  0 cached -> uncached = 100 -> ratio = 1000 / 100 = 10.
        # r_tie:          0 cached -> uncached = 100 -> ratio = 1000 / 100 = 10 (ties with r_less_cached; rid "b" < "c").
        r_more_cached.num_matched_prefix_tokens = 90
        r_less_cached.num_matched_prefix_tokens = 0
        r_tie.num_matched_prefix_tokens = 0
        r_more_cached.arrival_processed_tokens = 0
        r_less_cached.arrival_processed_tokens = 0
        r_tie.arrival_processed_tokens = 0

        waiting_queue = [r_tie, r_less_cached, r_more_cached]
        SchedulePolicy._sort_by_hrrn(waiting_queue, set(), processed_tokens=1000)

        self.assertEqual(waiting_queue[0].rid, "a")
        self.assertEqual(waiting_queue[1].rid, "b")
        self.assertEqual(waiting_queue[2].rid, "c")


class TestShortestPrefillFirst(CustomTestCase):
    def setUp(self):
        self.policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )

    def make_req(self, rid, uncached, *, cached=0, arrived=0):
        req = _make_req(rid, "", list(range(uncached + cached)))
        req.full_untruncated_fill_ids = req.origin_input_ids[:]
        req.num_matched_prefix_tokens = cached
        req.prefix_len = cached
        req.time_stats.wait_queue_entry_time = arrived
        return req

    def test_calc_priority_uses_uncached_work(self):
        cached = self.make_req("cached", 16, cached=4096)
        short = self.make_req("short", 32)
        long = self.make_req("long", 1024)
        queue = [long, short, cached]
        with patch.object(self.policy, "_compute_prefix_matches", return_value=set()):
            queue = self.policy.calc_priority(queue)
        self.assertEqual([req.rid for req in queue], ["cached", "short", "long"])

    def test_equal_work_uses_arrival_time(self):
        older = self.make_req("z", 32, arrived=1)
        newer = self.make_req("a", 32, arrived=2)
        queue = [newer, older]
        self.policy._sort_by_shortest_prefill(queue, set())
        self.assertEqual(queue, [older, newer])

    def test_duplicate_prefix_is_deprioritized(self):
        duplicate = self.make_req("duplicate", 1)
        other = self.make_req("other", 1024)
        queue = [duplicate, other]
        with patch.object(
            self.policy, "_compute_prefix_matches", return_value={duplicate.rid}
        ):
            queue = self.policy.calc_priority(queue)
        self.assertEqual(queue, [other, duplicate])

    def test_retracted_output_is_part_of_uncached_work(self):
        replay = self.make_req("replay", 16, cached=1024)
        replay.output_ids.extend([0] * 64)
        short = self.make_req("short", 32)
        queue = [replay, short]
        self.policy._sort_by_shortest_prefill(queue, set())
        self.assertEqual(queue, [short, replay])

    def test_chunk_limit_reserves_complete_short_prefills(self):
        continuation = self.make_req("continuation", 16384)
        waiting = [self.make_req("a", 512), self.make_req("b", 1024)]
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(continuation, waiting, 4096, 256),
            2560,
        )

    def test_reservation_rounds_to_pages_and_keeps_continuation_progress(self):
        continuation = self.make_req("continuation", 16384)
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(
                continuation, [self.make_req("short", 257)], 4096, 256
            ),
            3584,
        )
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(
                continuation, [self.make_req("short", 3840)], 4096, 256
            ),
            256,
        )

    def test_no_reservation_when_request_cannot_fit_or_is_not_shorter(self):
        continuation = self.make_req("continuation", 8192)
        for waiting, budget in [
            ([], 4096),
            ([self.make_req("same", 8192)], 4096),
            ([self.make_req("too-large", 4096)], 4096),
            ([self.make_req("short", 1)], 256),
        ]:
            with self.subTest(budget=budget, waiting=[req.rid for req in waiting]):
                self.assertIsNone(
                    self.policy.shortest_prefill_chunk_limit(
                        continuation, waiting, budget, 256
                    )
                )

    def test_other_policy_keeps_normal_chunk_limit(self):
        self.policy.policy = CacheAwarePolicy.HRRN
        self.assertIsNone(
            self.policy.shortest_prefill_chunk_limit(
                self.make_req("continuation", 8192),
                [self.make_req("short", 512)],
                4096,
                256,
            )
        )


class TestHRRNPrefillChunkLimit(CustomTestCase):
    def make_policy(self):
        return SchedulePolicy(
            policy="hrrn",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            enable_hrrn_prefill_chunk_limit=True,
        )

    def make_req(self, rid, uncached):
        req = _make_req(rid, "", list(range(uncached)))
        req.full_untruncated_fill_ids = req.origin_input_ids[:]
        req.num_matched_prefix_tokens = 0
        req.prefix_indices = []
        return req

    def test_flag_enables_reservation(self):
        continuation = self.make_req("continuation", 16384)
        waiting = [self.make_req("a", 512), self.make_req("b", 1024)]
        self.assertEqual(
            self.make_policy().shortest_prefill_chunk_limit(
                continuation, waiting, 4096, 256
            ),
            2560,
        )

    def test_long_head_in_hrrn_order_blocks_reservation(self):
        # An aged long request at the head goes first under HRRN; do not
        # reserve for the shorter ones queued behind it.
        continuation = self.make_req("continuation", 8192)
        waiting = [self.make_req("aged-long", 16384), self.make_req("short", 256)]
        self.assertIsNone(
            self.make_policy().shortest_prefill_chunk_limit(
                continuation, waiting, 4096, 256
            )
        )

    def test_hrrn_keeps_half_of_the_chunk_for_the_continuation(self):
        # HRRN aging never ranks the chunked request, so a stream of short
        # requests must not squeeze it below half a chunk; SPF keeps one page.
        continuation = self.make_req("continuation", 65536)
        waiting = [self.make_req(f"s{i}", 512) for i in range(8)]
        spf = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        self.assertEqual(
            self.make_policy().shortest_prefill_chunk_limit(
                continuation, waiting, 4096, 256
            ),
            2048,
        )
        self.assertEqual(
            spf.shortest_prefill_chunk_limit(continuation, waiting, 4096, 256), 512
        )

    def test_reservation_stops_at_admittable_requests(self):
        # Rows or state slots that are not free must not hold back the
        # continuation; reserved budget nobody can use is lost for the batch.
        continuation = self.make_req("continuation", 16384)
        waiting = [self.make_req(f"s{i}", 512) for i in range(3)]
        policy = self.make_policy()
        self.assertEqual(
            policy.shortest_prefill_chunk_limit(
                continuation, waiting, 4096, 256, max_reqs=1
            ),
            3584,
        )
        self.assertIsNone(
            policy.shortest_prefill_chunk_limit(
                continuation, waiting, 4096, 256, max_reqs=0
            )
        )


class TestHRRNBufferOnlyStagedPrefetch(CustomTestCase):
    """Buffer-only parks finished L3 fetches outside the radix tree; HRRN
    must still count them as cached work."""

    def make_policy(self, staged, *, chunk_limit=False):
        tree_cache = RadixCache.create_simulated()
        tree_cache.buffer_pipeline = SimpleNamespace(staged_prefetches=staged)
        return SchedulePolicy(
            policy="hrrn",
            tree_cache=tree_cache,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            enable_hrrn_prefill_chunk_limit=chunk_limit,
        )

    @staticmethod
    def make_req(rid, ids, arrived=0):
        req = _make_req(rid, "", ids)
        req.arrival_processed_tokens = arrived
        return req

    @staticmethod
    def staged_entry(matched_len, num_tokens):
        return SimpleNamespace(matched_len=matched_len, num_tokens=num_tokens)

    def test_staged_l3_hit_ranks_by_remaining_work(self):
        # 32k prompt with 30k staged from L3 has 2k of work and must beat a
        # 4k cold prompt that arrived at the same time.
        staged_req = self.make_req("staged", list(range(32768)))
        cold_req = self.make_req("cold", list(range(100000, 104096)))
        staged = {
            staged_req.cache_request_handle: self.staged_entry(0, 30720),
        }
        policy = self.make_policy(staged)
        order = policy.calc_priority([cold_req, staged_req], processed_tokens=1000)
        self.assertEqual([r.rid for r in order], ["staged", "cold"])

        # Without the staged span the same queue keeps the cold request first.
        order = self.make_policy({}).calc_priority(
            [cold_req, staged_req], processed_tokens=1000
        )
        self.assertEqual([r.rid for r in order], ["cold", "staged"])

    def test_lost_anchor_gets_no_credit(self):
        # The fetch was anchored on a 512-token device prefix that is gone, so
        # admission will refetch; rank it as the cold request it now is.
        staged_req = self.make_req("staged", list(range(32768)))
        cold_req = self.make_req("cold", list(range(100000, 104096)))
        staged = {
            staged_req.cache_request_handle: self.staged_entry(512, 30208),
        }
        policy = self.make_policy(staged, chunk_limit=True)
        order = policy.calc_priority([cold_req, staged_req], processed_tokens=1000)
        self.assertEqual([r.rid for r in order], ["cold", "staged"])
        continuation = self.make_req("continuation", list(range(16384)))
        continuation.full_untruncated_fill_ids = continuation.origin_input_ids[:]
        self.assertIsNone(
            policy.shortest_prefill_chunk_limit(continuation, [staged_req], 4096, 256)
        )

    def test_staged_request_is_not_deprioritized_behind_a_sibling(self):
        # Two requests share a prefix; in-batch prefix caching would push the
        # second behind everyone, but a staged one loads its own copy.
        shared = list(range(4096))
        first = self.make_req("first", shared + [1])
        second = self.make_req("second", shared + [2])
        staged = {second.cache_request_handle: self.staged_entry(0, 4096)}
        order = self.make_policy(staged).calc_priority(
            [first, second], processed_tokens=1000
        )
        self.assertEqual([r.rid for r in order], ["second", "first"])

        order = self.make_policy({}).calc_priority(
            [first, second], processed_tokens=1000
        )
        self.assertEqual([r.rid for r in order], ["first", "second"])

    def test_chunk_limit_reserves_for_staged_work(self):
        continuation = self.make_req("continuation", list(range(16384)))
        continuation.full_untruncated_fill_ids = continuation.origin_input_ids[:]
        staged_req = self.make_req("staged", list(range(100000, 108192)))
        staged = {staged_req.cache_request_handle: self.staged_entry(0, 7680)}
        policy = self.make_policy(staged, chunk_limit=True)
        waiting = policy.calc_priority([staged_req], processed_tokens=1000)
        # 512 tokens of real work are reserved instead of being skipped as 8k.
        self.assertEqual(
            policy.shortest_prefill_chunk_limit(continuation, waiting, 4096, 256),
            3584,
        )
        self.assertIsNone(
            self.make_policy({}, chunk_limit=True).shortest_prefill_chunk_limit(
                continuation, waiting, 4096, 256
            )
        )

    def test_chunk_limit_reads_live_staged_without_calc_priority(self):
        continuation = self.make_req("continuation", list(range(16384)))
        continuation.full_untruncated_fill_ids = continuation.origin_input_ids[:]
        staged_req = self.make_req("staged", list(range(100000, 108192)))
        staged = {staged_req.cache_request_handle: self.staged_entry(0, 7680)}
        policy = self.make_policy(staged, chunk_limit=True)
        # Calling chunk limit directly (without calc_priority first) sees staged.
        self.assertEqual(
            policy.shortest_prefill_chunk_limit(continuation, [staged_req], 4096, 256),
            3584,
        )
        # Once drained from staged_prefetches, no stale credit remains.
        staged.clear()
        self.assertIsNone(
            policy.shortest_prefill_chunk_limit(continuation, [staged_req], 4096, 256)
        )

    def test_tree_cache_without_buffer_pipeline_attr(self):
        # Mock or custom tree_cache lacking buffer_pipeline must not raise.
        real = RadixCache.create_simulated()

        class _MinimalCache:
            disable = False

            def swa_reprefill_tail_tokens(self, req):
                return real.swa_reprefill_tail_tokens(req)

            def match_prefix(self, params):
                return real.match_prefix(params)

            def supports_fast_match_prefix(self):
                return real.supports_fast_match_prefix()

            def supports_prefix_sharing(self):
                return real.supports_prefix_sharing()

        cache = _MinimalCache()
        self.assertFalse(hasattr(cache, "buffer_pipeline"))
        policy = SchedulePolicy(
            policy="hrrn",
            tree_cache=cache,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            enable_hrrn_prefill_chunk_limit=True,
        )
        req = self.make_req("r1", list(range(4096)))
        order = policy.calc_priority([req], processed_tokens=1000)
        self.assertEqual([r.rid for r in order], ["r1"])
        continuation = self.make_req("continuation", list(range(16384)))
        continuation.full_untruncated_fill_ids = continuation.origin_input_ids[:]
        self.assertIsNone(
            policy.shortest_prefill_chunk_limit(continuation, order, 4096, 256)
        )


class TestIgnoreEosMmDemand(CustomTestCase):
    def test_add_one_req_ignore_eos_waits_for_blocking_mm_demand(self):
        from unittest.mock import MagicMock

        from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder

        adder = object.__new__(PrefillAdder)
        adder.prefill_max_requests = None
        adder.tree_cache = MagicMock(disable=True)
        adder.ceil_paged_tokens = lambda n: n
        adder.per_req_token_overhead = 0
        adder._request_slot_reserve_for_req = lambda req: 0
        adder._state_slots_for_req = lambda req: 0
        adder._swa_new_tokens = lambda req: 0
        adder.rem_chunk_tokens = None
        adder.memory_budget = MagicMock()
        adder.memory_budget.can_allocate_prefill.return_value = True

        req = _make_req(
            "mm-ignore-eos",
            "x" * 16,
            list(range(16)),
            sampling_params=SamplingParams(ignore_eos=True, max_new_tokens=8),
        )
        req.full_untruncated_fill_ids = req.origin_input_ids[:]
        req.prefix_len = 0
        req.mm_demand = MagicMock()
        req.mm_demand.blocks.return_value = True

        res = adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
        self.assertEqual(res, AddReqResult.WAIT_FOR_MM)
        req.mm_demand.blocks.assert_called_once_with(0)


if __name__ == "__main__":
    unittest.main()
