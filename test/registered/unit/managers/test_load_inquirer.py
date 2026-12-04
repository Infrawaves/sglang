import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.disaggregation.decode import DecodeRequest
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.schedule_policy import (
    CacheAwarePolicy,
    SchedulePolicy,
)
from sglang.srt.managers.scheduler_components.load_inquirer import (
    SchedulerLoadInquirer,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.observability.metrics_collector import SchedulerStats
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq, decode_queue
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestSchedulePolicyWaitingQueueMatching(CustomTestCase):
    def make_policy(self, policy, supports_fast_match_prefix):
        schedule_policy = object.__new__(SchedulePolicy)
        schedule_policy.policy = policy
        schedule_policy.tree_cache = SimpleNamespace(
            supports_fast_match_prefix=lambda: supports_fast_match_prefix
        )
        return schedule_policy

    def test_lpm_queue_limit_respects_fast_matching_capability(self):
        policy = self.make_policy(CacheAwarePolicy.LPM, False)
        self.assertTrue(policy.waiting_queue_prefix_matched([None] * 128))
        self.assertFalse(policy.waiting_queue_prefix_matched([None] * 129))

        policy.tree_cache = SimpleNamespace(supports_fast_match_prefix=lambda: True)
        self.assertTrue(policy.waiting_queue_prefix_matched([None] * 129))


class TestSchedulerLoadInquirer(CustomTestCase):
    def make_inquirer(
        self,
        waiting_queue_prefix_matched=True,
        storage_span=None,
        disaggregation_mode=DisaggregationMode.NULL,
    ):
        waiting_req = SimpleNamespace(
            seqlen=100,
            num_matched_prefix_tokens=20,
            cache_request_handle=CacheRequestHandle("waiting", 0),
        )
        chunked_req = SimpleNamespace(seqlen=50, prefix_len=10)
        return SchedulerLoadInquirer(
            disaggregation_mode=disaggregation_mode,
            server_args=None,
            max_total_num_tokens=1000,
            max_running_requests=10,
            pool_stats_observer=None,
            tp_worker=None,
            token_to_kv_pool_allocator=None,
            spec_algorithm=None,
            get_running_batch=None,
            get_waiting_queue=lambda: [waiting_req],
            waiting_queue_prefix_matched=lambda: waiting_queue_prefix_matched,
            get_chunked_req=lambda: chunked_req,
            get_recent_cache_hit_rate=lambda: 0.75,
            get_stats=None,
            get_request_lists=None,
            get_disagg_decode_prealloc_queue=None,
            get_spec_total_num_accept_tokens=None,
            get_spec_total_num_forward_ct=None,
            get_total_prefill_uncached_tokens=None,
            get_total_prefill_busy_us=None,
            get_decode_moment_totals=None,
            get_waiting_storage_span=Mock(return_value=storage_span),
        )

    def test_waiting_tokens_are_estimated_when_prefix_matching_is_skipped(self):
        inquirer = self.make_inquirer(waiting_queue_prefix_matched=False)

        self.assertEqual(
            SchedulerLoadInquirer.get_num_waiting_uncached_tokens(inquirer),
            65,
        )

    def test_waiting_tokens_use_exact_match_when_prefix_matching_is_done(self):
        inquirer = self.make_inquirer(waiting_queue_prefix_matched=True)

        self.assertEqual(
            SchedulerLoadInquirer.get_num_waiting_uncached_tokens(inquirer),
            120,
        )

    def test_storage_exclusion_is_clipped_to_uncached_prompt(self):
        for span, expected in (
            (None, 120),
            ((0, 10), 120),
            ((0, 40), 100),
            ((20, 80), 60),
            ((60, 120), 80),
            ((20, 120), 40),
            ((20, 20), 120),
            ((100, 120), 120),
        ):
            with self.subTest(span=span):
                inquirer = self.make_inquirer(storage_span=span)
                self.assertEqual(inquirer.get_num_waiting_uncached_tokens(), expected)
                inquirer.get_waiting_storage_span.assert_called_once_with(
                    CacheRequestHandle("waiting", 0)
                )

    def test_decode_loads_count_prealloc_requests_waiting_for_input(self):
        """A preallocated request whose input has arrived is ready, with its tokens."""
        ready, pending = FakeReq(seqlen=30), FakeReq(seqlen=70)
        prealloc = decode_queue(
            ListKind.PD_PREALLOC,
            [
                DecodeRequest(req=ready, kv_receiver=None, waiting_for_input=True),
                DecodeRequest(req=pending, kv_receiver=None),
            ],
        )
        inquirer = replace(
            self.make_inquirer(disaggregation_mode=DisaggregationMode.DECODE),
            pool_stats_observer=SimpleNamespace(
                get_pool_stats=lambda: SimpleNamespace(
                    get_kv_token_stats=lambda: (0, 0.0)
                )
            ),
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            get_running_batch=lambda: SimpleNamespace(reqs=[]),
            get_stats=SchedulerStats,
            get_disagg_decode_prealloc_queue=lambda: SimpleNamespace(queue=prealloc),
            get_request_lists=lambda: {
                ListKind.WAITING: [],
                ListKind.PD_PREALLOC: prealloc,
                ListKind.PD_RECEIVING: decode_queue(ListKind.PD_RECEIVING),
                ListKind.PD_RETRACTED: IndexedReqList(ListKind.PD_RETRACTED),
            },
            get_total_prefill_uncached_tokens=lambda: 0,
            get_total_prefill_busy_us=lambda: 0,
            get_decode_moment_totals=lambda: (0,),
        )
        module = "sglang.srt.managers.scheduler_components.load_inquirer"
        with (
            patch(
                f"{module}.get_lora", return_value=SimpleNamespace(enable_lora=False)
            ),
            patch(
                f"{module}.get_parallel",
                return_value=SimpleNamespace(dp_rank=0, load_balance_method=None),
            ),
        ):
            loads = inquirer.get_loads()

        self.assertEqual(loads.disaggregation.decode_prealloc_queue_reqs, 2)
        self.assertEqual(loads.queues.prealloc_ready, 1)
        self.assertEqual(loads.num_prealloc_ready_tokens, 30)

    def test_storage_exclusion_requires_per_request_matching(self):
        for prefix_matched, expected in ((True, 60), (False, 65)):
            with self.subTest(prefix_matched=prefix_matched):
                inquirer = self.make_inquirer(
                    waiting_queue_prefix_matched=prefix_matched,
                    storage_span=(20, 80),
                )
                self.assertEqual(inquirer.get_num_waiting_uncached_tokens(), expected)
                if not prefix_matched:
                    inquirer.get_waiting_storage_span.assert_not_called()

    def test_storage_exclusion_does_not_change_decode(self):
        for prefix_matched in (False, True):
            with self.subTest(prefix_matched=prefix_matched):
                inquirer = self.make_inquirer(
                    waiting_queue_prefix_matched=prefix_matched,
                    storage_span=(20, 100),
                    disaggregation_mode=DisaggregationMode.DECODE,
                )
                self.assertEqual(inquirer.get_num_waiting_uncached_tokens(), 0)
                inquirer.get_waiting_storage_span.assert_not_called()

    def test_storage_exclusion_preserves_the_historical_hit_rate_estimate(self):
        for span in (None, (20, 50), (20, 80), (80, 100), (0, 120)):
            with self.subTest(span=span):
                inquirer = self.make_inquirer(
                    waiting_queue_prefix_matched=False,
                    storage_span=span,
                )
                self.assertEqual(inquirer.get_num_waiting_uncached_tokens(), 65)
                inquirer.get_waiting_storage_span.assert_not_called()

    def test_historical_estimate_already_includes_storage_hits(self):
        requests = [
            SimpleNamespace(seqlen=100, cache_request_handle=CacheRequestHandle(rid, 0))
            for rid in ("storage_hit", "cold")
        ]
        get_storage_span = Mock(
            side_effect=lambda handle: (0, 80) if handle.rid == "storage_hit" else None
        )
        inquirer = replace(
            self.make_inquirer(waiting_queue_prefix_matched=False),
            get_waiting_queue=lambda: requests,
            get_chunked_req=lambda: None,
            get_recent_cache_hit_rate=lambda: 0.4,
            get_waiting_storage_span=get_storage_span,
        )

        # One 80-token storage hit and one cold prompt need 20 + 100 tokens.
        self.assertEqual(inquirer.get_num_waiting_uncached_tokens(), 120)
        get_storage_span.assert_not_called()

    def test_storage_exclusion_without_a_provider_keeps_the_original_estimate(self):
        inquirer = replace(
            self.make_inquirer(),
            get_waiting_storage_span=None,
        )
        self.assertEqual(inquirer.get_num_waiting_uncached_tokens(), 120)

    def test_scheduler_wires_storage_provider(self):
        from sglang.srt.managers.scheduler import Scheduler

        req = self.make_inquirer().get_waiting_queue()[0]
        get_storage_span = Mock(return_value=(20, 80))
        scheduler = SimpleNamespace(
            disaggregation_mode=DisaggregationMode.PREFILL,
            server_args=None,
            max_total_num_tokens=1000,
            kv_shard_widening=1,
            max_running_requests=10,
            pool_stats_observer=None,
            tp_worker=None,
            token_to_kv_pool_allocator=None,
            spec_algorithm=None,
            tree_cache=SimpleNamespace(waiting_storage_span=get_storage_span),
            policy=SimpleNamespace(waiting_queue_prefix_matched=lambda queue: True),
            metrics_reporter=SimpleNamespace(recent_cache_hit_rate=0.75),
            waiting_queue=[req],
            chunked_req=None,
            request_lists=lambda: {ListKind.PD_BOOTSTRAP: []},
            iter_round_robin_requests=lambda: (),
        )

        Scheduler.init_load_inquirer(scheduler)

        inquirer = scheduler.load_inquirer
        self.assertIs(inquirer.get_waiting_storage_span, get_storage_span)
        self.assertEqual(inquirer.get_num_waiting_uncached_tokens(), 20)
        get_storage_span.assert_called_once_with(req.cache_request_handle)

    def test_prefill_bootstrap_queue_tokens_use_enqueue_time_match(self):
        bootstrapping = [
            SimpleNamespace(seqlen=200, storage_prefetch_last_match_len=150),
            SimpleNamespace(seqlen=40, storage_prefetch_last_match_len=None),
        ]
        inquirer = replace(
            self.make_inquirer(disaggregation_mode=DisaggregationMode.PREFILL),
            get_request_lists=lambda: {ListKind.PD_BOOTSTRAP: bootstrapping},
        )

        # 120 as above, plus (200 - 150) + 40: bootstrap uses the enqueue-time
        # match, falls back to full length without one, and ignores the
        # (0.75) recent hit rate.
        self.assertEqual(inquirer.get_num_waiting_uncached_tokens(), 210)

    def test_queried_l3_hit_extends_the_cached_prefix_without_double_counting(self):
        base = self.make_inquirer(disaggregation_mode=DisaggregationMode.PREFILL)
        waiting_req = base.get_waiting_queue()[0]
        overtaken = SimpleNamespace(seqlen=200, storage_prefetch_last_match_len=150)
        cold = SimpleNamespace(seqlen=40, storage_prefetch_last_match_len=None)
        storage_hit_ends = {id(waiting_req): 90, id(overtaken): 120, id(cold): 32}
        inquirer = replace(
            base,
            get_request_lists=lambda: {ListKind.PD_BOOTSTRAP: [overtaken, cold]},
            get_pending_storage_hit_end=lambda req: storage_hit_ends.get(id(req)),
        )

        # The L3 end is an absolute prefix length, so it is max-ed with the
        # device+host match, never added: waiting 100 - 90, bootstrap
        # 200 - max(150, 120) and 40 - 32, plus the 40-token chunk remainder.
        self.assertEqual(inquirer.get_num_waiting_uncached_tokens(), 10 + 50 + 8 + 40)

    def test_bootstrap_queue_is_read_only_in_prefill_mode(self):
        def unreachable():
            raise AssertionError("non-prefill modes must not read the bootstrap queue")

        for mode, expected in (
            (DisaggregationMode.NULL, 120),
            (DisaggregationMode.DECODE, 0),
        ):
            with self.subTest(mode=mode):
                inquirer = replace(
                    self.make_inquirer(disaggregation_mode=mode),
                    get_request_lists=unreachable,
                )
                self.assertEqual(inquirer.get_num_waiting_uncached_tokens(), expected)


class TestContextLengthLoad(CustomTestCase):
    def make_inquirer(
        self,
        *,
        running=(),
        waiting=(),
        prealloc=(),
        transfer=(),
        retracted=(),
        bootstrap=(),
        mode=DisaggregationMode.DECODE,
        method="context_bucket",
    ):
        stats = SimpleNamespace(
            kv_transfer_speed_gb_s=0.0,
            kv_transfer_latency_ms=0.0,
            num_grammar_queue_reqs=0,
            num_paused_reqs=0,
            num_retracted_reqs=0,
            gen_throughput=0.0,
            cache_hit_rate=0.0,
            utilization=0.0,
        )
        return SchedulerLoadInquirer(
            disaggregation_mode=mode,
            server_args=SimpleNamespace(load_balance_method=method),
            max_total_num_tokens=1_000_000,
            max_running_requests=128,
            pool_stats_observer=SimpleNamespace(
                get_pool_stats=lambda: SimpleNamespace(
                    get_kv_token_stats=lambda: (100, 0.001)
                )
            ),
            tp_worker=SimpleNamespace(),
            token_to_kv_pool_allocator=SimpleNamespace(),
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            get_running_batch=lambda: SimpleNamespace(reqs=running),
            get_waiting_queue=lambda: waiting,
            waiting_queue_prefix_matched=lambda: False,
            get_recent_cache_hit_rate=lambda: 0.0,
            get_stats=lambda: stats,
            get_chunked_req=lambda: None,
            get_request_lists=lambda: {
                ListKind.WAITING: waiting,
                ListKind.PD_BOOTSTRAP: bootstrap,
                ListKind.PD_SENDING: [],
                ListKind.PD_PREALLOC: prealloc,
                ListKind.PD_RETRACTED: retracted,
                ListKind.PD_RECEIVING: transfer,
            },
            get_disagg_decode_prealloc_queue=lambda: SimpleNamespace(
                queue=SimpleNamespace(items=lambda: prealloc),
                retracted_queue=retracted,
            ),
            get_spec_total_num_accept_tokens=lambda: 0,
            get_spec_total_num_forward_ct=lambda: 0,
            get_total_prefill_uncached_tokens=lambda: 0,
            get_total_prefill_busy_us=lambda: 0,
            get_decode_moment_totals=lambda: [0] * 6,
        )

    @staticmethod
    def req(length):
        return SimpleNamespace(
            seqlen=length,
            waiting_for_input=False,
            storage_prefetch_last_match_len=None,
        )

    def get_loads(self, inquirer):
        with (
            patch(
                "sglang.srt.managers.scheduler_components.load_inquirer.get_lora",
                return_value=SimpleNamespace(enable_lora=False),
            ),
            patch(
                "sglang.srt.managers.scheduler_components.load_inquirer.get_parallel",
                return_value=SimpleNamespace(
                    load_balance_method=inquirer.server_args.load_balance_method,
                    dp_rank=0,
                ),
            ),
        ):
            return inquirer.get_loads()

    def test_decode_counts_each_lifecycle_queue_once(self):
        lengths = [8192, 8193, 16385, 32769, 65537]
        queues = ("running", "waiting", "prealloc", "transfer", "retracted")
        inquirer = self.make_inquirer(
            **{queue: [self.req(length)] for queue, length in zip(queues, lengths)}
        )
        load = self.get_loads(inquirer)
        self.assertEqual(load.context_length_histogram, [1, 1, 1, 1, 1, 0, 0, 0, 0])
        self.assertEqual(load.num_context_tokens, sum(lengths))
        self.assertEqual(sum(load.context_length_histogram), len(queues))
        self.assertEqual(load.num_running_reqs + load.num_waiting_reqs, len(queues))
        # Context load counts full lengths, independent of allocator usage.
        self.assertNotEqual(load.num_context_tokens, load.num_total_tokens)

    def test_current_generated_length_moves_request_to_next_bucket(self):
        class GrowingRequest:
            origin_input_ids = range(8192)
            output_ids = []

            @property
            def seqlen(self):
                return len(self.origin_input_ids) + len(self.output_ids)

        req = GrowingRequest()
        inquirer = self.make_inquirer(running=[req])
        load = self.get_loads(inquirer)
        self.assertEqual(load.context_length_histogram[:2], [1, 0])
        req.output_ids = [1]
        load = self.get_loads(inquirer)
        self.assertEqual(load.context_length_histogram[:2], [0, 1])
        self.assertEqual(load.num_context_tokens, 8193)

    def test_empty_context_bucket_load_is_available(self):
        load = self.get_loads(self.make_inquirer())
        self.assertEqual(load.context_length_histogram, [0] * 9)
        self.assertEqual(load.num_context_tokens, 0)

    def test_default_policies_do_not_read_running_sequence_lengths(self):
        class UnreadableRequest:
            @property
            def seqlen(self):
                raise AssertionError("default balancing must not scan running lengths")

        for method in ("round_robin", "total_requests", "total_tokens"):
            with self.subTest(method=method):
                load = self.get_loads(
                    self.make_inquirer(running=[UnreadableRequest()], method=method)
                )
                self.assertIsNone(load.context_length_histogram)
                self.assertEqual(load.num_context_tokens, 0)

    def test_prefill_bootstrap_and_null_waiting_are_included(self):
        for mode in (DisaggregationMode.PREFILL, DisaggregationMode.NULL):
            with self.subTest(mode=mode):
                load = self.get_loads(
                    self.make_inquirer(
                        running=[self.req(100)],
                        waiting=[self.req(200)],
                        bootstrap=[self.req(300)],
                        mode=mode,
                    )
                )
                expected = 3 if mode == DisaggregationMode.PREFILL else 2
                self.assertEqual(load.context_length_histogram, [expected] + [0] * 8)
                self.assertEqual(load.num_context_tokens, 600 if expected == 3 else 300)


if __name__ == "__main__":
    unittest.main()
