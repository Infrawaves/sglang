import unittest
from array import array
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.disaggregation.decode import DecodeRequest
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.io_struct import (
    AbortReq,
    BatchTokenizedGenerateReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.load_snapshot import IntakeCounter
from sglang.srt.managers.scheduler_components.load_inquirer import (
    SchedulerLoadInquirer,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.observability.metrics_collector import SchedulerStats
from sglang.srt.runtime_context import get_disagg, get_memory, get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq, decode_queue
from sglang.test.test_utils import CustomTestCase, enter_scope, published_topology

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class TestSchedulerLoadInquirer(CustomTestCase):
    def setUp(self):
        enter_scope(self, published_topology())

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
        chunked_req = SimpleNamespace(
            seqlen=50, prefix_len=10, kv=SimpleNamespace(kv_allocated_len=10)
        )
        enter_scope(
            self, get_disagg().override(disaggregation_mode=disaggregation_mode.value)
        )
        return SchedulerLoadInquirer(
            max_total_num_tokens=1000,
            get_max_running_requests=lambda: 10,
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
            get_total_prefill_input_tokens=lambda: 0,
            get_total_prefill_busy_us=None,
            get_decode_moment_totals=None,
            get_waiting_storage_span=Mock(return_value=storage_span),
        )

    def test_lpm_queue_limit_respects_fast_matching_capability(self):
        from sglang.srt.managers.schedule_policies.planner import SchedulePlanner

        tree = SimpleNamespace(disable=False, supports_fast_match_prefix=lambda: False)
        planner = SchedulePlanner(
            policy="lpm",
            tree_cache=tree,
            enable_hierarchical_cache=False,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            bounded_lpm_enabled=False,
        )
        self.assertTrue(planner.waiting_queue_prefix_matched([None] * 128))
        self.assertFalse(planner.waiting_queue_prefix_matched([None] * 129))
        tree.supports_fast_match_prefix = lambda: True
        self.assertTrue(planner.waiting_queue_prefix_matched([None] * 129))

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

    def get_full_loads(self, prealloc=(), host_pool_blocked=False, **overrides):
        """A decode inquirer's whole snapshot, with ``prealloc`` queued."""
        prealloc = decode_queue(ListKind.PD_PREALLOC, list(prealloc))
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
            get_disagg_decode_prealloc_queue=lambda: SimpleNamespace(
                queue=prealloc,
                host_pool_blocked=host_pool_blocked,
                transfer_queue=SimpleNamespace(num_host_staged_landed=2),
            ),
            get_request_lists=lambda: {
                ListKind.WAITING: [],
                ListKind.PD_PREALLOC: prealloc,
                ListKind.PD_RECEIVING: decode_queue(ListKind.PD_RECEIVING),
                ListKind.PD_RETRACTED: IndexedReqList(ListKind.PD_RETRACTED),
            },
            get_total_prefill_uncached_tokens=lambda: 0,
            get_total_prefill_busy_us=lambda: 0,
            get_decode_moment_totals=lambda: (0,),
            **overrides,
        )
        return inquirer.get_loads()

    def decode_loads(self, host_pool_blocked=False, input_arrived=True):
        ready, pending = FakeReq(seqlen=30), FakeReq(seqlen=70)
        return self.get_full_loads(
            prealloc=[
                DecodeRequest(
                    req=ready, kv_receiver=None, waiting_for_input=input_arrived
                ),
                DecodeRequest(req=pending, kv_receiver=None),
            ],
            host_pool_blocked=host_pool_blocked,
        )

    def test_decode_loads_count_prealloc_requests_waiting_for_input(self):
        """A preallocated request whose input has arrived is ready, with its tokens."""
        loads = self.decode_loads()
        self.assertEqual(loads.disaggregation.decode_prealloc_queue_reqs, 2)
        self.assertEqual(loads.queues.prealloc_ready, 1)
        self.assertEqual(loads.num_prealloc_ready_tokens, 30)
        self.assertEqual(loads.disaggregation.decode_host_pool_blocked, 0)
        self.assertEqual(loads.disaggregation.decode_host_staged_landed_reqs, 2)

    def test_decode_loads_report_a_full_host_pool_holding_a_ready_request(self):
        loads = self.decode_loads(host_pool_blocked=True)
        self.assertEqual(loads.disaggregation.decode_host_pool_blocked, 1)

    def get_loads_with_used_tokens(self, inquirer, num_used_tokens):
        inquirer = replace(
            inquirer,
            pool_stats_observer=SimpleNamespace(
                get_pool_stats=lambda: SimpleNamespace(
                    get_kv_token_stats=lambda: (num_used_tokens, 0.0)
                )
            ),
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            get_running_batch=lambda: SimpleNamespace(reqs=[]),
            get_stats=SchedulerStats,
            get_request_lists=lambda: {},
            get_total_prefill_uncached_tokens=lambda: 0,
            get_total_prefill_busy_us=lambda: 0,
            get_decode_moment_totals=lambda: (0,),
        )
        return inquirer.get_loads()

    def test_total_tokens_count_the_rest_of_a_chunked_prefill(self):
        """The unprefilled part of the chunked request counts toward the DP load."""
        loads = self.get_loads_with_used_tokens(self.make_inquirer(), 200)

        # 200 KV tokens in use + 100 waiting + (50 - 10) still to prefill.
        self.assertEqual(loads.num_total_tokens, 340)
        self.assertEqual(loads.num_active_tokens, 340)

    def test_total_tokens_count_a_just_run_chunk_once(self):
        """A chunk already allocated in the KV pool is not counted again as unprefilled,
        though prefix_len only reaches it on the next scheduling pass."""
        chunked_req = SimpleNamespace(
            seqlen=16384, prefix_len=0, kv=SimpleNamespace(kv_allocated_len=4096)
        )
        inquirer = replace(
            self.make_inquirer(),
            get_waiting_queue=lambda: [],
            get_chunked_req=lambda: chunked_req,
        )
        loads = self.get_loads_with_used_tokens(inquirer, 4096)

        self.assertEqual(loads.num_total_tokens, 16384)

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

    def test_pd_prefill_bootstrap_queue_uncached_token_estimation(self):
        matched_handle = CacheRequestHandle("boot_matched", 0)
        storage_handle = CacheRequestHandle("boot_storage", 0)
        unmatched_handle = CacheRequestHandle("boot_unmatched", 0)
        bootstrap_reqs = [
            # Prefetch matched prefix tokens directly.
            SimpleNamespace(
                seqlen=200,
                num_matched_prefix_tokens=150,
                storage_prefetch_last_match_len=None,
                cache_request_handle=matched_handle,
            ),
            # Prefetch confirmed a storage span without L1 match.
            SimpleNamespace(
                seqlen=200,
                num_matched_prefix_tokens=0,
                storage_prefetch_last_match_len=None,
                cache_request_handle=storage_handle,
            ),
            # No storage/linker prefetch: falls back to recent cache miss rate (0.25).
            SimpleNamespace(
                seqlen=200,
                num_matched_prefix_tokens=0,
                storage_prefetch_last_match_len=None,
                cache_request_handle=unmatched_handle,
            ),
        ]
        spans = {storage_handle: (0, 120)}
        inquirer = replace(
            self.make_inquirer(
                waiting_queue_prefix_matched=True,
                disaggregation_mode=DisaggregationMode.PREFILL,
            ),
            get_waiting_queue=lambda: [],
            get_chunked_req=lambda: None,
            get_request_lists=lambda: {ListKind.PD_BOOTSTRAP: bootstrap_reqs},
            get_waiting_storage_span=lambda handle: spans.get(handle),
        )
        # (200 - 150) + (200 - 120) + int(200 * 0.25) = 50 + 80 + 50 = 180.
        self.assertEqual(inquirer.get_num_waiting_uncached_tokens(), 180)

    def test_loads_report_the_requests_taken_in_from_the_frontend(self):
        """The snapshot carries the generation requests, and their input tokens
        (or embedding rows), that a TokenizerManager counts as sent to this
        rank: behind the DP controller, the ones naming a rank; batches by
        request; never control messages. A snapshot without a receiver
        reports none. It also carries the windowed hit rate the frontend
        scales those tokens by, unrounded, apart from the per-report one."""

        def generation(num_tokens, routed_dp_rank=None, embeds=False):
            return TokenizedGenerateReqInput(
                rid=f"r{num_tokens}",
                input_text="",
                input_ids=None if embeds else array("q", range(num_tokens)),
                input_embeds=[[0.5]] * num_tokens if embeds else None,
                mm_inputs=None,
                token_type_ids=None,
                sampling_params=SamplingParams(max_new_tokens=1),
                return_logprob=False,
                logprob_start_len=-1,
                top_logprobs_num=0,
                token_ids_logprob=None,
                stream=False,
                routed_dp_rank=routed_dp_rank,
            )

        recv_reqs = [
            generation(3),
            generation(5, routed_dp_rank=1),
            BatchTokenizedGenerateReqInput(
                batch=[generation(7, routed_dp_rank=1), generation(11)]
            ),
            generation(13, routed_dp_rank=1, embeds=True),
            AbortReq(rid="r3"),
        ]
        for num_dp_ranks, expected in [(2, (3, 25)), (1, (5, 39))]:
            receiver = SimpleNamespace(received=IntakeCounter())
            with get_parallel().override(num_dp_ranks=num_dp_ranks):
                SchedulerRequestReceiver._count_received(receiver, recv_reqs)
            loads = self.get_full_loads(get_received=lambda: receiver.received)
            self.assertEqual(
                (loads.total_received_reqs, loads.total_received_tokens),
                expected,
                f"num_dp_ranks={num_dp_ranks}",
            )
            self.assertEqual(
                (loads.num_unreceived_reqs, loads.num_unreceived_uncached_tokens),
                (0, 0),
            )
        loads = self.get_full_loads(get_recent_cache_hit_rate=lambda: 0.123456)
        self.assertEqual(
            (loads.total_received_reqs, loads.total_received_tokens), (0, 0)
        )
        self.assertEqual(
            (loads.cache_hit_rate, loads.recent_cache_hit_rate), (0.0, 0.123456)
        )

    def test_scheduler_wires_storage_provider(self):
        from sglang.srt.managers.scheduler import Scheduler

        req = self.make_inquirer().get_waiting_queue()[0]
        get_storage_span = Mock(return_value=(20, 80))
        scheduler = SimpleNamespace(
            max_total_num_tokens=1000,
            kv_shard_widening=1,
            get_max_running_requests=lambda: 10,
            pool_stats_observer=None,
            tp_worker=None,
            token_to_kv_pool_allocator=None,
            spec_algorithm=None,
            tree_cache=SimpleNamespace(
                waiting_storage_span=get_storage_span,
                get_pending_storage_hit_end=lambda handle: 96,
            ),
            schedule_planner=SimpleNamespace(
                waiting_queue_prefix_matched=lambda queue: True
            ),
            metrics_reporter=SimpleNamespace(recent_cache_hit_rate=0.75),
            waiting_queue=[req],
            chunked_req=None,
            request_lists=lambda: {},
            iter_round_robin_requests=lambda: (),
        )
        Scheduler.init_load_inquirer(scheduler)
        inquirer = scheduler.load_inquirer
        self.assertEqual(inquirer.get_num_waiting_uncached_tokens(), 20)
        get_storage_span.assert_called_once_with(req.cache_request_handle)

        get_storage_span.return_value = None
        req.seqlen = 128
        req.num_matched_prefix_tokens = 64
        self.assertEqual(inquirer.get_num_waiting_uncached_tokens(), 32)

    def test_suspended_prefill_counts_only_unallocated_tokens_once(self):
        base = self.make_inquirer()
        current = base.get_chunked_req()
        suspended = SimpleNamespace(seqlen=128, kv=SimpleNamespace(kv_allocated_len=96))
        inquirer = replace(
            base,
            get_round_robin_requests=lambda: (current, suspended),
            get_total_prefill_input_tokens=lambda: 5000,
        )
        loads = self.get_loads_with_used_tokens(inquirer, 200)
        self.assertEqual(loads.num_waiting_reqs, 2)
        self.assertEqual(loads.num_waiting_uncached_tokens, 80 + 40 + 32)
        self.assertEqual(loads.num_total_tokens, 200 + 100 + 40 + 32)
        self.assertEqual(loads.total_prefill_input_tokens, 5000)

    @staticmethod
    def bootstrap_req(length, match):
        return SimpleNamespace(
            seqlen=length,
            num_matched_prefix_tokens=0,
            storage_prefetch_last_match_len=match,
            cache_request_handle=CacheRequestHandle(str(length), 0),
        )

    def test_prefill_bootstrap_queue_tokens_use_enqueue_time_match(self):
        bootstrapping = [
            self.bootstrap_req(200, 150),
            self.bootstrap_req(40, None),
        ]
        inquirer = replace(
            self.make_inquirer(disaggregation_mode=DisaggregationMode.PREFILL),
            get_request_lists=lambda: {ListKind.PD_BOOTSTRAP: bootstrapping},
        )

        # 120 as above, plus (200 - 150) + 40: bootstrap uses the enqueue-time
        # match, falls back to full length without one, and ignores the
        # (0.75) recent hit rate.
        with get_memory().override(hicache_storage_backend="file"):
            self.assertEqual(inquirer.get_num_waiting_uncached_tokens(), 210)

    def test_queried_l3_hit_extends_the_cached_prefix_without_double_counting(self):
        base = self.make_inquirer(disaggregation_mode=DisaggregationMode.PREFILL)
        waiting_req = base.get_waiting_queue()[0]
        overtaken = self.bootstrap_req(200, 150)
        cold = self.bootstrap_req(40, None)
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
    def setUp(self):
        enter_scope(self, published_topology())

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
        enter_scope(self, get_disagg().override(disaggregation_mode=mode.value))
        enter_scope(self, get_parallel().override(load_balance_method=method))
        prealloc = decode_queue(
            ListKind.PD_PREALLOC,
            [DecodeRequest(req=req, kv_receiver=None) for req in prealloc],
        )
        return SchedulerLoadInquirer(
            max_total_num_tokens=1_000_000,
            get_max_running_requests=lambda: 128,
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
            get_stats=SchedulerStats,
            get_chunked_req=lambda: None,
            get_request_lists=lambda: {
                ListKind.PD_BOOTSTRAP: bootstrap,
                ListKind.PD_ROOM_WAITERS: [],
                ListKind.PD_SENDING: [],
                ListKind.PD_PREALLOC: prealloc,
                ListKind.PD_RECEIVING: transfer,
                ListKind.PD_RETRACTED: retracted,
            },
            get_disagg_decode_prealloc_queue=lambda: SimpleNamespace(
                queue=prealloc,
                host_pool_blocked=False,
                transfer_queue=SimpleNamespace(num_host_staged_landed=0),
            ),
            get_spec_total_num_accept_tokens=lambda: 0,
            get_spec_total_num_forward_ct=lambda: 0,
            get_total_prefill_uncached_tokens=lambda: 0,
            get_total_prefill_busy_us=lambda: 0,
            get_total_prefill_input_tokens=lambda: 0,
            get_decode_moment_totals=lambda: [0] * 6,
        )

    @staticmethod
    def req(length):
        return FakeReq(
            seqlen=length,
            num_matched_prefix_tokens=0,
            storage_prefetch_last_match_len=None,
        )

    def test_decode_counts_each_lifecycle_queue_once(self):
        lengths = [8192, 8193, 16385, 32769, 65537]
        queues = ("running", "waiting", "prealloc", "transfer", "retracted")
        inquirer = self.make_inquirer(
            **{queue: [self.req(length)] for queue, length in zip(queues, lengths)}
        )
        load = inquirer.get_loads()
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
        load = inquirer.get_loads()
        self.assertEqual(load.context_length_histogram[:2], [1, 0])
        req.output_ids = [1]
        load = inquirer.get_loads()
        self.assertEqual(load.context_length_histogram[:2], [0, 1])
        self.assertEqual(load.num_context_tokens, 8193)

    def test_empty_context_bucket_load_is_available(self):
        load = self.make_inquirer().get_loads()
        self.assertEqual(load.context_length_histogram, [0] * 9)
        self.assertEqual(load.num_context_tokens, 0)

    def test_default_policies_do_not_read_running_sequence_lengths(self):
        class UnreadableRequest:
            @property
            def seqlen(self):
                raise AssertionError("default balancing must not scan running lengths")

        for method in ("round_robin", "total_requests", "total_tokens"):
            with self.subTest(method=method):
                load = self.make_inquirer(
                    running=[UnreadableRequest()], method=method
                ).get_loads()
                self.assertIsNone(load.context_length_histogram)
                self.assertEqual(load.num_context_tokens, 0)

    def test_prefill_bootstrap_and_null_waiting_are_included(self):
        for mode in (DisaggregationMode.PREFILL, DisaggregationMode.NULL):
            with self.subTest(mode=mode):
                load = self.make_inquirer(
                    running=[self.req(100)],
                    waiting=[self.req(200)],
                    bootstrap=[self.req(300)],
                    mode=mode,
                ).get_loads()
                expected = 3 if mode == DisaggregationMode.PREFILL else 2
                self.assertEqual(load.context_length_histogram, [expected] + [0] * 8)
                self.assertEqual(load.num_context_tokens, 600 if expected == 3 else 300)


if __name__ == "__main__":
    unittest.main()
