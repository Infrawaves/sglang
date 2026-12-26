import contextlib
import threading
import time
import unittest
from array import array
from concurrent.futures import Future
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from disagg_test_utils import make_decode_kv_manager

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.base.conn import BaseKVManager, StateType
from sglang.srt.disaggregation.common.conn import (
    CommonKVManager,
    KVTransferError,
    ParallelInfoState,
)
from sglang.srt.disaggregation.decode import (
    DecodePreallocQueue,
    DecodeRequest,
    DecodeTransferQueue,
    SchedulerDisaggregationDecodeMixin,
    _PendingPublish,
)
from sglang.srt.disaggregation.decode_hicache_mixin import (
    DecodePrefixMatch,
    HiCacheRestoreGatedKVReceiver,
    HiCacheRestoreResult,
)
from sglang.srt.disaggregation.decode_schedule_batch_mixin import (
    ScheduleBatchDisaggregationDecodeMixin,
)
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.disaggregation.utils import (
    DisaggregationMode,
    ReqToMetadataIdxAllocator,
)
from sglang.srt.environ import envs
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.runtime_context import get_disagg, publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import (
    FakeReq,
    decode_queue,
    empty_request_lists,
    leaving_retirer,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _run_as_single_rank(test: unittest.TestCase) -> None:
    # The transfer queue sizes its release collectives from the gloo group;
    # these tests have no process group, so answer as one rank.
    world_size = patch("torch.distributed.get_world_size", return_value=1)
    world_size.start()
    test.addCleanup(world_size.stop)


class FakeReceiver:
    def __init__(self):
        self.clear_called = False
        self.conclude_state = None

    def clear(self):
        self.clear_called = True

    def failure_exception(self):
        return None


class TestDeferredReleaseRecovery(CustomTestCase):
    def setUp(self):
        _run_as_single_rank(self)

    def _queue(self, *, sent=True, already_notified=False):
        manager = CommonKVManager.__new__(CommonKVManager)
        manager.requires_transfer_drain = True
        manager._deferred_abort_ack_tracker = {}
        manager._deferred_abort_generation = 0
        # The quarantined transfer's armed ABORT generation (#37077).
        self.generation = manager.register_deferred_abort_room(7)
        receiver = SimpleNamespace(
            kv_mgr=manager,
            _abort_generation=self.generation,
            retry_abort=MagicMock(return_value=sent),
            abort_notified=already_notified,
            bootstrap_infos=[{"rank": 0}, {"rank": 1}],
        )
        req = DecodeRequest(
            req=FakeReq(rid="quarantined", bootstrap_room=7),
            kv_receiver=receiver,
            metadata_buffer_index=3,
            hicache_restore_lock=None,
        )
        queue = DecodeTransferQueue.__new__(DecodeTransferQueue)
        queue.enable_host_receive = False
        queue.scheduler = SimpleNamespace(
            metrics_reporter=SimpleNamespace(enable_metrics=False)
        )
        queue.gloo_group = object()
        queue.queue = decode_queue(ListKind.PD_RECEIVING, [req])
        queue.request_retirer = leaving_retirer()
        queue._deferred_releases = IndexedReqList(
            ListKind.PD_RELEASING, req_of=lambda entry: entry[0].req
        )
        queue._failed_deferred_releases = []
        queue.deferred_kv_release_timeout = 30
        queue.enable_staging = False
        queue._do_release = MagicMock(
            side_effect=lambda entry, idx: queue.request_retirer.release(
                entry.req, checkpoint=False
            )
        )
        with patch("sglang.srt.disaggregation.decode.time.monotonic", return_value=0):
            queue._defer_release(req)
        return queue, req, manager

    def test_unsent_abort_retries_before_warning_deadline(self):
        queue, req, manager = self._queue()
        with (
            patch("sglang.srt.disaggregation.decode.time.monotonic") as clock,
            patch("sglang.srt.disaggregation.decode.logger") as logger,
        ):
            clock.return_value = 0.049
            queue.resolve_deferred_releases()
            req.kv_receiver.retry_abort.assert_not_called()
            clock.return_value = 0.05
            queue.resolve_deferred_releases()
            req.kv_receiver.retry_abort.assert_called_once_with()
            logger.warning.assert_not_called()
        self.assertAlmostEqual(req._abort_retry_deadline, 30.05)
        self.assertFalse(manager.is_abort_release_safe(7, 2))
        queue._do_release.assert_not_called()

    def test_backpressure_backs_off_without_releasing_buffers(self):
        queue, req, manager = self._queue(sent=False)
        intervals = []
        with (
            patch("sglang.srt.disaggregation.decode.time.monotonic") as clock,
            patch("sglang.srt.disaggregation.decode.logger"),
        ):
            for attempt in range(20):
                now = req._abort_retry_deadline
                clock.return_value = now
                queue.resolve_deferred_releases()
                intervals.append(req._abort_retry_deadline - now)
                self.assertEqual(req.kv_receiver.retry_abort.call_count, attempt + 1)
                # A second scheduler step at the same time cannot busy-loop.
                queue.resolve_deferred_releases()
                self.assertEqual(req.kv_receiver.retry_abort.call_count, attempt + 1)
        self.assertAlmostEqual(intervals[0], 0.1)
        for previous, current in zip(intervals, intervals[1:]):
            self.assertGreaterEqual(current + 1e-9, previous)
        self.assertAlmostEqual(max(intervals), 60.0)
        self.assertTrue(queue.has_pending_deferred_releases())
        self.assertFalse(manager.is_abort_release_safe(7, 2))
        queue._do_release.assert_not_called()

    def test_matching_late_acks_release_during_retry_backoff(self):
        queue, req, manager = self._queue(sent=False)
        receiver = req.kv_receiver
        with patch("sglang.srt.disaggregation.decode.time.monotonic") as clock:
            clock.return_value = 0.05
            queue.resolve_deferred_releases()
            manager.note_abort_ack(7, 0, self.generation + 1)
            manager.note_abort_ack(7, 1, self.generation)
            clock.return_value = 0.06
            queue.resolve_deferred_releases()
            queue._do_release.assert_not_called()
            manager.note_abort_ack(7, 0, self.generation)
            clock.return_value = 0.07
            queue.resolve_deferred_releases()
        receiver.retry_abort.assert_called_once_with()
        queue._do_release.assert_called_once_with(req, 3)
        self.assertFalse(queue.has_pending_deferred_releases())

    def test_accepted_abort_waits_for_ack_and_retries_with_backoff(self):
        queue, req, manager = self._queue(already_notified=True)
        with (
            patch("sglang.srt.disaggregation.decode.time.monotonic") as clock,
            patch("sglang.srt.disaggregation.decode.logger"),
        ):
            clock.return_value = 29.99
            queue.resolve_deferred_releases()
            req.kv_receiver.retry_abort.assert_not_called()
            clock.return_value = 30
            queue.resolve_deferred_releases()
            self.assertEqual(req._abort_retry_deadline, 90)
            clock.return_value = 89
            queue.resolve_deferred_releases()
            req.kv_receiver.retry_abort.assert_called_once_with()
            clock.return_value = 90
            queue.resolve_deferred_releases()
            self.assertEqual(req.kv_receiver.retry_abort.call_count, 2)
            self.assertEqual(req._abort_retry_deadline, 150)
        self.assertFalse(manager.is_abort_release_safe(7, 2))
        queue._do_release.assert_not_called()

    def test_warning_does_not_override_retry_backoff(self):
        queue, req, manager = self._queue(sent=False)
        req._abort_retry_deadline = 120
        with (
            patch("sglang.srt.disaggregation.decode.time.monotonic", return_value=30),
            self.assertLogs(
                "sglang.srt.disaggregation.decode", level="WARNING"
            ) as logs,
        ):
            queue.resolve_deferred_releases()
        self.assertIn("retrying ABORT with backoff", logs.output[0])
        req.kv_receiver.retry_abort.assert_not_called()
        # (start_time, deadline, metadata_idx, required_acks)
        self.assertEqual(queue._deferred_releases[0][1:], (0, 60, 3, 2))
        queue._do_release.assert_not_called()


class TestDecodeQueueCleanup(CustomTestCase):
    def setUp(self):
        _run_as_single_rank(self)
        # The code under test reads its config from the bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def test_handoff_preserves_original_prefill_hits_across_rebootstrap(self):
        """Decode reuse and a second handoff must not replace the original P
        measurement; fake-PD has no such measurement, including when it is zero."""
        for prefill_hits, fake in ((0, False), (256, False), (0, True)):
            with self.subTest(prefill_hits=prefill_hits, fake=fake):
                params = SamplingParams()
                params.normalize(None)
                req = Req(
                    "cache-handoff",
                    "",
                    array("q", range(1024)),
                    params,
                    bootstrap_host=FAKE_BOOTSTRAP_HOST if fake else "prefill",
                    bootstrap_room=7,
                    vocab_size=2048,
                )
                self.assertIsNone(req.prefill_cached_tokens)
                processor = SchedulerBatchResultProcessor.__new__(
                    SchedulerBatchResultProcessor
                )
                object.__setattr__(
                    processor,
                    "model_config",
                    SimpleNamespace(self_opened_think_start_ids=[]),
                )
                queue = DecodeTransferQueue.__new__(DecodeTransferQueue)
                queue.scheduler = SimpleNamespace(
                    kv_checksum_computer=None, batch_result_processor=processor
                )
                queue.spec_algorithm = SpeculativeAlgorithm.NONE
                counts = torch.tensor([prefill_hits, prefill_hits, 0, 0, 0, 0, 0, 0])
                queue.metadata_buffers = SimpleNamespace(
                    get_buf=lambda idx: (
                        torch.tensor([11]),
                        counts,
                        *([None] * 11),
                        torch.tensor([7]),
                    ),
                    get_customized_info=lambda idx: None,
                )
                transfer = DecodeRequest(req, FakeReceiver(), metadata_buffer_index=0)
                queue._commit_transfer_to_req(transfer)
                expected = None if fake else prefill_hits
                self.assertEqual(req.prefill_cached_tokens, expected)
                self.assertEqual(
                    (req.cached_tokens, req.already_computed),
                    (prefill_hits, prefill_hits),
                )
                self.assertEqual(len(req.output_ids), 1)

                # Decode can reuse more of the prefix, then rebootstrap with a
                # later P snapshot. Neither replaces the request's original P.
                req.kv.req_pool_idx = 0
                req.prefix_len = 768
                req.extend_end = 1024
                batch = SimpleNamespace(
                    reqs=[req],
                    device="cpu",
                    req_to_token_pool=SimpleNamespace(
                        req_to_token=torch.arange(1024).reshape(1, -1)
                    ),
                    return_logprob=False,
                    model_config=SimpleNamespace(vocab_size=2048),
                )
                ScheduleBatchDisaggregationDecodeMixin.prepare_for_prebuilt(batch)
                self.assertEqual(req.cached_tokens, 768)
                self.assertEqual(req.prefill_cached_tokens, expected)
                counts[0] = 1024
                transfer.is_rebootstrap = True
                transfer.kv_receiver = FakeReceiver()
                queue._commit_transfer_to_req(transfer)
                self.assertEqual(req.prefill_cached_tokens, expected)
                self.assertEqual(
                    (req.cached_tokens, req.already_computed), (1024, 1024)
                )
                self.assertEqual(len(req.output_ids), 1)

    def test_each_request_stops_waiting_on_its_own_15th_try(self):
        """A dead prefill fails a waiting request on that request's 15th try, a
        backed-off attempt at a time. A late arrival keeps its own 15."""
        addr = "127.0.0.1:11500"
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue._max_ensure_retries = 15
        queue._ensure_retry_count = {}
        queue._ensure_retry_interval_max = 4.0
        queue._ensure_retry_interval = 1.0
        queue._ensure_last_attempt_time = {}
        queue.kv_manager = MagicMock()
        queue.kv_manager.try_ensure_parallel_info.return_value = (
            ParallelInfoState.FAILED
        )
        queue.kv_manager.has_parallel_info.return_value = False
        clock = SimpleNamespace(now=0.0)

        def waiting(rid):
            return DecodeRequest(
                req=SimpleNamespace(rid=rid),
                kv_receiver=MagicMock(),
                awaiting_prefill_dp_rank=True,
            )

        def poll_at(second, *reqs):
            # Attempts at 0, 1, 3, 7, 11, ... with a 4s cap.
            clock.now = (0, 1, 3)[second] if second < 3 else 3 + 4 * (second - 2)
            self.assertEqual(queue._ensure_prefill_info({addr: list(reqs)}), {})

        early, late = waiting("early"), waiting("late")
        with patch(
            "sglang.srt.disaggregation.decode.time",
            SimpleNamespace(monotonic=lambda: clock.now),
        ):
            for second in range(10):
                poll_at(second, early)
            for second in range(10, 14):
                poll_at(second, early, late)
            early.kv_receiver.abort.assert_not_called()
            poll_at(14, early, late)
            early.kv_receiver.abort.assert_called_once()
            self.assertFalse(early.awaiting_prefill_dp_rank)
            # Still throttled for the request that waits on.
            self.assertIn(addr, queue._ensure_last_attempt_time)
            for second in range(15, 24):
                poll_at(second, late)
            late.kv_receiver.abort.assert_not_called()
            poll_at(24, late)
        late.kv_receiver.abort.assert_called_once()
        self.assertFalse(late.awaiting_prefill_dp_rank)
        # The last waiter left: the address keeps no state.
        self.assertEqual(queue._ensure_last_attempt_time, {})

    def test_a_landed_background_lookup_is_taken_on_the_next_pass(self):
        """A backend whose lookup runs in the background says when it lands;
        the queue then asks at once instead of after the retry interval."""

        class BackgroundLookup:
            landed = False

            def try_ensure_parallel_info(self, bootstrap_addr):
                return (
                    ParallelInfoState.READY if self.landed else ParallelInfoState.FAILED
                )

            def has_parallel_info(self, bootstrap_addr):
                return self.landed

        addr = "127.0.0.1:11500"
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue._max_ensure_retries = 15
        queue._ensure_retry_count = {}
        queue._ensure_retry_interval_max = 4.0
        queue._ensure_retry_interval = 3600
        queue._ensure_last_attempt_time = {}
        queue.kv_manager = BackgroundLookup()
        waiting = DecodeRequest(
            req=SimpleNamespace(rid="waiting"),
            kv_receiver=MagicMock(),
            awaiting_prefill_dp_rank=True,
        )

        self.assertEqual(queue._ensure_prefill_info({addr: [waiting]}), {})
        self.assertEqual(queue._ensure_prefill_info({addr: [waiting]}), {})
        # Not landed: the interval still holds the second try back.
        self.assertEqual(waiting.prefill_info_attempts, 1)
        queue._ensure_last_attempt_time[addr] -= queue._ensure_retry_interval
        self.assertEqual(queue._ensure_prefill_info({addr: [waiting]}), {})
        self.assertEqual(waiting.prefill_info_attempts, 2)
        queue.kv_manager.landed = True
        self.assertEqual(
            queue._ensure_prefill_info({addr: [waiting]}), {addr: [waiting]}
        )
        self.assertEqual(queue._ensure_last_attempt_time, {})

    def test_a_request_after_others_left_gets_all_its_attempts(self):
        """Attempts count per request: a request that arrives after earlier ones
        to the address failed 14 times and left, under the same rid, is not
        aborted while the recovered prefill's lookup lands."""
        addr = "127.0.0.1:11500"
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue._max_ensure_retries = 15
        queue._ensure_retry_count = {}
        queue._ensure_retry_interval_max = 4.0
        queue._ensure_retry_interval = 0
        queue._ensure_last_attempt_time = {}
        queue.kv_manager = MagicMock()
        queue.kv_manager.has_parallel_info.return_value = False

        def waiting():
            return DecodeRequest(
                req=SimpleNamespace(rid="r"),
                kv_receiver=MagicMock(),
                awaiting_prefill_dp_rank=True,
            )

        gone = waiting()
        queue.kv_manager.try_ensure_parallel_info.return_value = (
            ParallelInfoState.FAILED
        )
        for _ in range(14):
            queue._ensure_prefill_info({addr: [gone]})
        gone.kv_receiver.abort.assert_not_called()

        later = waiting()
        # The prefill is back: the first poll starts its lookup, the next finds it.
        queue.kv_manager.try_ensure_parallel_info.side_effect = [
            ParallelInfoState.PENDING,
            ParallelInfoState.READY,
        ]
        self.assertEqual(queue._ensure_prefill_info({addr: [later]}), {})
        self.assertEqual(queue._ensure_prefill_info({addr: [later]}), {addr: [later]})
        later.kv_receiver.abort.assert_not_called()

    def test_a_waiting_lookup_is_tried_once_per_interval(self):
        """A backend whose call waits has no background
        lookup to report, so the queue keeps asking once per retry interval."""

        class WaitingLookup(BaseKVManager):
            tries = 0

            def __init__(self):
                pass

            def register_to_bootstrap(self):
                pass

            def try_ensure_parallel_info(self, bootstrap_addr):
                self.tries += 1
                return ParallelInfoState.FAILED

        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue._max_ensure_retries = 15
        queue._ensure_retry_count = {}
        queue._ensure_retry_interval_max = 4.0
        queue._ensure_retry_interval = 3600
        queue._ensure_last_attempt_time = {}
        queue.kv_manager = WaitingLookup()
        waiting = DecodeRequest(req=SimpleNamespace(rid="waiting"), kv_receiver=None)
        for _ in range(3):
            queue._ensure_prefill_info({"127.0.0.1:11500": [waiting]})
        self.assertEqual(queue.kv_manager.tries, 1)

    @patch("sglang.srt.disaggregation.decode.prepare_abort")
    def test_mooncake_failures_hold_destinations_even_without_optional_flag(
        self, mock_prepare_abort
    ):
        # A restore failure folds into the poll only once transport is terminal
        # (#43562), so Failed is the case that reaches this branch.
        for poll, restore_status in (
            (KVPoll.Failed, HiCacheRestoreResult.READY),
            (KVPoll.Failed, HiCacheRestoreResult.FAILED),
        ):
            with self.subTest(poll=poll, restore_status=restore_status):
                receiver = FakeReceiver()
                receiver.kv_mgr = SimpleNamespace(
                    requires_transfer_drain=True,
                    enable_deferred_decode_kv_release=True,
                )
                receiver.bootstrap_infos = [{"rank": 0}, {"rank": 1}]
                receiver.abort_notified = False
                receiver.abort = MagicMock()

                def ensure_abort_notified(*, force_arm=False, receiver=receiver):
                    receiver.abort()
                    receiver.abort_notified = True

                receiver.ensure_abort_notified = ensure_abort_notified
                req = FakeReq(
                    rid="failed-transfer", bootstrap_room=7, return_logprob=False
                )
                dreq = DecodeRequest(
                    req=req,
                    kv_receiver=receiver,
                    metadata_buffer_index=3,
                    hicache_restore_status=restore_status,
                )
                q = DecodeTransferQueue.__new__(DecodeTransferQueue)
                q.queue = decode_queue(ListKind.PD_RECEIVING, [dreq])
                q.enable_staging = False
                q.enable_host_receive = False
                q.enable_deferred_kv_release = False
                q.deferred_kv_release_timeout = 30
                q.gloo_group = MagicMock()
                q.request_retirer = leaving_retirer()
                q._deferred_releases = IndexedReqList(
                    ListKind.PD_RELEASING, req_of=lambda entry: entry[0].req
                )
                q.tp_rank = 0
                q._poll_with_metadata_gate = MagicMock(return_value=[poll])
                q._clean_hicache_prefetch_resources = MagicMock()
                q.req_to_metadata_buffer_idx_allocator = MagicMock()
                q.scheduler = MagicMock()
                q.scheduler.enable_decode_hicache = False
                q.scheduler.enable_hisparse = True
                q.scheduler.metrics_reporter.enable_metrics = False

                self.assertEqual(
                    q.move_transferred(IndexedReqList(ListKind.WAITING)), []
                )
                self.assertEqual(list(q.queue.items()), [])
                self.assertEqual(len(q._deferred_releases), 1)
                self.assertEqual(q._deferred_releases[0][3:], (3, 2))
                self.assertIs(dreq.kv_receiver, receiver)
                self.assertFalse(receiver.clear_called)
                q._clean_hicache_prefetch_resources.assert_not_called()
                self.assertIs(req.owner_list, q._deferred_releases)
                q.req_to_metadata_buffer_idx_allocator.free.assert_not_called()
                q.request_retirer.release.assert_not_called()
                receiver.abort.assert_called_once()

    def test_retracted_decode_requests_keep_scheduler_non_idle(self):
        scheduler = Scheduler.__new__(Scheduler)
        empty_request_lists(scheduler)
        scheduler.running_batch = SimpleNamespace(is_empty=lambda: True)
        scheduler.last_batch = None
        scheduler.inflight_steps = []
        scheduler.pause_state = SimpleNamespace(paused=False)
        scheduler.request_receiver = SimpleNamespace(has_pending=lambda: False)
        scheduler.enable_hierarchical_cache = False
        scheduler.enable_lmcache = False
        scheduler.enable_unified_cache_external_linker = False
        prealloc = DecodePreallocQueue.__new__(DecodePreallocQueue)
        prealloc.queue = decode_queue(ListKind.PD_PREALLOC)
        prealloc.retracted_queue = IndexedReqList(ListKind.PD_RETRACTED)
        prealloc.held_rebootstrap_reqs = IndexedReqList(ListKind.PD_HELD)
        scheduler.disagg_decode_prealloc_queue = prealloc
        transfer = DecodeTransferQueue.__new__(DecodeTransferQueue)
        transfer.queue = decode_queue(ListKind.PD_RECEIVING)
        transfer._deferred_releases = IndexedReqList(
            ListKind.PD_RELEASING, req_of=lambda entry: entry[0].req
        )
        transfer._failed_deferred_releases = []
        scheduler.disagg_decode_transfer_queue = transfer
        mode = patch(
            "sglang.srt.managers.scheduler.current_disaggregation_mode",
            return_value=DisaggregationMode.DECODE,
        )
        mode.start()
        self.addCleanup(mode.stop)
        req = FakeReq(rid="retracted")
        move([req], prealloc.retracted_queue)
        self.assertFalse(scheduler.is_fully_idle())
        leaving_retirer().release(req, checkpoint=False)
        self.assertTrue(scheduler.is_fully_idle())
        transfer._failed_deferred_releases.append(DecodeRequest(req, FakeReceiver()))
        self.assertFalse(scheduler.is_fully_idle())
        # Quarantined buffers have no GPU forward to carry a health response;
        # permit a fresh health request while still blocking cache flush/offload.
        self.assertTrue(scheduler.is_fully_idle(for_health_check=True))

    @staticmethod
    def _pending_decode_req(room):
        return DecodeRequest(
            req=FakeReq(
                rid=str(room),
                bootstrap_host="127.0.0.1",
                bootstrap_port=11500,
                bootstrap_room=room,
                disagg_prefill_dp_rank=None,
                finished_reason=None,
            ),
            kv_receiver=MagicMock(),
            awaiting_prefill_dp_rank=True,
        )

    @staticmethod
    def _answered(answers):
        future = Future()
        future.set_result(answers)
        return future

    @staticmethod
    def _ensure_info_queue(addr, state, *, cached=False):
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue._max_ensure_retries = 15
        queue._ensure_retry_count = {}
        queue._ensure_retry_interval = 1.0
        queue._ensure_retry_interval_max = 4.0
        queue._ensure_last_attempt_time = {}
        queue.kv_manager = MagicMock()
        queue.kv_manager.has_parallel_info.side_effect = lambda key: (
            cached and key == addr
        )
        queue.kv_manager.try_ensure_parallel_info.return_value = state
        return queue

    def _dp_rank_queue(self, reqs, futures):
        addr = "127.0.0.1:11500"
        queue = self._ensure_info_queue(addr, ParallelInfoState.READY, cached=True)
        queue.queue = decode_queue(ListKind.PD_PREALLOC, reqs)
        queue._prefill_dp_rank_queries = {}
        queue.kv_manager.prefill_info_table = {
            addr: SimpleNamespace(dp_size=4, follow_bootstrap_room=False)
        }
        queue.kv_manager.parallel_info_epoch.return_value = 0
        queue.kv_manager.submit_dp_rank_query.side_effect = futures
        return queue

    def test_prefetches_prefill_dp_rank_query(self):
        first = self._pending_decode_req(7)
        tail = self._pending_decode_req(8)
        second = Future()
        queue = self._dp_rank_queue([first], [self._answered({"7": 1}), second])
        queue.prefetch_prefill_dp_rank_queries()
        queue.kv_manager.submit_dp_rank_query.assert_called_once_with(
            bootstrap_addr="127.0.0.1:11500", bootstrap_rooms=[7]
        )
        move([tail], queue.queue)
        queue._resolve_pending_reqs()
        first.kv_receiver.init.assert_called_once_with(1)
        tail.kv_receiver.init.assert_not_called()
        self.assertEqual(queue._reqs_awaiting_prefill_dp_rank(), [tail])
        second.set_result({"8": 2})
        queue._resolve_pending_reqs()
        tail.kv_receiver.init.assert_called_once_with(2)
        self.assertEqual(queue._reqs_awaiting_prefill_dp_rank(), [])

    def test_ensure_prefill_info_tolerates_cleared_receiver(self):
        req = self._pending_decode_req(7)
        req.kv_receiver = None
        queue = self._dp_rank_queue([req], [])
        queue._resolve_pending_reqs()
        self.assertEqual(queue._reqs_awaiting_prefill_dp_rank(), [])
        queue.kv_manager.submit_dp_rank_query.assert_not_called()

    def test_unresolved_dp_rank_query_defers_instead_of_blocking(self):
        req = self._pending_decode_req(7)
        pending_future = Future()  # deliberately never resolved
        queue = self._dp_rank_queue([req], [pending_future])

        queue._resolve_pending_reqs()
        queue._resolve_pending_reqs()

        queue.kv_manager.submit_dp_rank_query.assert_called_once()
        req.kv_receiver.init.assert_not_called()
        self.assertEqual(queue._reqs_awaiting_prefill_dp_rank(), [req])
        self.assertFalse(pending_future.cancelled())

    def test_dp_rank_answer_does_not_cover_a_later_request_reusing_the_room(self):
        """An answer is bound to the request that asked, not to its room: a new
        request that reuses the room is asked about again."""
        old = self._pending_decode_req(7)
        lookup = Future()
        queue = self._dp_rank_queue([old], [lookup, Future()])
        queue._resolve_pending_reqs()

        new = self._pending_decode_req(7)
        leaving_retirer().release(old.req, checkpoint=False)
        move([new], queue.queue)
        lookup.set_result({"7": 1})
        queue._resolve_pending_reqs()

        new.kv_receiver.init.assert_not_called()
        self.assertEqual(queue._reqs_awaiting_prefill_dp_rank(), [new])
        self.assertEqual(queue.kv_manager.submit_dp_rank_query.call_count, 2)

    def test_dp_rank_answer_from_before_eviction_is_discarded(self):
        req = self._pending_decode_req(7)
        queue = self._dp_rank_queue([req], [self._answered({"7": 1}), Future()])
        queue.kv_manager.parallel_info_epoch.side_effect = [0, 1, 1]

        queue._resolve_pending_reqs()
        queue._resolve_pending_reqs()

        req.kv_receiver.init.assert_not_called()
        self.assertEqual(queue._reqs_awaiting_prefill_dp_rank(), [req])

    def test_steady_arrivals_are_never_aborted_by_the_dp_rank_lookup(self):
        """With requests arriving every cycle, some request is always waiting for
        its room to be registered on the prefill; that must not count as one
        lookup stuck for the whole handshake timeout and abort fresh arrivals."""
        queue = self._dp_rank_queue([], [])
        registered = set()
        in_flight = []

        def submit_dp_rank_query(*, bootstrap_addr, bootstrap_rooms):
            future = Future()
            in_flight.append((future, list(bootstrap_rooms)))
            return future

        queue.kv_manager.submit_dp_rank_query.side_effect = submit_dp_rank_query
        arrived = []
        now = 1000.0
        for room in range(1, 801):
            now += 1.0
            with patch(
                "sglang.srt.disaggregation.decode.time.monotonic", return_value=now
            ):
                registered.update(range(1, room))  # prefill lags by one cycle
                decode_req = self._pending_decode_req(room)
                arrived.append(decode_req)
                move([decode_req], queue.queue)
                queue.prefetch_prefill_dp_rank_queries()
                queue._resolve_pending_reqs()
            for future, rooms in in_flight:
                future.set_result({str(r): 0 for r in rooms if r in registered})
            in_flight.clear()

        for decode_req in arrived:
            decode_req.kv_receiver.abort.assert_not_called()
        self.assertTrue(all(r.kv_receiver.init.called for r in arrived[:-2]))

    def test_pending_topology_fetch_does_not_consume_retry_budget(self):
        addr = "127.0.0.1:11500"
        queue = self._ensure_info_queue(addr, ParallelInfoState.PENDING)
        req = self._pending_decode_req(7)

        with patch(
            "sglang.srt.disaggregation.decode.time.monotonic", return_value=100.0
        ):
            for _ in range(50):
                ready = queue._ensure_prefill_info({addr: [req]})

        self.assertEqual(ready, {})
        self.assertTrue(req.awaiting_prefill_dp_rank)
        self.assertEqual(req.prefill_info_attempts, 0)
        self.assertEqual(queue._ensure_retry_count, {})
        self.assertEqual(queue._ensure_last_attempt_time, {})
        self.assertEqual(
            queue.kv_manager.try_ensure_parallel_info.call_count,
            50,
        )
        req.kv_receiver.abort.assert_not_called()

    def test_completed_pending_fetch_is_consumed_without_retry_delay(self):
        addr = "127.0.0.1:11500"
        queue = self._ensure_info_queue(addr, ParallelInfoState.PENDING)
        queue.kv_manager.try_ensure_parallel_info.side_effect = [
            ParallelInfoState.PENDING,
            ParallelInfoState.READY,
        ]
        req = self._pending_decode_req(7)

        with patch(
            "sglang.srt.disaggregation.decode.time.monotonic", return_value=100.0
        ):
            first_ready = queue._ensure_prefill_info({addr: [req]})
            second_ready = queue._ensure_prefill_info({addr: [req]})

        self.assertEqual(first_ready, {})
        self.assertEqual(second_ready, {addr: [req]})
        self.assertEqual(req.prefill_info_attempts, 0)
        self.assertEqual(
            queue.kv_manager.try_ensure_parallel_info.call_count,
            2,
        )

    def test_failed_topology_fetch_still_consumes_retry_budget(self):
        addr = "127.0.0.1:11500"
        queue = self._ensure_info_queue(addr, ParallelInfoState.FAILED)
        queue._max_ensure_retries = 2
        req = self._pending_decode_req(7)

        ready = queue._ensure_prefill_info({addr: [req]})
        self.assertEqual(ready, {})
        self.assertTrue(req.awaiting_prefill_dp_rank)
        self.assertEqual(queue._ensure_retry_count[addr], 1)

        queue._ensure_last_attempt_time = {}
        ready = queue._ensure_prefill_info({addr: [req]})
        self.assertEqual(ready, {})
        self.assertFalse(req.awaiting_prefill_dp_rank)
        req.kv_receiver.abort.assert_called_once()
        self.assertNotIn(addr, queue._ensure_retry_count)

    def test_topology_retry_delay_backs_off_and_caps(self):
        addr = "127.0.0.1:11500"
        queue = self._ensure_info_queue(addr, ParallelInfoState.FAILED)

        delays = []
        for count in range(7):
            queue._ensure_retry_count = {addr: count}
            delays.append(queue._retry_delay_for(addr))

        self.assertEqual(delays, [1.0, 1.0, 2.0, 4.0, 4.0, 4.0, 4.0])

    def test_cached_topology_is_consumed_before_the_pacing_gate(self):
        addr = "127.0.0.1:11500"
        queue = self._ensure_info_queue(addr, ParallelInfoState.FAILED, cached=True)
        queue._ensure_retry_count = {addr: 3}
        queue._ensure_last_attempt_time = {addr: time.monotonic()}
        req = self._pending_decode_req(7)

        ready = queue._ensure_prefill_info({addr: [req]})

        self.assertEqual(ready, {addr: [req]})
        self.assertEqual(req.prefill_info_attempts, 0)
        queue.kv_manager.try_ensure_parallel_info.assert_not_called()
        self.assertNotIn(addr, queue._ensure_retry_count)
        self.assertNotIn(addr, queue._ensure_last_attempt_time)

    def test_missing_dp_rank_future_is_submitted_async(self):
        """A newly ingested request must not use the synchronous query fallback."""
        req = self._pending_decode_req(7)
        queue = self._dp_rank_queue([req], [Future()])

        with patch(
            "sglang.srt.disaggregation.decode.CommonKVReceiver.query_prefill_dp_ranks"
        ) as query:
            queue._resolve_pending_reqs()

        query.assert_not_called()
        queue.kv_manager.submit_dp_rank_query.assert_called_once_with(
            bootstrap_addr="127.0.0.1:11500", bootstrap_rooms=[7]
        )
        req.kv_receiver.init.assert_not_called()
        self.assertEqual(queue._reqs_awaiting_prefill_dp_rank(), [req])


class TestHeldDestinationPublication(CustomTestCase):
    def setUp(self):
        super().setUp()
        _run_as_single_rank(self)
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def make_queue(self):
        queue = DecodeTransferQueue.__new__(DecodeTransferQueue)
        queue.gloo_group = object()
        receiver = SimpleNamespace(
            poll=MagicMock(return_value=KVPoll.WaitingForInput),
            send_metadata=MagicMock(),
        )
        event = SimpleNamespace(query=MagicMock(return_value=True))
        entry = SimpleNamespace(
            req=FakeReq(),
            kv_receiver=receiver,
            pending_metadata=(event, ("pages", 3, None), {}),
            pending_receive=None,
            is_rebootstrap=False,
        )
        queue.queue = decode_queue(ListKind.PD_RECEIVING, [entry])
        return queue, entry, event, receiver

    def test_waits_for_every_rank_and_sends_once(self):
        queue, entry, event, receiver = self.make_queue()
        with (
            patch("torch.distributed.get_world_size", return_value=2),
            patch("torch.distributed.all_reduce") as reduce,
        ):
            # This rank finished its forward; another rank is still writing.
            reduce.side_effect = lambda flags, **_: flags.zero_()
            queue.publish_pending_metadata()
            receiver.send_metadata.assert_not_called()
            self.assertIsNotNone(entry.pending_metadata)

            # The local forward is now the one that still needs to finish.
            reduce.side_effect = None
            event.query.return_value = False
            queue.publish_pending_metadata()
            receiver.send_metadata.assert_not_called()

            event.query.return_value = True
            queue.publish_pending_metadata()
            queue.publish_pending_metadata()
            receiver.send_metadata.assert_called_once_with("pages", 3, None)
            self.assertIsNone(entry.pending_metadata)

    def test_failed_receiver_keeps_destination_unpublished(self):
        queue, entry, _, receiver = self.make_queue()
        receiver.poll.return_value = KVPoll.Failed
        queue.publish_pending_metadata()
        receiver.send_metadata.assert_not_called()
        self.assertIsNotNone(entry.pending_metadata)

    def test_publishes_while_retracted_requests_wait(self):
        queue, _, _, receiver = self.make_queue()
        queue.resolve_deferred_releases = MagicMock()
        prealloc = SimpleNamespace(
            publish_pending_destinations=MagicMock(),
            move_resumed=lambda dst: None,
            retracted_queue=[object()],
        )
        scheduler = SimpleNamespace(
            scheduler_stage_metrics=None,
            polling_count=0,
            polling_interval=2,
            tree_cache=SimpleNamespace(linker=None),
            enable_decode_hicache=False,
            disagg_decode_prealloc_queue=prealloc,
            disagg_decode_transfer_queue=queue,
            waiting_queue=IndexedReqList(ListKind.WAITING),
        )
        SchedulerDisaggregationDecodeMixin.process_decode_queue(scheduler)
        receiver.send_metadata.assert_called_once_with("pages", 3, None)


class _GateReceiver:
    def __init__(self, poll):
        self._poll = poll
        self.kv_mgr = SimpleNamespace(
            requires_transfer_drain=False, enable_deferred_decode_kv_release=False
        )
        self.require_staging = False

    def poll(self):
        return self._poll

    def clear(self):
        pass

    def failure_exception(self):
        raise KVTransferError(
            7, "Failed due to an unknown reason from another rank", True
        )


def _gated_decode_req(poll, restore_status):
    return DecodeRequest(
        req=FakeReq(rid="r", bootstrap_room=7, return_logprob=False),
        kv_receiver=_GateReceiver(poll),
        metadata_buffer_index=3,
        hicache_restore_status=restore_status,
        pending_metadata=None,
        pending_receive=None,
    )


class TestDecodeHiCacheRestoreGate(CustomTestCase):
    def setUp(self):
        super().setUp()
        _run_as_single_rank(self)

    def test_gate_folds_restore_outcome_into_terminal_poll_only(self):
        cases = [
            (KVPoll.Success, HiCacheRestoreResult.READY, KVPoll.Success),
            (KVPoll.Success, HiCacheRestoreResult.PENDING, KVPoll.Transferring),
            (KVPoll.Success, HiCacheRestoreResult.FAILED, KVPoll.Failed),
            (KVPoll.Transferring, HiCacheRestoreResult.FAILED, KVPoll.Transferring),
            (
                KVPoll.WaitingForInput,
                HiCacheRestoreResult.FAILED,
                KVPoll.WaitingForInput,
            ),
            (KVPoll.Failed, HiCacheRestoreResult.PENDING, KVPoll.Failed),
        ]
        for poll, status, expected in cases:
            with self.subTest(poll=poll, status=status):
                gated = HiCacheRestoreGatedKVReceiver(_gated_decode_req(poll, status))
                self.assertEqual(gated.poll(), expected)

    @patch("sglang.srt.disaggregation.decode.prepare_abort")
    def test_move_transferred_branches_on_reduced_poll_only(self, mock_prepare_abort):
        def make_queue(decode_req, peer_poll):
            queue = DecodeTransferQueue.__new__(DecodeTransferQueue)
            queue.queue = decode_queue(ListKind.PD_RECEIVING, [decode_req])
            queue.enable_staging = False
            queue.enable_host_receive = False
            queue.enable_deferred_kv_release = False
            queue.gloo_group = MagicMock()
            queue.req_to_metadata_buffer_idx_allocator = MagicMock()
            queue.tp_rank = 0
            queue.tree_cache = MagicMock()
            queue.metadata_buffers = SimpleNamespace(bootstrap_room=[None] * 4)
            queue.metadata_buffers.clear_slot = lambda idx: (
                queue.metadata_buffers.bootstrap_room.__setitem__(idx, 0)
            )
            queue._clean_hicache_prefetch_resources = MagicMock()
            queue._commit_transfer_to_req = MagicMock()
            queue._record_transfer_failure = MagicMock()
            queue.request_retirer = leaving_retirer()
            scheduler = MagicMock()
            scheduler.enable_decode_hicache = True
            scheduler.enable_hisparse = False
            scheduler.metrics_reporter.enable_metrics = False
            queue.scheduler = scheduler

            def reduce_with_peer(
                pollers, group, decode_reqs=None, metadata_buffers=None
            ):
                return [min(int(p.poll()), int(peer_poll)) for p in pollers]

            patcher = patch(
                "sglang.srt.disaggregation.decode.poll_and_all_reduce",
                side_effect=reduce_with_peer,
            )
            patcher.start()
            self.addCleanup(patcher.stop)
            return queue

        decode_req = _gated_decode_req(KVPoll.Success, HiCacheRestoreResult.FAILED)
        queue = make_queue(decode_req, peer_poll=KVPoll.Failed)
        self.assertEqual(queue.move_transferred(IndexedReqList(ListKind.WAITING)), [])
        self.assertEqual(list(queue.queue.items()), [])
        queue._commit_transfer_to_req.assert_not_called()
        queue._record_transfer_failure.assert_called_once_with("HiCache restore failed")
        mock_prepare_abort.assert_called_once()

        mock_prepare_abort.reset_mock()
        decode_req = _gated_decode_req(KVPoll.Success, HiCacheRestoreResult.READY)
        queue = make_queue(decode_req, peer_poll=KVPoll.Failed)
        self.assertEqual(queue.move_transferred(IndexedReqList(ListKind.WAITING)), [])
        queue._commit_transfer_to_req.assert_not_called()
        queue._record_transfer_failure.assert_called_once_with(
            "Failed due to an unknown reason from another rank"
        )
        mock_prepare_abort.assert_called_once()

        mock_prepare_abort.reset_mock()
        decode_req = _gated_decode_req(KVPoll.Transferring, HiCacheRestoreResult.FAILED)
        queue = make_queue(decode_req, peer_poll=KVPoll.Success)
        self.assertEqual(queue.move_transferred(IndexedReqList(ListKind.WAITING)), [])
        self.assertEqual(list(queue.queue.items()), [decode_req])
        mock_prepare_abort.assert_not_called()
        queue.request_retirer.release.assert_not_called()


class _PollingReceiver:
    def __init__(self, poll=KVPoll.WaitingForInput):
        self.clear_called = False
        self.conclude_state = None
        self._poll = poll
        self.send_metadata = MagicMock()

    def poll(self):
        return self._poll

    def clear(self):
        self.clear_called = True

    def failure_exception(self):
        return None


def _local_reduce(flags, group, op):
    return flags


class _HoldingStorage:
    """The storage surface a deferred publish uses: the move count, the
    receive-row hold, and network-transfer recording (none: no rows move)."""

    owner = "full"

    def __init__(self, epochs=(0,)):
        self._epochs = iter(epochs)
        self._epoch = 0
        self.holds = {}
        self.ended = []
        self.recorded = []

    def move_epoch(self):
        self._epoch = next(self._epochs, self._epoch)
        return self._epoch

    def hold_receive_rows(self, req, *, token_start, token_end, signal):
        self.holds[req.rid] = (token_start, token_end, signal)

    def end_receive_hold(self, req):
        self.holds.pop(req.rid, None)
        self.ended.append(req.rid)

    def wire_entries(self):
        return ()

    def record_network_transfer(self, req, *, pages, page_size, states, writes, peer):
        self.recorded.append((req.rid, self.owner, list(np.asarray(pages))))


def _patch_decode_queue_env(test: unittest.TestCase) -> None:
    """Publish a dummy server config, stub the CUDA stream calls, and route
    kv_storage_of to ``test.storage``, which a test may replace."""
    reset_context()
    test.addCleanup(reset_context)
    publish(ServerArgs(model_path="dummy"), role="tokenizer")
    for target in ("stream", "current_stream", "Event"):
        patcher = patch(f"sglang.srt.disaggregation.decode.torch.cuda.{target}")
        patcher.start()
        test.addCleanup(patcher.stop)
    test.storage = _HoldingStorage()
    patcher = patch(
        "sglang.srt.disaggregation.decode.kv_storage_of",
        side_effect=lambda *_: test.storage,
    )
    patcher.start()
    test.addCleanup(patcher.stop)


def _deferring_queue(decode_reqs):
    queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
    queue.pp_size = 1
    queue.gloo_group = object()
    queue.queue = decode_queue(ListKind.PD_PREALLOC, decode_reqs)
    queue.retracted_queue = []
    queue.num_reserved_decode_tokens = 0
    queue._num_published_destinations = 0
    queue._defer_publish = True
    queue._pending_publish = []
    queue._publish_stream = MagicMock()
    queue._resolve_pending_reqs = MagicMock()
    queue._update_handshake_waiters = MagicMock()
    queue._uses_swa_tail_prealloc = MagicMock(return_value=False)
    queue._uses_swa_reservation = MagicMock(return_value=False)
    queue._allocatable_token_budgets = MagicMock(return_value=1000)
    queue._prealloc_reservation_fits = MagicMock(return_value=True)
    queue.req_to_token_pool = MagicMock()
    queue.req_to_token_pool.available_size.return_value = 4
    queue.req_to_token_pool.holds_state_slots = False
    queue.req_to_token_pool.req_to_token = torch.arange(32).reshape(4, 8)

    def pre_alloc(req, *args):
        req.kv.req_pool_idx = 1
        return queue.req_to_token_pool.req_to_token[1, : len(req.origin_input_ids)]

    queue._pre_alloc = MagicMock(side_effect=pre_alloc)
    queue.draft_kv_ring = None
    queue.req_to_metadata_buffer_idx_allocator = ReqToMetadataIdxAllocator(4)
    queue.token_to_kv_pool_allocator = SimpleNamespace(
        page_size=1,
        state=None,
        translate_kv_indices_for_transfer=lambda indices: indices,
        window_pool_names=lambda: (),
        request_allocators={},
    )
    queue.kv_manager = SimpleNamespace(
        kv_args=SimpleNamespace(state_types=[], state_sub_pools=[])
    )
    queue.transfer_queue = SimpleNamespace(
        queue=decode_queue(ListKind.PD_RECEIVING),
        enable_staging=False,
        enable_deferred_kv_release=False,
    )
    queue.tree_cache = MagicMock()
    queue.scheduler = MagicMock(
        enable_priority_scheduling=False,
        enable_hisparse=False,
        enable_lora=False,
        enable_decode_hicache=False,
    )
    queue.scheduler.running_batch.reqs = []
    return queue


def _decode_req(receiver):
    req = FakeReq(
        rid="deferred",
        origin_input_ids=[1] * 5,
        output_ids=[],
        kv=ReqKvInfo(),
        finished_reason=None,
        sampling_params=SimpleNamespace(max_new_tokens=4),
        time_stats=MagicMock(),
    )
    return DecodeRequest(req=req, kv_receiver=receiver, waiting_for_input=True)


class TestDeferredDestinationPublish(CustomTestCase):
    def setUp(self):
        _patch_decode_queue_env(self)

    @staticmethod
    def _pending(decode_req):
        decode_req.awaiting_publish = True
        return _PendingPublish(
            allocated=MagicMock(),
            decode_req=decode_req,
            dst_kv_indices=torch.arange(4),
            prefix_len=0,
            total_prefix_len=0,
            fill_len=4,
        )

    def test_deferred_destination_keeps_its_metadata_slot_until_published(self):
        # The transfer queue frees the metadata slot of any request it fails, so
        # a deferred request must own one before joining the queue, and the
        # publish must send that slot instead of taking a second one.
        receiver = _PollingReceiver()
        decode_req = _decode_req(receiver)
        queue = _deferring_queue([decode_req])

        self.assertEqual(
            queue.move_preallocated(queue.transfer_queue.queue), ([decode_req], [])
        )

        receiver.send_metadata.assert_not_called()
        self.assertTrue(decode_req.awaiting_publish)
        self.assertEqual(decode_req.metadata_buffer_index, 0)
        self.assertEqual(queue.req_to_metadata_buffer_idx_allocator.available_size(), 3)
        entry_time = decode_req.req.time_stats.set_decode_transfer_queue_entry_time
        entry_time.assert_called_once()

        allocated = queue._pending_publish[0].allocated
        with patch(
            "sglang.srt.disaggregation.decode.all_reduce_flags",
            side_effect=_local_reduce,
        ):
            queue.publish_pending_destinations()

        queue._publish_stream.wait_event.assert_called_once_with(allocated)
        receiver.send_metadata.assert_called_once()
        entry_time.assert_called_once()
        page_indices, metadata_index, state_indices = (
            receiver.send_metadata.call_args.args
        )
        self.assertEqual(page_indices.tolist(), [8, 9, 10, 11, 12])
        self.assertEqual(metadata_index, 0)
        self.assertEqual(queue.req_to_metadata_buffer_idx_allocator.available_size(), 3)
        self.assertFalse(decode_req.awaiting_publish)
        self.assertEqual(queue._pending_publish, [])
        self.assertFalse(queue.has_published_destinations)

    def test_deferred_publish_waits_for_a_page_move_since_its_allocation(self):
        """A page move between the allocation and the deferred publish rebinds
        the destination ids on the schedule stream, so the publish reads them
        back after that stream instead of after the allocation alone."""
        receiver = _PollingReceiver()
        decode_req = _decode_req(receiver)
        queue = _deferring_queue([decode_req])
        # A relief that could not keep the held rows moved pages in between.
        self.storage = _HoldingStorage(epochs=(0, 1))
        self.assertEqual(
            queue.move_preallocated(queue.transfer_queue.queue), ([decode_req], [])
        )
        with patch(
            "sglang.srt.disaggregation.decode.all_reduce_flags",
            side_effect=_local_reduce,
        ):
            queue.publish_pending_destinations()

        queue._publish_stream.wait_event.assert_not_called()
        queue._publish_stream.wait_stream.assert_called_once()
        receiver.send_metadata.assert_called_once()
        self.assertEqual(self.storage.ended, ["deferred"])

    def test_inline_publish_holds_the_send_until_the_forward_is_done(self):
        """Where the deferred publish is off (staging, HiSparse, no WAR
        barrier), overlap still reuses pages the in-flight forward may write, so
        the inline publish records an event on the forward stream and holds the
        send for the transfer queue."""
        receiver = _PollingReceiver()
        decode_req = _decode_req(receiver)
        queue = _deferring_queue([decode_req])
        queue._defer_publish = False
        recorded = []
        ready = SimpleNamespace(record=lambda stream: recorded.append(stream))
        queue.scheduler.device_module = SimpleNamespace(Event=lambda: ready)
        queue.scheduler.forward_stream = object()

        self.assertEqual(
            queue.move_preallocated(queue.transfer_queue.queue), ([decode_req], [])
        )

        receiver.send_metadata.assert_not_called()
        self.assertEqual(recorded, [queue.scheduler.forward_stream])
        self.assertFalse(decode_req.awaiting_publish)
        event, args, kwargs = decode_req.pending_metadata
        self.assertIs(event, ready)
        self.assertEqual(args[0].tolist(), [8, 9, 10, 11, 12])
        self.assertEqual(args[1], decode_req.metadata_buffer_index)
        self.assertEqual(kwargs, {"decode_prefix_len": 0})
        self.assertEqual(decode_req.metadata_buffer_index, 0)

    def test_staging_readback_preserves_payload_and_waits_for_both_events(self):
        payloads = []
        original_empty, original_copy = torch.empty, torch.Tensor.copy_
        for master, staging in ((False, True), (True, False), (True, True)):
            receiver = _PollingReceiver()
            receiver.require_staging = True
            entry = _decode_req(receiver)
            entry.req.bootstrap_room, entry.req.bootstrap_host = 17, "127.0.0.1"
            queue = _deferring_queue([entry])
            queue._defer_publish = False
            forward_done, readback_done = MagicMock(), MagicMock()
            forward_done.query.return_value = readback_done.query.return_value = False
            queue.scheduler.device_module = SimpleNamespace(Event=lambda: forward_done)
            queue.scheduler.forward_stream = object()
            queue.transfer_queue.enable_staging = staging
            queue.transfer_queue.staging_handler = MagicMock()
            queue.token_to_kv_pool_allocator.page_size = 2
            queue.token_to_kv_pool_allocator.state_ids = lambda _: SimpleNamespace(
                ids=lambda x: x + 100
            )
            queue.req_to_token_pool.req_index_to_mamba_index_mapping = torch.arange(
                4
            ).reshape(4, 1)
            queue.kv_manager.kv_args.state_types = [StateType.MAMBA]
            queue.kv_manager.kv_args.state_sub_pools = [None]
            # A held send re-reads its rows' ids at publish.
            queue.scheduler.disagg_decode_prealloc_queue = queue

            def pinned_empty(shape, *, dtype, pin_memory):
                return original_empty(shape, dtype=dtype)

            def copy(host, device, *, non_blocking):
                self.assertTrue(non_blocking)
                return original_copy(host, device)

            with (
                envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.override(master),
                patch(
                    "sglang.srt.disaggregation.decode.torch.cuda.is_available",
                    return_value=True,
                ),
                patch(
                    "sglang.srt.disaggregation.decode.torch.cuda.Event",
                    return_value=readback_done,
                ),
                patch(
                    "sglang.srt.disaggregation.decode.torch.empty",
                    side_effect=pinned_empty,
                ),
                patch.object(torch.Tensor, "copy_", copy),
            ):
                queue.move_preallocated(queue.transfer_queue.queue)
            transfer = DecodeTransferQueue.__new__(DecodeTransferQueue)
            transfer.queue = queue.transfer_queue.queue
            transfer.gloo_group = object()
            transfer.scheduler = queue.scheduler
            with patch(
                "sglang.srt.disaggregation.decode.all_reduce_flags",
                side_effect=_local_reduce,
            ):
                transfer.publish_pending_metadata()
                receiver.send_metadata.assert_not_called()
                forward_done.query.return_value = True
                transfer.publish_pending_metadata()
                self.assertEqual(
                    receiver.send_metadata.call_count, int(not (master and staging))
                )
                readback_done.query.return_value = True
                transfer.publish_pending_metadata()
            receiver.send_metadata.assert_called_once()
            pages, slot, states = receiver.send_metadata.call_args.args
            payloads.append(
                (
                    pages.tolist(),
                    slot,
                    [[x.tolist() for x in part] for part in states],
                    receiver.send_metadata.call_args.kwargs,
                )
            )
            self.assertIsNone(entry.pending_metadata)
        self.assertEqual(payloads[0], payloads[1])
        self.assertEqual(payloads[1], payloads[2])
        self.assertEqual(
            payloads[1], ([4, 5, 6], 0, [[[101]]], {"decode_prefix_len": 0})
        )

    def test_inline_publish_holds_its_rows_until_the_send(self):
        """REGRESSION: the inline publish holds its rows, not records them as
        the peer's, until the send, which re-reads their ids after a page move."""
        receiver = _PollingReceiver()
        decode_req = _decode_req(receiver)
        queue = _deferring_queue([decode_req])
        queue._defer_publish = False
        ready = MagicMock()
        ready.query.return_value = True
        queue.scheduler.device_module = SimpleNamespace(Event=lambda: ready)
        queue.scheduler.disagg_decode_prealloc_queue = queue
        # A page moves between the hold and the send.
        self.storage = _HoldingStorage(epochs=(0, 1))

        self.assertEqual(
            queue.move_preallocated(queue.transfer_queue.queue), ([decode_req], [])
        )
        self.assertIn(decode_req.req.rid, self.storage.holds)
        self.assertEqual(self.storage.recorded, [])
        receiver.send_metadata.assert_not_called()

        moved = queue.token_to_kv_pool_allocator
        moved.translate_kv_indices_for_transfer = lambda indices: indices + 100
        transfer = DecodeTransferQueue.__new__(DecodeTransferQueue)
        transfer.queue = queue.transfer_queue.queue
        transfer.gloo_group = object()
        transfer.scheduler = queue.scheduler
        with patch(
            "sglang.srt.disaggregation.decode.all_reduce_flags",
            side_effect=_local_reduce,
        ):
            transfer.publish_pending_metadata()

        receiver.send_metadata.assert_called_once()
        page_indices = receiver.send_metadata.call_args.args[0]
        self.assertEqual(page_indices.tolist(), [108, 109, 110, 111, 112])
        self.assertEqual(
            self.storage.recorded,
            [(decode_req.req.rid, "full", [108, 109, 110, 111, 112])],
        )
        self.assertEqual(self.storage.ended, [decode_req.req.rid])
        self.assertIsNone(decode_req.pending_receive)

    def test_recompute_waits_for_held_metadata_to_be_sent(self):
        receiver = _PollingReceiver()
        decode_req = _decode_req(receiver)
        decode_req.is_rebootstrap = True
        queue = _deferring_queue([decode_req])
        queue._defer_publish = False
        ready = MagicMock()
        ready.query.return_value = False
        queue.scheduler.device_module = SimpleNamespace(Event=lambda: ready)
        queue.scheduler.disagg_decode_prealloc_queue = queue
        queue._submit_prefill_recompute = MagicMock(
            side_effect=lambda _: receiver.send_metadata.assert_called_once()
        )

        queue.move_preallocated(queue.transfer_queue.queue)
        queue._submit_prefill_recompute.assert_not_called()
        transfer = DecodeTransferQueue.__new__(DecodeTransferQueue)
        transfer.queue = queue.transfer_queue.queue
        transfer.gloo_group = object()
        transfer.scheduler = queue.scheduler
        with patch(
            "sglang.srt.disaggregation.decode.all_reduce_flags",
            side_effect=_local_reduce,
        ):
            transfer.publish_pending_metadata()
            queue._submit_prefill_recompute.assert_not_called()
            ready.query.return_value = True
            transfer.publish_pending_metadata()
        queue._submit_prefill_recompute.assert_called_once_with(decode_req)

    def test_deferred_destination_holds_its_rows_until_published(self):
        """A later allocation in the same pop must not move a deferred
        request's rows before its publish reads their ids back. Unified memory
        keeps no pool-wide move gate: the deferral holds the request's receive
        rows in place, which a relief keeps whenever it can, until the publish
        has recorded the rows' transfer."""
        queue = _deferring_queue([_decode_req(_PollingReceiver())])

        queue.move_preallocated(queue.transfer_queue.queue)

        start, end, signal = self.storage.holds["deferred"]
        self.assertEqual((start, end), (0, 5))
        self.assertIs(signal, queue._pending_publish[0].allocated)
        self.assertFalse(queue.has_published_destinations)
        with patch(
            "sglang.srt.disaggregation.decode.all_reduce_flags",
            side_effect=_local_reduce,
        ):
            queue.publish_pending_destinations()
        self.assertEqual(self.storage.holds, {})
        self.assertEqual(self.storage.ended, ["deferred"])

    def test_released_receiver_keeps_the_publish_reduction_aligned(self):
        """A pending request the transfer queue released keeps its slot in the
        all-reduced polls, polls as failed and is not published."""
        released = _decode_req(None)
        live = _decode_req(_PollingReceiver())
        queue = _deferring_queue([])
        queue._pending_publish = [self._pending(released), self._pending(live)]
        queue._publish_destination = MagicMock()

        with patch(
            "sglang.srt.disaggregation.decode.all_reduce_flags",
            side_effect=_local_reduce,
        ) as reduce:
            queue.publish_pending_destinations()

        self.assertEqual(
            reduce.call_args.kwargs["flags"],
            [int(KVPoll.Failed), int(KVPoll.WaitingForInput)],
        )
        queue._publish_destination.assert_called_once()
        self.assertIs(queue._publish_destination.call_args.kwargs["decode_req"], live)
        self.assertTrue(released.awaiting_publish)
        self.assertFalse(live.awaiting_publish)
        # Both holds end: the released one unpublished, the live one published.
        self.assertEqual(self.storage.ended, ["deferred", "deferred"])


class TestDecodePreallocReclaim(CustomTestCase):
    """Admission credits evictable radix pages; each path must free them
    before _pre_alloc takes a request slot."""

    def setUp(self):
        _patch_decode_queue_env(self)

    def test_new_request_reclaims_evictable_pages_before_taking_a_slot(self):
        """A decode radix cache credits evictable pages to a full-attention
        admission; a reclaim shortfall must reject the request before _pre_alloc."""
        receiver = _PollingReceiver()
        receiver.abort = MagicMock()
        decode_req = _decode_req(receiver)
        decode_req.req.return_logprob = False
        queue = _deferring_queue([decode_req])
        queue.request_retirer = leaving_retirer()
        queue.kv_manager.enable_deferred_decode_kv_release = False
        queue._match_prefix_and_lock = MagicMock(
            return_value=DecodePrefixMatch(
                prefix_indices=torch.empty(0, dtype=torch.int64),
                l2_host_hit_length=0,
                l3_storage_hit_length=0,
                last_device_node=None,
            )
        )
        queue._reclaim_prealloc_capacity = MagicMock(
            return_value="KV eviction insufficient: needed=8, available=4"
        )
        with (
            get_disagg().override(disaggregation_decode_enable_radix_cache=True),
            patch("sglang.srt.disaggregation.decode.prepare_abort") as abort,
        ):
            self.assertEqual(
                queue.move_preallocated(queue.transfer_queue.queue),
                ([], [decode_req]),
            )

        queue._reclaim_prealloc_capacity.assert_called_once()
        queue._pre_alloc.assert_not_called()
        self.assertEqual(
            abort.call_args.kwargs["status_code"], HTTPStatus.SERVICE_UNAVAILABLE
        )
        receiver.abort.assert_called_once()
        self.assertTrue(receiver.clear_called)

    def test_swa_prealloc_reclaims_the_full_side_too(self):
        """A decode radix cache credits evictable full-attention pages to an SWA
        admission too; reclaim must free them, not only the sliding window."""
        from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
        from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

        full_layers = [0, 4]
        kv_pool = SWAKVPool(
            size=64,
            size_swa=32,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=8,
            swa_attention_layer_ids=[i for i in range(8) if i not in full_layers],
            full_attention_layer_ids=full_layers,
            device="cpu",
        )
        for full_tokens_freed, ready in ((16, True), (0, False)):
            with self.subTest(full_tokens_freed=full_tokens_freed):
                allocator = SWATokenToKVPoolAllocator(
                    size=64,
                    size_swa=32,
                    page_size=1,
                    dtype=torch.bfloat16,
                    device="cpu",
                    kvcache=kv_pool,
                    need_sort=False,
                )
                # 16 full-attention tokens free, the window side untouched.
                cached = allocator.full_attn_allocator.alloc(48)
                tree_cache = MagicMock()
                tree_cache.supports_prefix_sharing.return_value = True
                tree_cache.evict_for_alloc.side_effect = lambda demand: (
                    allocator.full_attn_allocator.free(cached[:full_tokens_freed])
                    if demand.full_tokens
                    else None
                )
                demand = KVDemand(
                    full_tokens=32,
                    window_tokens=dict.fromkeys(allocator.window_pool_names(), 16),
                )

                shortfall = allocator.reclaim_for_prealloc(tree_cache, demand)

                tree_cache.evict_for_alloc.assert_called_once()
                self.assertEqual(
                    tree_cache.evict_for_alloc.call_args.args[0].full_tokens, 32
                )
                if ready:
                    self.assertIsNone(shortfall)
                else:
                    self.assertIn("needed=32", shortfall)

    def test_resume_reclaims_evictable_pages_before_taking_a_slot(self):
        """A separate-pool budget credits evictable radix pages; resume must
        free them before _pre_alloc, and keep the request queued if it cannot."""
        from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
        from sglang.srt.mem_cache.kv.alloc.demand import KVDemand

        for pages_freed_by_eviction, resumes in ((1, True), (0, False)):
            with self.subTest(pages_freed_by_eviction=pages_freed_by_eviction):
                allocator = PagedTokenToKVPoolAllocator(
                    size=64,
                    page_size=16,
                    dtype=torch.bfloat16,
                    device="cpu",
                    kvcache=SimpleNamespace(page_size=16),
                    need_sort=False,
                )
                cached = allocator.alloc(48)
                tree_cache = MagicMock()
                tree_cache.supports_prefix_sharing.return_value = True
                tree_cache.full_evictable_size.return_value = 48
                tree_cache.evict_for_alloc.side_effect = lambda _demand: allocator.free(
                    cached[: 16 * pages_freed_by_eviction]
                )
                # 31 prompt + 2 written outputs = 32 tokens, two pages; 16 are free.
                req = FakeReq(
                    rid="r",
                    is_retracted=True,
                    origin_input_ids=[0] * 31,
                    output_ids=[1, 2],
                    kv=SimpleNamespace(req_pool_idx=3),
                )
                queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
                queue.retracted_queue = IndexedReqList(ListKind.PD_RETRACTED)
                move([req], queue.retracted_queue)
                queue.req_to_token_pool = SimpleNamespace(available_size=lambda: 4)
                queue.token_to_kv_pool_allocator = allocator
                queue.tree_cache = tree_cache
                queue.draft_kv_ring = None
                queue.corrector_context = None
                queue._uses_swa_reservation = MagicMock(return_value=False)
                queue._allocatable_token_budgets = MagicMock(return_value=64)
                queue._prealloc_required = MagicMock(return_value=(32, {}))
                queue._pending_state_slots = MagicMock(return_value=0)
                queue._prealloc_demand = MagicMock(
                    side_effect=lambda _req, tokens, **_: KVDemand(full_tokens=tokens)
                )
                queue._pre_alloc = MagicMock(
                    side_effect=lambda _req: self.assertGreaterEqual(
                        allocator.available_size(), 32
                    )
                )
                with (
                    patch(
                        "sglang.srt.disaggregation.decode.ensure_mamba_capacity",
                        return_value=True,
                    ),
                    patch("sglang.srt.disaggregation.decode.restore_kv_cache"),
                    patch(
                        "sglang.srt.disaggregation.decode.get_schedule",
                        return_value=SimpleNamespace(launches_before_result=False),
                    ),
                ):
                    resumed = queue.move_resumed(IndexedReqList(ListKind.WAITING))

                tree_cache.evict_for_alloc.assert_called_once()
                if resumes:
                    self.assertEqual(resumed, [req])
                    queue._pre_alloc.assert_called_once_with(req)
                else:
                    self.assertEqual(resumed, [])
                    self.assertTrue(req.is_retracted)
                    self.assertIn(req, list(queue.retracted_queue))
                    queue._pre_alloc.assert_not_called()

    def test_hisparse_reclaims_on_the_logical_pool_it_takes_from(self):
        """A HiSparse decode preallocation takes logical rows only and its
        budget prices only the logical pool; a full device pool must not
        refuse it."""
        from sglang.srt.mem_cache.allocator.hisparse import (
            HiSparseTokenToKVPoolAllocator,
        )
        from sglang.srt.mem_cache.kv.alloc.demand import KVDemand

        for logical_tokens_cached, ready in ((0, True), (48, False)):
            with self.subTest(logical_tokens_cached=logical_tokens_cached):
                # 64 logical tokens over a 32-token device pool, pages of 16.
                allocator = HiSparseTokenToKVPoolAllocator(
                    size=32,
                    page_size=16,
                    dtype=torch.bfloat16,
                    device="cpu",
                    kvcache=SimpleNamespace(
                        page_size=16, register_mapping=lambda _mapping: None
                    ),
                    need_sort=False,
                    host_to_device_ratio=2,
                )
                # Running requests hold the whole device pool.
                self.assertIsNotNone(allocator.hisparse_attn_allocator.alloc(32))
                if logical_tokens_cached:
                    allocator.logical_attn_allocator.alloc(logical_tokens_cached)

                shortfall = allocator.reclaim_for_prealloc(
                    None, KVDemand(full_tokens=32)
                )

                if ready:
                    self.assertIsNone(shortfall)
                else:
                    self.assertIn("needed=32", shortfall)


class TestPublishedDestinationHandoff(CustomTestCase):
    def test_transfer_queue_takes_host_destinations_over(self):
        """REGRESSION: the transfer queue takes published host destinations
        over, so the host backing's peer-write gate reopens once they drain."""
        prealloc = DecodePreallocQueue.__new__(DecodePreallocQueue)
        prealloc._num_published_destinations = 0
        transfer = DecodeTransferQueue.__new__(DecodeTransferQueue)
        decode_req = SimpleNamespace(req=FakeReq(rid="r"), host_staged=True)
        transfer.queue = decode_queue(ListKind.PD_RECEIVING, [decode_req])
        transfer._deferred_releases = IndexedReqList(
            ListKind.PD_RELEASING, req_of=lambda entry: entry[0].req
        )
        transfer._failed_deferred_releases = []
        prealloc.transfer_queue = transfer
        self.assertFalse(prealloc._host_destinations_quiescent())

        # The receive completes and the request moves on to waiting.
        move([decode_req.req], IndexedReqList(ListKind.WAITING))
        self.assertTrue(prealloc._host_destinations_quiescent())


class TestPreallocRequired(CustomTestCase):
    def _queue(self):
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.token_to_kv_pool_allocator = SimpleNamespace(page_size=4)
        queue.num_reserved_decode_tokens = 8
        queue._window_tails = lambda fill_len: {"window_16": min(fill_len, 16)}
        return queue

    def test_owner_fill_and_window_tails_in_whole_pages(self):
        """BUG REGRESSION. A PD decode preallocation sizes the owner's fill and
        each window's tail in whole pages, plus the decode reservation."""
        from sglang.srt.runtime_context import get_context

        # Ten prompt tokens and three outputs: the last output is the pending
        # decode input, so twelve tokens of KV are filled.
        req = SimpleNamespace(origin_input_ids=[0] * 10, output_ids=[1, 2, 3])
        for disable_radix_cache, window_reserved in ((False, 8), (True, 0)):
            with self.subTest(disable_radix_cache=disable_radix_cache):
                override = get_context().override_server_args(
                    disable_radix_cache=disable_radix_cache
                )
                override.install()
                try:
                    full, windows = self._queue()._prealloc_required(req)
                finally:
                    override.restore()
                self.assertEqual(full, 12 + 8)
                self.assertEqual(windows, {"window_16": 12 + window_reserved})


def _admit_req(**overrides):
    fields = dict(
        grammar=None,
        output_dsa_topk_indices=None,
        kv=SimpleNamespace(retraction_backup=None),
        hidden_states_tensor=object(),
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


class TestAdmissionOverlap(CustomTestCase):
    def setUp(self):
        super().setUp()
        schedule = patch(
            "sglang.srt.disaggregation.decode.get_schedule",
            return_value=SimpleNamespace(launches_before_result=True),
        )
        schedule.start()
        self.addCleanup(schedule.stop)

    def test_scope_uses_admitted_requests_and_keeps_host_read_paths_stock(self):
        scheduler = SimpleNamespace(
            spec_algorithm=SpeculativeAlgorithm.EAGLE,
            enable_hisparse=False,
        )
        disagg = SimpleNamespace(
            disaggregation_decode_host_receive_threshold=1,
            disaggregation_decode_enable_radix_cache=False,
        )
        with (
            patch("sglang.srt.disaggregation.decode.get_disagg", return_value=disagg),
            envs.SGLANG_ENABLE_NV_MEGA_PDDEC_RUNTIME_OPTIMIZATION.override(True),
        ):
            for enabled in (False, True):
                with envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.override(enabled):
                    scope = (
                        SchedulerDisaggregationDecodeMixin._nonblocking_admit_in_scope
                    )
                    self.assertEqual(
                        scope(scheduler, SimpleNamespace(reqs=[_admit_req()])), enabled
                    )
                    self.assertFalse(
                        scope(
                            scheduler,
                            SimpleNamespace(reqs=[_admit_req(grammar=object())]),
                        )
                    )

    def test_seed_is_ordered_on_forward_stream_without_schedule_wait(self):
        for nonblocking in (False, True):
            batch = MagicMock()
            batch.is_empty.return_value = False
            calls = []

            @contextlib.contextmanager
            def forward_context():
                calls.append("enter_forward")
                yield
                calls.append("leave_forward")

            scheduler = SimpleNamespace(
                _get_new_prebuilt_batch=lambda _: batch,
                _nonblocking_admit_in_scope=lambda _: nonblocking,
                _verify_kv_checksums=lambda _: calls.append("verify"),
                ngram_embedding_manager=MagicMock(),
                chunked_req=None,
                future_map=object(),
                spec_algorithm=SpeculativeAlgorithm.EAGLE,
                schedule_stream=MagicMock(),
                forward_stream=MagicMock(),
                forward_stream_ctx=forward_context(),
            )
            batch.process_prebuilt.side_effect = lambda _: calls.append("seed")
            result = SchedulerDisaggregationDecodeMixin.get_new_prebuilt_batch(
                scheduler, object()
            )
            self.assertIs(result, batch)
            if nonblocking:
                self.assertEqual(
                    calls, ["verify", "enter_forward", "seed", "leave_forward"]
                )
                scheduler.schedule_stream.wait_stream.assert_not_called()
                scheduler.forward_stream.wait_stream.assert_called_once_with(
                    scheduler.schedule_stream
                )
                batch.req_pool_indices.record_stream.assert_called_once_with(
                    scheduler.forward_stream
                )
                batch.seq_lens.record_stream.assert_called_once_with(
                    scheduler.forward_stream
                )
            else:
                self.assertEqual(calls, ["verify", "seed"])
                scheduler.schedule_stream.wait_stream.assert_called_once_with(
                    scheduler.forward_stream
                )
                scheduler.forward_stream.wait_stream.assert_not_called()


class TestParallelInfoFetchEpoch(CustomTestCase):
    """The topology fetch runs on an executor, so it can outlive the heartbeat's
    decision that the prefill it was querying is dead."""

    ADDR = "prefill:8998"

    def _manager(self, payload=None, fetch=None):
        mgr = make_decode_kv_manager(self, heartbeat_failures={})
        mgr._resolve_rank_mapping = MagicMock()
        if fetch is None:
            row = payload if payload is not None else self._payload()
            fetch = MagicMock(return_value=row)
        mgr._fetch_parallel_info_payload = fetch
        return mgr, fetch

    @staticmethod
    def _payload(**overrides):
        row = {
            "attn_tp_size": 8,
            "attn_cp_size": 1,
            "dp_size": 1,
            "pp_size": 1,
            "page_size": 64,
            "kv_cache_dtype": "bfloat16",
            "follow_bootstrap_room": True,
        }
        row.update(overrides)
        return row

    def _drain(self, mgr):
        """Advance the state machine until it leaves PENDING."""
        for _ in range(200):
            state = mgr.try_ensure_parallel_info(self.ADDR)
            if state != ParallelInfoState.PENDING:
                return state
            time.sleep(0.005)
        self.fail("fetch never left PENDING")

    def test_fetch_is_not_awaited_on_the_calling_thread(self):
        entered = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        def blocking_fetch(addr):
            entered.set()
            release.wait(5)
            return self._payload()

        mgr, _ = self._manager(fetch=blocking_fetch)

        state = mgr.try_ensure_parallel_info(self.ADDR)
        self.assertEqual(state, ParallelInfoState.PENDING)
        self.assertTrue(entered.wait(5), "fetch never started")
        self.assertEqual(
            mgr.try_ensure_parallel_info(self.ADDR), ParallelInfoState.PENDING
        )
        self.assertNotIn(self.ADDR, mgr.prefill_info_table)

        release.set()
        self.assertEqual(self._drain(mgr), ParallelInfoState.READY)
        self.assertIn(self.ADDR, mgr.prefill_info_table)

    def test_in_flight_fetch_is_not_duplicated(self):
        entered = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)
        calls = []

        def blocking_fetch(addr):
            calls.append(addr)
            entered.set()
            release.wait(5)
            return self._payload()

        mgr, _ = self._manager(fetch=blocking_fetch)

        mgr.try_ensure_parallel_info(self.ADDR)
        self.assertTrue(entered.wait(5))
        for _ in range(20):
            mgr.try_ensure_parallel_info(self.ADDR)

        release.set()
        self._drain(mgr)
        self.assertEqual(calls, [self.ADDR], "one GET per addr while in flight")

    def test_eviction_pops_the_in_flight_fetch(self):
        entered = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        def blocking_fetch(addr):
            entered.set()
            release.wait(5)
            return self._payload()

        mgr, _ = self._manager(fetch=blocking_fetch)

        self.assertEqual(
            mgr.try_ensure_parallel_info(self.ADDR), ParallelInfoState.PENDING
        )
        self.assertTrue(entered.wait(5), "fetch never started")

        with patch(
            "sglang.srt.disaggregation.common.conn.CommonKVReceiver.disconnect_endpoint"
        ):
            mgr._handle_node_failure(self.ADDR)

        self.assertNotIn(self.ADDR, mgr._parallel_info_futures)
        self.assertEqual(mgr._parallel_info_epochs[self.ADDR], 1)
        release.set()

    def test_eviction_between_fetch_and_publish_does_not_resurrect_address(self):
        mgr, _ = self._manager()
        evicted = []

        def evict_mid_publish(info):
            if evicted:
                return
            evicted.append(True)
            with patch(
                "sglang.srt.disaggregation.common.conn.CommonKVReceiver.disconnect_endpoint"
            ):
                mgr._handle_node_failure(self.ADDR)

        mgr._resolve_rank_mapping = evict_mid_publish

        state = self._drain(mgr)

        self.assertTrue(evicted, "injection point never ran")
        self.assertEqual(state, ParallelInfoState.FAILED)
        self.assertNotIn(
            self.ADDR,
            mgr.prefill_info_table,
            "a fetch that resolved before eviction republished a dead prefill",
        )

    def test_fetch_after_eviction_publishes_again(self):
        mgr, _ = self._manager()

        with patch(
            "sglang.srt.disaggregation.common.conn.CommonKVReceiver.disconnect_endpoint"
        ):
            mgr._handle_node_failure(self.ADDR)
        self.assertEqual(mgr._parallel_info_epochs[self.ADDR], 1)

        self.assertEqual(self._drain(mgr), ParallelInfoState.READY)
        self.assertIn(self.ADDR, mgr.prefill_info_table)

    def test_cancelled_fetch_is_reported_as_a_failed_attempt(self):
        mgr, _ = self._manager()
        cancelled = Future()
        self.assertTrue(cancelled.cancel())
        mgr._parallel_info_futures[self.ADDR] = (0, cancelled)

        self.assertEqual(
            mgr.try_ensure_parallel_info(self.ADDR), ParallelInfoState.FAILED
        )
        self.assertNotIn(self.ADDR, mgr._parallel_info_futures)

    def test_cache_hit_needs_no_executor(self):
        mgr, fetch = self._manager()
        mgr.prefill_info_table[self.ADDR] = object()

        self.assertTrue(mgr.has_parallel_info(self.ADDR))
        self.assertEqual(
            mgr.try_ensure_parallel_info(self.ADDR), ParallelInfoState.READY
        )
        fetch.assert_not_called()

    def test_failed_fetch_is_retried_by_the_next_call(self):
        mgr, fetch = self._manager(fetch=MagicMock(return_value=None))

        self.assertEqual(self._drain(mgr), ParallelInfoState.FAILED)
        self.assertNotIn(self.ADDR, mgr._parallel_info_futures)

        fetch.return_value = self._payload()
        self.assertEqual(self._drain(mgr), ParallelInfoState.READY)
        self.assertIn(self.ADDR, mgr.prefill_info_table)

    def test_page_size_mismatch_raises_on_the_calling_thread(self):
        mgr, _ = self._manager(payload=self._payload(page_size=32))

        with self.assertRaises(RuntimeError) as ctx:
            self._drain(mgr)
        self.assertIn("Page size mismatch", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
