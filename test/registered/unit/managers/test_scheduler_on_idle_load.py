"""Regression coverage for scheduler idle-state ownership.

A non-storage no-batch stall spins on_idle without sleeping, so the gate must
cap the O(queue) get_loads for both the DP-balancing writer and the load
socket. Work held outside the admitted request queues (async SHM
materialization) must keep the scheduler non-idle. CPU-only: builds a bare
Scheduler with mocked collaborators, like test_scheduler_flush_cache.
"""

import unittest
from collections import deque
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from sglang.srt.constants import GIB_BYTES
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.deferred_responses import (
    DeferredResponses,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
)
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.unlimited_ocr_v2_support.async_shm import AsyncShmMaterializer
from sglang.srt.models.unlimited_ocr_v2_support.request_receiver import (
    UocrRequestReceiver,
)
from sglang.srt.observability.scheduler_stage_metrics import (
    SchedulerStageMetricsRecorder,
)

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestOnIdleStallPublish(CustomTestCase):
    def _stalled_scheduler(self) -> Scheduler:
        s = Scheduler.__new__(Scheduler)
        s.deferred_responses = DeferredResponses(
            disaggregation_mode=DisaggregationMode.NULL,
            output_streamer=None,
            send_abort=None,
        )
        s.scheduler_stage_metrics = None
        s.enable_hicache_storage = False
        s.disaggregation_mode = DisaggregationMode.NULL
        s.enable_lmcache = False
        s.maybe_send_health_check_signal = MagicMock()
        s.is_fully_idle = MagicMock(return_value=False)  # stalled, not idle
        s.publish_load_snapshot = MagicMock(return_value=None)
        s.load_publisher = MagicMock()
        s.load_inquirer = MagicMock()
        s.metrics_reporter = MagicMock()
        s.dp_attn_adapter = MagicMock()
        s.request_receiver = object.__new__(SchedulerRequestReceiver)
        s._last_stall_publish_ts = float("-inf")
        return s

    def test_stall_publish_is_wall_clock_bounded_by_the_floor(self):
        s = self._stalled_scheduler()
        with patch("sglang.srt.managers.scheduler.time.monotonic") as mono:
            # A spinning stall inside the floor publishes once.
            mono.return_value = 100.0
            for _ in range(100):
                s.on_idle()
            self.assertEqual(s.publish_load_snapshot.call_count, 1)
            self.assertEqual(s.load_publisher.publish_load_stat.call_count, 1)
            # After the floor elapses the next stall publishes again.
            mono.return_value = 100.10  # > LOAD_STALL_REFRESH_S
            s.on_idle()
        self.assertEqual(s.publish_load_snapshot.call_count, 2)


class TestSchedulerIdleAccounting(CustomTestCase):
    def _materializer(self):
        self.enterContext(envs.SGLANG_UOCR_ASYNC_SHM_MAX_MB.override(1))
        materializer = AsyncShmMaterializer(
            max_recv_per_poll=1, discard=Mock(), max_items=2, workers=1
        )
        future = Future()
        self.addCleanup(materializer.shutdown)
        self.addCleanup(lambda: future.done() or future.set_result(None))
        self.assertTrue(future.set_running_or_notify_cancel())
        self.enterContext(
            patch.object(materializer.executor, "submit", return_value=future)
        )
        value = object()
        self.assertTrue(materializer.reserve_receive())
        materializer.submit(
            [value], finalize=Mock(), has_shm=lambda values: bool(values)
        )
        return materializer, future, value

    def _idle_scheduler(self, materializer):
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.deferred_responses = DeferredResponses(
            disaggregation_mode=DisaggregationMode.NULL,
            output_streamer=None,
            send_abort=None,
        )
        scheduler.scheduler_stage_metrics = SchedulerStageMetricsRecorder(enabled=False)
        scheduler.maybe_send_health_check_signal = MagicMock()
        scheduler.is_fully_idle = Scheduler.is_fully_idle.__get__(scheduler)
        scheduler.on_idle = Scheduler.on_idle.__wrapped__.__get__(scheduler)
        scheduler.metrics_reporter = MagicMock()
        scheduler.running_batch = MagicMock()
        scheduler.running_batch.is_empty.return_value = True
        scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        scheduler.dllm_manager = MagicMock()
        scheduler.dllm_manager.any_staging_reqs.return_value = False
        scheduler.last_batch = None
        scheduler.enable_overlap = False
        scheduler._pp_microbatches_drained = MagicMock(return_value=True)
        scheduler.waiting_queue = []
        scheduler.grammar_manager = SimpleNamespace(grammar_queue=[])
        scheduler.disaggregation_mode = DisaggregationMode.NULL
        scheduler.enable_hisparse = False
        scheduler.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        scheduler.running_reqs = []
        scheduler.dllm_config = None
        scheduler.disagg_prefill_bootstrap_queue = None
        scheduler.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        scheduler.disagg_decode_prealloc_queue = None
        scheduler.disagg_decode_transfer_queue = None
        scheduler.hisparse_coordinator = None
        scheduler.enable_hierarchical_cache = False
        scheduler.enable_hicache_storage = False
        scheduler.enable_lmcache = False
        scheduler.dp_attn_adapter = MagicMock()
        scheduler._engine_paused = False
        receiver = object.__new__(UocrRequestReceiver)
        object.__setattr__(receiver, "async_shm_materializer", materializer)
        scheduler.request_receiver = receiver
        scheduler._last_stall_publish_ts = 0.0
        scheduler.publish_load_snapshot = MagicMock(return_value=None)
        scheduler.load_publisher = MagicMock()
        scheduler.load_inquirer = MagicMock()
        scheduler.enable_unified_memory = False
        scheduler.invariant_checker = MagicMock()
        scheduler.invariant_checker._check_all_pools.return_value = (False, [])
        scheduler.pool_stats_observer = MagicMock()
        scheduler.token_to_kv_pool_allocator = MagicMock()
        scheduler.token_to_kv_pool_allocator.verify_byte_accounting.return_value = []
        scheduler.kv_events_publisher = MagicMock()
        scheduler.new_token_ratio_tracker = MagicMock()
        scheduler.idle_sleeper = MagicMock()
        scheduler.idle_memory_reclaim = None
        return scheduler

    def _reclaim_scheduler(self, *, threshold=8, interval=300, cuda=True):
        s = self._idle_scheduler(None)
        s.device = "cuda"
        s.disaggregation_mode = DisaggregationMode.PREFILL
        s.idle_sleeper = None  # Non-leader ranks do not sleep on idle.
        s._deferred_input_requests = []
        self.clock = self.enterContext(patch("time.monotonic", return_value=0.0))
        self.cuda = self.enterContext(patch("sglang.srt.managers.scheduler.torch.cuda"))
        self.cuda.mem_get_info.return_value = (7 * GIB_BYTES, 276 * GIB_BYTES)
        self.cuda.memory_reserved.return_value = 240 * GIB_BYTES
        self.cuda.memory_allocated.return_value = 236 * GIB_BYTES
        self.enterContext(
            envs.SGLANG_IDLE_MEMORY_RECLAIM_THRESHOLD_GB.override(threshold)
        )
        self.enterContext(envs.SGLANG_IDLE_MEMORY_RECLAIM_INTERVAL.override(interval))
        self.enterContext(
            patch("sglang.srt.managers.scheduler.is_cuda", return_value=cuda)
        )
        s.init_idle_memory_reclaim()
        s._select_idle_reclaim_policy()
        return s

    def test_stall_and_pause_restart_continuous_idle(self):
        s = self._reclaim_scheduler()
        s.on_idle()
        self.clock.return_value = 0.18
        s.waiting_queue.append(object())
        s.on_idle()
        s.waiting_queue.clear()
        self.clock.return_value = 0.25
        s.on_idle()
        self.clock.return_value = 0.5
        s._engine_paused = True
        s._record_scheduler_state_for_paused_engine()
        s._engine_paused = False
        s.on_idle()
        self.clock.return_value = 0.699
        s.on_idle()
        self.cuda.mem_get_info.assert_not_called()
        self.clock.return_value = 0.7
        s.on_idle()
        self.cuda.empty_cache.assert_called_once_with()

    def test_low_free_and_allocator_slack_are_both_required(self):
        s = self._reclaim_scheduler(interval=30)
        s.on_idle()
        self.clock.return_value = 1
        self.cuda.mem_get_info.return_value = (8 * GIB_BYTES, 276 * GIB_BYTES)
        s.on_idle()
        self.cuda.memory_reserved.assert_not_called()
        self.cuda.mem_get_info.return_value = (7 * GIB_BYTES, 276 * GIB_BYTES)
        self.clock.return_value = 30
        s.on_idle()
        self.cuda.mem_get_info.assert_called_once()
        self.clock.return_value = 31
        self.cuda.memory_allocated.return_value = 236 * GIB_BYTES + 1
        s.on_idle()
        self.cuda.empty_cache.assert_not_called()
        self.clock.return_value = 61
        self.cuda.memory_allocated.return_value = 236 * GIB_BYTES
        s.on_idle()
        self.cuda.empty_cache.assert_called_once_with()

    def test_cooldown_starts_at_completion_and_respects_longer_interval(self):
        for interval, next_check in [(300, 1802), (3600, 3602)]:
            with self.subTest(interval=interval):
                s = self._reclaim_scheduler(interval=interval)
                s.on_idle()
                self.clock.return_value = 1
                self.cuda.empty_cache.side_effect = lambda: setattr(
                    self.clock, "return_value", 2
                )
                s.on_idle()
                self.cuda.empty_cache.side_effect = None
                self.clock.return_value = next_check - 0.01
                s.on_idle()
                self.cuda.mem_get_info.assert_called_once()
                self.clock.return_value = next_check
                s.on_idle()
                self.assertEqual(self.cuda.empty_cache.call_count, 2)

    def test_reclaim_requires_opt_in_and_cuda_prefill(self):
        for options in ({"threshold": 0}, {"cuda": False}, {"interval": 0}):
            with self.subTest(**options):
                s = self._reclaim_scheduler(**options)
                s.on_idle()
                self.clock.return_value = 1000
                s.on_idle()
                self.cuda.mem_get_info.assert_not_called()

    def test_role_switch_preserves_cooldown_and_restores_periodic_policy(self):
        s = self._reclaim_scheduler()
        s.idle_sleeper = SimpleNamespace(empty_cache_interval=60, maybe_sleep=Mock())
        with envs.SGLANG_EMPTY_CACHE_INTERVAL.override(60):
            s._select_idle_reclaim_policy()
            self.assertLessEqual(s.idle_sleeper.empty_cache_interval, 0)
            s.on_idle()
            self.clock.return_value = 1
            s.on_idle()
            self.cuda.empty_cache.assert_called_once_with()

            s.disaggregation_mode = DisaggregationMode.DECODE
            s._select_idle_reclaim_policy()
            self.assertEqual(s.idle_sleeper.empty_cache_interval, 60)
            self.assertIsNone(s.idle_memory_reclaim)

            s.disaggregation_mode = DisaggregationMode.PREFILL
            s._select_idle_reclaim_policy()
            self.clock.return_value = 60
            s.on_idle()
            self.clock.return_value = 120
            s.on_idle()
            self.cuda.mem_get_info.assert_called_once()
            self.clock.return_value = 1801
            s.on_idle()
            self.assertEqual(self.cuda.empty_cache.call_count, 2)

    def test_new_input_breaks_idle_even_when_no_batch_launches(self):
        s = self._reclaim_scheduler()
        s.on_idle()
        s._deferred_input_requests = [object()]
        s.request_receiver = Mock()
        s.request_receiver.recv_requests.return_value = []
        s.request_receiver.has_pending.return_value = False
        s.process_input_requests = Mock()
        self.clock.return_value = 1
        s.ingest_requests()
        self._assert_fresh_idle_window(s)

    def _assert_fresh_idle_window(self, s):
        self.clock.return_value = 1.0
        s.on_idle()
        self.clock.return_value = 1.199
        s.on_idle()
        self.cuda.mem_get_info.assert_not_called()
        self.clock.return_value = 1.2
        s.on_idle()
        self.cuda.mem_get_info.assert_called_once()
        self.cuda.empty_cache.assert_called_once_with()

    def test_batch_launch_without_new_input_restarts_idle(self):
        s = self._reclaim_scheduler()
        s.forward_ct = s.processed_tokens_counter = 0
        s._sched_idled = True
        s.scripted_scheduler_hook = None
        s.profiler_manager = Mock()
        s.running_reqs = KeyedReqList(ListKind.DECODING)
        req = Mock(inflight_steps=0)
        batch = ScheduleBatch(
            reqs=[req], forward_mode=ForwardMode.EXTEND, extend_num_tokens=1024
        )
        s.on_idle()
        self.clock.return_value = 0.15
        s._on_step_launch(batch)
        req.finished.return_value = True
        s._on_step_processed(batch)
        self._assert_fresh_idle_window(s)

    def test_overlap_result_queue_must_drain_before_idle_starts(self):
        s = self._reclaim_scheduler()
        s.enable_overlap = True
        s.result_queue = deque()
        s.on_idle()
        s.result_queue.append((Mock(), Mock()))
        self.clock.return_value = 0.5
        s.on_idle()
        self.cuda.mem_get_info.assert_not_called()
        s.result_queue.popleft()
        self._assert_fresh_idle_window(s)

    def test_async_shm_entries_block_idle_until_drained(self):
        """Undelivered materialized requests must not enter idle sleep."""
        materializer, future, value = self._materializer()
        progress_wait = self.enterContext(
            patch.object(
                materializer,
                "wait_for_progress",
                wraps=materializer.wait_for_progress,
            )
        )
        scheduler = self._idle_scheduler(materializer)

        with patch("sglang.srt.managers.scheduler.time.monotonic", return_value=0.0):
            self.assertFalse(scheduler.is_fully_idle())
            self.assertTrue(scheduler.is_fully_idle(for_health_check=True))
            scheduler.on_idle()
            scheduler.idle_sleeper.maybe_sleep.assert_not_called()
            self.assertEqual(progress_wait.call_count, 1)

            future.set_result(None)
            self.assertFalse(scheduler.is_fully_idle())
            scheduler.on_idle()
            scheduler.idle_sleeper.maybe_sleep.assert_not_called()
            self.assertEqual(progress_wait.call_count, 2)

        self.assertEqual(materializer.pop_ready(), [value])
        self.assertTrue(scheduler.is_fully_idle())
        scheduler.on_idle()
        scheduler.idle_sleeper.maybe_sleep.assert_called_once_with()
        self.assertEqual(progress_wait.call_count, 2)


if __name__ == "__main__":
    unittest.main()
