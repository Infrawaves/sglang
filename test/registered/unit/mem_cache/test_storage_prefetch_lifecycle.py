"""Staged L3 prefetch lifecycle through the buffer pipeline; no GPU kernels."""

import contextlib
import signal
import tempfile
import threading
import unittest
from array import array
from collections import OrderedDict, defaultdict, deque
from datetime import timedelta
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers.schedule_batch import ReqKvInfo, split_cached_prefix_by_tier
from sglang.srt.managers.cache_controller import HiCacheController, PrefetchAck
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    SchedulerMetricsReporter,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    CacheRequestHandle,
    InitLoadBackParams,
)
from sglang.srt.mem_cache.buffer_mode.pipeline import (
    BufferModePipeline,
    _StagedPrefetch,
)
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageFailureInjector,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
    PrefetchOperation,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage_prefetch import StoragePrefetchRetries
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import (
    UnifiedRadixCache,
    _OngoingPrefetch,
)
from sglang.srt.mem_cache.utils import get_hash_str
from sglang.srt.observability.metrics_collector import (
    SchedulerStats,
    StorageMetricsCollector,
    hicache_diagnostic_metrics_enabled,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.tree_slots import index_slots
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=46, suite="base-a-test-cpu")

_REQ = CacheRequestHandle("r", 0)


def _staged_fixture(full_match=2):
    cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
    cache.tree_core = SimpleNamespace(
        page_size=2,
        is_eagle=False,
        enable_storage=True,
        prefetch_anchor_info=lambda node: (None, None),
        match_full_device_prefix=Mock(return_value=(full_match, 1, full_match)),
        collect_full_device_indices=Mock(return_value=torch.arange(8)),
        swa_tombstone_ranges=Mock(
            side_effect=lambda key, start, end, **kwargs: [(start, end)]
        ),
        root_node_handle=lambda extra_key=None: 0,
        inc_full_pin=Mock(),
        dec_full_pin=Mock(),
        empty_match_result=SimpleNamespace(last_device_node=0),
    )
    cache.host_memory_mode = "buffer_only"
    cache.linker = None
    cache.storage_prefetch_retries = StoragePrefetchRetries()
    cache.pending_hit_allocs = OrderedDict()
    cache._inflight_prefetch_io_ops = set()
    cache._storage_prefetch_wait = {}
    cache.prefetch_loaded_tokens_by_reqid = {_REQ: 6}
    cache.prefetch_loaded_storage_start_by_reqid = {_REQ: 2}
    cache.prefetch_storage_kv_end_by_reqid = {}
    cache._storage_prefetch_hit_remaining_by_reqid = {}
    cache.enable_storage_metrics = False
    cache.enable_diagnostic_metrics = False
    cache.storage_metrics_collector = None
    cache.ongoing_prefetch = {}
    cache._prefetch_outcome_stats = defaultdict(int)
    cache.tree_components = []
    cache.components = {}
    index_slots(cache, cache.components)
    cache.prefetch_threshold = 2
    cache._build_sidecar_transfers = Mock(return_value=[])
    cache.supports_swa = lambda: True
    cache.evict_for_alloc = Mock()
    cache.token_to_kv_pool_allocator = SimpleNamespace(
        full_available_size=Mock(return_value=100)
    )
    cc = HybridCacheController.__new__(HybridCacheController)
    cc.pp_prefetch_command_group = None
    cc.page_size = 2
    cc.get_hash_str = get_hash_str
    cc.prefetch_queue = Queue()
    cc.prefetch_tokens_occupied = 6
    cc.prefetch_rate_limited = lambda: False
    cc.load = Mock(return_value=None)
    cc.storage_backend = Mock()
    cc.storage_backend.batch_exists.return_value = 0
    cc.mem_pool_host = SimpleNamespace(
        free=Mock(),
        anchor_entry=SimpleNamespace(host_pool=SimpleNamespace()),
        entry_map={
            PoolName.SWA: SimpleNamespace(
                host_pool=SimpleNamespace(free=Mock()),
            )
        },
    )
    cache.cache_controller = cc
    pipeline = BufferModePipeline.__new__(BufferModePipeline)
    pipeline._cache = cache
    pipeline._swa_component = SimpleNamespace(
        pool_name=PoolName.SWA,
        component_type=ComponentType.SWA,
        full_window_pages=2,
    )
    pipeline._auxiliary_swa_component = None
    pipeline.reset()
    cache.buffer_pipeline = pipeline
    pipeline.staged_prefetches[_REQ] = _StagedPrefetch(
        request=_REQ,
        key_tokens=array("q", range(8)),
        extra_key=None,
        cache_salt=None,
        matched_len=2,
        num_tokens=6,
        occupied_tokens=6,
        host_indices=torch.arange(6),
        aux_xfers=[PoolTransfer(name=PoolName.SWA, host_indices=torch.arange(4))],
        hash_values=["a", "b", "c"],
        operation_id=1,
    )
    req = SimpleNamespace(
        rid="r",
        cache_request_handle=_REQ,
        prefix_len=2,
        last_node=1,
        kv=ReqKvInfo(cache_protected_len=2),
        extra_key=None,
        cache_salt=None,
        host_hit_length=0,
        swa_host_hit_length=0,
        host_hit_is_storage=False,
        host_loaded_length=0,
        storage_prefetch_last_match_len=4,
        storage_prefetch_retry_attempts=0,
    )
    return cache, pipeline, req


def _hit_drain_fixture():
    """A buffer-mode cache whose hit drain and outcome accounting are real."""
    cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
    cache.host_memory_mode = "buffer_only"
    cache.prefetch_threshold = 2
    cache.enable_storage_metrics = False
    cache.enable_diagnostic_metrics = False
    cache.storage_metrics_collector = None
    cache.storage_prefetch_retries = StoragePrefetchRetries()
    cache.pending_hit_allocs = OrderedDict()
    cache._inflight_prefetch_io_ops = set()
    cache._storage_prefetch_wait = {}
    cache._prefetch_outcome_stats = defaultdict(int)
    cache._storage_prefetch_hit_remaining_by_reqid = {}
    cache._record_storage_prefetch_hit = Mock()
    cache.revoke_pending_prefetch = Mock()
    cache.buffer_pipeline = SimpleNamespace()
    cache.cache_controller = SimpleNamespace(
        prefetch_hit_queue=Queue(),
        ack_prefetch_queue=Queue(),
        ack_backup_queue=Queue(),
        host_mem_release_queue=Queue(),
        extra_host_mem_release_queues={},
    )
    cache.ongoing_prefetch = {}
    return cache


def _pending_hit_fixture():
    cache, pipeline, _ = _staged_fixture()
    pipeline.staged_prefetches.clear()
    cc = cache.cache_controller
    cc.prefetch_hit_queue = Queue()
    cc.prefetch_buffer = Queue()
    cc.ack_prefetch_queue = Queue()
    cc.ack_backup_queue = Queue()
    cc.host_mem_release_queue = Queue()
    cc.prefetch_tokens_occupied = 0
    return cache, pipeline


def _drain_hits(cache, count, *, admit=True):
    cache._drain_storage_control_queues_impl(
        n_storage_hit=count,
        n_ack_prefetch=0,
        n_backup=0,
        n_release=0,
        extra_release_counts={},
        log_metrics=False,
        admit_new_prefetches=admit,
    )


def _enqueue_query_result(cache, rid, hit_tokens, *, terminated=False):
    handle = CacheRequestHandle(rid, 0)
    operation = PrefetchOperation(handle, list(range(8)))
    operation.stats_requested_tokens = len(operation.token_ids)
    operation.storage_hit_count = hit_tokens
    if terminated:
        operation.mark_terminate()
    cache.ongoing_prefetch[handle] = _OngoingPrefetch(
        0, RadixKey(array("q", operation.token_ids)), None, operation, None, {}
    )
    cache.cache_controller.prefetch_hit_queue.put(operation)
    return operation


def _timeout_fixture(mode="buffer_only", policy="timeout"):
    cache, pipeline, req = _staged_fixture()
    pipeline.staged_prefetches.clear()
    cache.host_memory_mode = mode
    if mode == "cache":
        cache.buffer_pipeline = None
    cache.prefetch_stop_policy = policy
    cache.prefetch_timeout_base = 1.0
    cache.prefetch_timeout_per_page = 0.25
    cache.pp_rank = 0
    cache._all_reduce = lambda tensor, op: None
    cache.inc_host_lock_ref = Mock()
    cache.dec_host_lock_ref = Mock()
    cache.cache_controller.pp_prefetch_decisions = {}
    cache.cache_controller.prefetch_tokens_occupied = 0
    cache.prefetch_from_storage(_REQ, 0, list(range(8)))
    return cache, cache.ongoing_prefetch[_REQ].operation


def _two_rank_prefetch_deadline(rank, rendezvous):
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        cache, operation = _timeout_fixture()
        cache._all_reduce = torch.distributed.all_reduce
        # Only one rank has reached admission; its expiry must close both budgets.
        if rank == 0:
            with patch("time.perf_counter", return_value=100.0):
                cache._start_storage_prefetch_wait(operation)
        with patch("time.perf_counter", return_value=103.0):
            assert cache.check_prefetch_progress(_REQ)
        assert operation.deadline_expired
        assert cache._storage_prefetch_wait[_REQ].expired
        cache.prefetch_from_storage(_REQ, 0, list(range(8)))
        assert not cache.ongoing_prefetch
        assert not cache.storage_prefetch_retries._pending
    finally:
        torch.distributed.destroy_process_group()


class TestWaitingStorageSpan(unittest.TestCase):
    def test_base_cache_has_no_storage_span(self):
        self.assertIsNone(BasePrefixCache.waiting_storage_span(None, _REQ))

    def test_query_result_waits_for_scheduler_acceptance(self):
        cache, pipeline, _ = _staged_fixture()
        pipeline.staged_prefetches.clear()
        operation = SimpleNamespace(
            storage_start=2,
            storage_hit_count=6,
            host_indices=torch.arange(6),
        )
        cache.ongoing_prefetch[_REQ] = _OngoingPrefetch(
            0, RadixKey(range(6)), None, operation, None, {}
        )

        self.assertIsNone(cache.waiting_storage_span(_REQ))
        cache.ongoing_prefetch[_REQ] = cache.ongoing_prefetch[_REQ]._replace(
            host_indices=operation.host_indices
        )
        self.assertEqual(cache.waiting_storage_span(_REQ), (2, 8))

    def test_accepted_span_uses_logical_length_not_worker_progress(self):
        for host_length in (0, 2, 6):
            with self.subTest(host_length=host_length):
                cache, pipeline, _ = _staged_fixture()
                pipeline.staged_prefetches.clear()
                operation = SimpleNamespace(
                    storage_start=2,
                    storage_hit_count=6,
                    host_indices=None,
                    completed_tokens=0,
                    is_terminated=Mock(return_value=True),
                )
                cache.ongoing_prefetch[_REQ] = _OngoingPrefetch(
                    0,
                    RadixKey(range(6)),
                    torch.arange(host_length),
                    operation,
                    None,
                    {},
                )

                self.assertEqual(cache.waiting_storage_span(_REQ), (2, 8))
                operation.completed_tokens = 4
                self.assertEqual(cache.waiting_storage_span(_REQ), (2, 8))
                operation.is_terminated.assert_not_called()
                del cache.ongoing_prefetch[_REQ]
                self.assertIsNone(cache.waiting_storage_span(_REQ))

    def test_staged_span_disappears_when_the_hold_is_released(self):
        cache, pipeline, _ = _staged_fixture()
        self.assertEqual(cache.waiting_storage_span(_REQ), (2, 8))
        self.assertIsNone(cache.waiting_storage_span(CacheRequestHandle("r", 1)))

        pipeline.release_staged_hold(_REQ)

        self.assertIsNone(cache.waiting_storage_span(_REQ))

    def test_resident_mode_keeps_existing_accounting(self):
        cache, _, _ = _staged_fixture()
        cache.buffer_pipeline = None
        self.assertIsNone(cache.waiting_storage_span(_REQ))
        operation = SimpleNamespace(
            storage_start=2, storage_hit_count=6, completed_tokens=0
        )
        cache.ongoing_prefetch[_REQ] = _OngoingPrefetch(
            0, RadixKey(range(6)), torch.arange(6), operation, None, {}
        )
        # An accepted resident fetch may await admission-time completion handling.
        self.assertIsNone(cache.waiting_storage_span(_REQ))


class TestStoragePrefetchTimeout(unittest.TestCase):
    def test_expiry_is_agreed_even_before_a_peer_starts_waiting(self):
        """A rank that has not reached its admission poll must still adopt
        the agreed expiry, or it would re-issue the prefetch alone."""
        with tempfile.TemporaryDirectory() as tmpdir:
            torch.multiprocessing.spawn(
                _two_rank_prefetch_deadline,
                args=(f"{tmpdir}/gloo",),
                nprocs=2,
            )


def _two_rank_retry_trace(rank, rendezvous):
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        cache, pipeline, req = _staged_fixture()
        held = pipeline.staged_prefetches.pop(req.cache_request_handle)
        cache.cache_controller.prefetch_tokens_occupied = 0
        waiting = [SimpleNamespace(rid="head", storage_prefetch_retry_attempts=0), req]
        published = False
        issued = []
        for step in range(7):
            # Native completion arrives one pass earlier on rank 0. Only the
            # agreed completion may publish staging to the admission path.
            ready = torch.tensor([int(step >= rank + 1)])
            torch.distributed.all_reduce(ready, op=torch.distributed.ReduceOp.MIN)
            if ready.item() and not published:
                pipeline.staged_prefetches[req.cache_request_handle] = held
                cache.cache_controller.prefetch_tokens_occupied = 6
                published = True
            for retry_req, hit_end in cache.storage_prefetch_retries.pop_ready(
                waiting, 2, 8
            ):
                issued.append((step, retry_req.rid, hit_end))
            if pipeline.has_staged(req.cache_request_handle):
                full_match = 2 if step < 3 else 0
                cache.tree_core.match_full_device_prefix.return_value = (
                    full_match,
                    1,
                    full_match,
                )
                req.prefix_len = full_match
                if cache.buffer_pipeline.prepare_staged_prefetch(req):
                    assert (
                        cache.init_load_back(
                            InitLoadBackParams(None, req.host_hit_length, req=req)
                        )
                        is None
                    )
            snapshot = (
                list(issued),
                pipeline.has_staged(req.cache_request_handle),
                cache.cache_controller.prefetch_tokens_occupied,
            )
            snapshots = [None, None]
            torch.distributed.all_gather_object(snapshots, snapshot)
            assert snapshots[0] == snapshots[1], (step, snapshots)
        assert issued == [(4, "r", 8)], issued
        assert cache.cache_controller.load.call_count == 1
        assert cache.cache_controller.prefetch_tokens_occupied == 0
    finally:
        torch.distributed.destroy_process_group()


class TestStagedPrefetchLifecycle(unittest.TestCase):
    def test_pending_hit_end_survives_prefetch_completion(self):
        # A completed fetch leaves ongoing_prefetch before admission; the load
        # reporter must keep discounting the loaded L3 span, or a queued request
        # re-counts it as uncached work.
        cache, pipeline, _ = _staged_fixture()
        self.assertEqual(cache.get_pending_storage_hit_end(_REQ), 8)

        # The admission scan pops the loaded span; buffer mode still stages it.
        cache.pop_prefetch_loaded_span(_REQ)
        self.assertEqual(cache.get_pending_storage_hit_end(_REQ), 8)

        pipeline.staged_prefetches.clear()
        self.assertIsNone(cache.get_pending_storage_hit_end(_REQ))

    def test_cache_mode_pending_hit_end_survives_concurrent_dedup(self):
        # When a concurrent fetch of the same prefix already inserted it into L2,
        # this completion loads nothing new; the span is still cached, so the
        # load reporter must not re-count it as uncached work.
        for prefix_len, dropped, expected in (
            (8, False, 10),  # full dedup: loaded 0
            (3, False, 10),  # partial dedup: loaded 5
            (0, True, None),  # insert dropped: nothing is cached
        ):
            with self.subTest(prefix_len=prefix_len, dropped=dropped):
                cache = Mock()
                cache.page_size = 1
                cache.enable_storage_metrics = False
                cache.buffer_pipeline = None
                cache._check_hybrid_prefetch_result.return_value = True
                cache.cache_controller.prefetch_tokens_occupied = 100
                cache.prefetch_loaded_tokens_by_reqid = {}
                cache.prefetch_loaded_storage_start_by_reqid = {}
                cache.prefetch_storage_kv_end_by_reqid = {}
                cache.tree_core.insert_host.return_value = SimpleNamespace(
                    cache_actions=[],
                    prefix_len=prefix_len,
                    host_insert_dropped=dropped,
                )
                operation = SimpleNamespace(
                    handle=_REQ,
                    completed_tokens=8,
                    hash_value=[f"h{i}" for i in range(8)],
                    storage_start=2,
                    start_page=2,
                    query_pool_hit_pages={},
                    query_storage_kv_end=None,
                    pool_storage_result=None,
                )
                cache.ongoing_prefetch = {
                    _REQ: _OngoingPrefetch(
                        0, list(range(8)), torch.arange(8), operation, None, {}
                    )
                }

                UnifiedRadixCache._handle_prefetch_result(cache, operation)
                self.assertNotIn(_REQ, cache.ongoing_prefetch)
                self.assertEqual(
                    UnifiedRadixCache.get_pending_storage_hit_end(cache, _REQ),
                    expected,
                )

    def test_trim_and_stage_preserve_raw_token_boundaries(self):
        for bigram in (False, True):
            for trims in ((2,), (2, 2), (8,), (2, 6)):
                with self.subTest(bigram=bigram, trims=trims):
                    cache, pipeline, req = _staged_fixture()
                    pipeline.staged_prefetches.clear()
                    cache.tree_core.is_eagle = bigram
                    tokens = array("q", range(10 + int(bigram)))
                    cache.prefetch_from_storage(
                        req.cache_request_handle,
                        0,
                        tokens[2:],
                        matched_prefix_tokens=tokens[:2],
                        storage_hit_end=10,
                    )
                    info = cache.ongoing_prefetch[req.cache_request_handle]
                    operation = info.operation
                    self.assertEqual(len(info.prefetch_key), 8)
                    self.assertTrue(operation.assume_stored)
                    operation.hash_value = ["h0", "h1", "h2", "h3"]
                    operation.storage_hit_count = 8
                    self.assertIsNone(
                        cache.waiting_storage_span(req.cache_request_handle)
                    )
                    matched_len, hit_tokens = 2, 8
                    for trim in trims:
                        matched_len += trim
                        info, hit_tokens, aux_tokens = (
                            cache._trim_buffer_prefetch_full_head(
                                req.cache_request_handle,
                                info,
                                operation,
                                matched_len,
                                hit_tokens,
                            )
                        )
                        self.assertEqual(aux_tokens, 8)
                        self.assertEqual(
                            pipeline._prefetch_prefix_ctx[req.cache_request_handle][0],
                            list(tokens[:matched_len]),
                        )
                        self.assertEqual(
                            list(info.prefetch_key.raw_token_ids()),
                            list(tokens[matched_len:]),
                        )
                    # A capacity retry must retain the endpoint even when
                    # there is no FULL suffix and only SWA remains to load.
                    cache.tree_core.match_full_device_prefix.return_value = (
                        matched_len,
                        1,
                        matched_len,
                    )
                    pipeline.anchor_lock_cap_tokens = 100
                    pipeline.try_lock_anchor(req.cache_request_handle, hit_tokens)
                    anchor_key = (
                        cache.tree_core.match_full_device_prefix.call_args.args[0]
                    )
                    self.assertEqual(anchor_key.raw_token_ids(), tokens)
                    pipeline.release_anchor_lock(req.cache_request_handle)
                    cache.tree_core.match_full_device_prefix.reset_mock()
                    swa = PoolTransfer(name=PoolName.SWA, host_indices=torch.arange(4))
                    operation.pool_transfers = [swa]
                    operation.host_indices = torch.arange(hit_tokens)
                    operation.buffer_host_occupied_units = hit_tokens
                    cache.ongoing_prefetch[req.cache_request_handle] = info._replace(
                        host_indices=operation.host_indices, comp_xfers={"swa": [swa]}
                    )
                    cache.cache_controller.prefetch_tokens_occupied = hit_tokens
                    cache.storage_existence_cache = Mock()
                    if hit_tokens:
                        self.assertEqual(
                            cache.waiting_storage_span(req.cache_request_handle),
                            (matched_len, 10),
                        )
                    pipeline.stage_completed_prefetch(
                        req.cache_request_handle, hit_tokens, operation.hash_value
                    )
                    held = pipeline.staged_prefetches[req.cache_request_handle]
                    self.assertEqual(held.key_tokens, tokens)
                    self.assertEqual(held.matched_len, matched_len)
                    self.assertEqual(held.num_tokens, hit_tokens)
                    self.assertEqual(
                        cache.waiting_storage_span(req.cache_request_handle),
                        (matched_len, 10),
                    )
                    self.assertEqual(
                        len(RadixKey(held.key_tokens, is_bigram=bigram)), 10
                    )
                    # A joint match counts bigrams, not their extra raw boundary token.
                    req.prefix_len = 10
                    req.kv.cache_protected_len = 10
                    self.assertTrue(pipeline.prepare_staged_prefetch(req))
                    self.assertFalse(pipeline.has_staged(req.cache_request_handle))
                    cache.tree_core.match_full_device_prefix.assert_not_called()

    def test_storage_credit_starts_at_the_joint_device_match(self):
        """At admission, storage is credited with everything past the device's
        joint FULL+aux match, resident FULL the fetched aux tail unlocks
        included; only hit tokens that match covers are device_covered."""
        cache, pipeline, req = _staged_fixture()
        pipeline.staged_prefetches.clear()
        handle = req.cache_request_handle
        tokens = array("q", range(10))
        cache.prefetch_from_storage(
            handle,
            0,
            tokens[2:],
            matched_prefix_tokens=tokens[:2],
            storage_hit_end=10,
        )
        info = cache.ongoing_prefetch[handle]
        operation = info.operation
        operation.hash_value = ["h0", "h1", "h2", "h3"]
        operation.storage_hit_count = 8
        collector = cache.storage_metrics_collector = Mock()
        cache._storage_prefetch_hit_remaining_by_reqid[handle] = 8
        # FULL [2, 8) is on device: only [8, 10) and the SWA tail are fetched.
        info, hit_tokens, _ = cache._trim_buffer_prefetch_full_head(
            handle, info, operation, 8, 8
        )
        swa = PoolTransfer(name=PoolName.SWA, host_indices=torch.arange(4))
        operation.pool_transfers = [swa]
        operation.host_indices = torch.arange(hit_tokens)
        cache.ongoing_prefetch[handle] = info._replace(
            host_indices=operation.host_indices, comp_xfers={"swa": [swa]}
        )
        cache.storage_existence_cache = Mock()
        pipeline.stage_completed_prefetch(handle, hit_tokens, operation.hash_value)

        # A twin made [0, 6) jointly reusable while the fetch was held.
        cache.tree_core.match_full_device_prefix.return_value = (8, 1, 8)
        req.prefix_len = 6
        self.assertTrue(pipeline.prepare_staged_prefetch(req))
        self.assertEqual(
            split_cached_prefix_by_tier(
                prefix_len=10,
                host_hit_len=req.host_hit_length,
                storage_hit_len=req.storage_hit_length,
                storage_hit_start=req.storage_hit_start,
                host_hit_is_storage=req.host_hit_is_storage,
            ),
            (6, 0, 4),
        )
        collector.log_storage_prefetch_unfulfilled_tokens.assert_not_called()
        cache._settle_storage_prefetch_hit(handle, credited_tokens=4)
        collector.log_storage_prefetch_unfulfilled_tokens.assert_called_once_with(
            4, "device_covered"
        )

    def test_two_rank_completion_capacity_and_anchor_loss(self):
        with tempfile.TemporaryDirectory(prefix="prefetch-rank-test-") as directory:
            torch.multiprocessing.spawn(
                _two_rank_retry_trace, args=(f"{directory}/store",), nprocs=2, join=True
            )

    def test_next_pass_uses_fresh_joint_match(self):
        cache, pipeline, req = _staged_fixture(full_match=8)
        self.assertTrue(cache.buffer_pipeline.prepare_staged_prefetch(req))
        self.assertEqual((req.host_hit_length, req.swa_host_hit_length), (0, 4))
        self.assertEqual(req.kv.cache_protected_len, 8)
        plan = req.staged_prefetch_plan
        self.assertIs(
            plan.key.token_ids,
            pipeline.staged_prefetches[req.cache_request_handle].key_tokens,
        )
        cache.tree_core.match_full_device_prefix.assert_called_once()
        # A twin finished first: the next pass's joint match runs past the
        # staged span and is kept as is (a shrink would strand its recompute).
        req.prefix_len = 12
        req.last_node = 9
        req.kv.cache_protected_len = 12
        self.assertTrue(cache.buffer_pipeline.prepare_staged_prefetch(req))
        self.assertIsNone(req.staged_prefetch_plan)
        self.assertEqual(req.prefix_len, 12)
        self.assertEqual((req.last_node, req.kv.cache_protected_len), (9, 12))
        self.assertEqual((req.host_hit_length, req.swa_host_hit_length), (0, 0))
        self.assertFalse(pipeline.has_staged(req.cache_request_handle))
        self.assertEqual(cache.cache_controller.prefetch_tokens_occupied, 0)
        cache.cache_controller.mem_pool_host.free.assert_called_once()
        cache.tree_core.match_full_device_prefix.assert_called_once()

    def test_capacity_retry_keeps_buffers_without_a_storage_retry(self):
        for available in (0, 100):
            with self.subTest(full_available=available):
                cache, pipeline, req = _staged_fixture()
                cache.cache_controller.load.return_value = None
                cache.token_to_kv_pool_allocator.full_available_size.return_value = (
                    available
                )
                held = pipeline.staged_prefetches[req.cache_request_handle]
                pipeline.anchor_lock_cap_tokens = 8
                pipeline._prefetch_prefix_ctx[req.cache_request_handle] = (
                    [0, 1],
                    None,
                    None,
                )
                self.assertEqual(
                    pipeline.try_lock_anchor(req.cache_request_handle, 0), ("locked", 2)
                )
                anchor = pipeline.anchor_locks[req.cache_request_handle]
                cache.tree_core.match_full_device_prefix.reset_mock()
                for attempt in range(1, 4):
                    req.prefix_len = 2
                    self.assertTrue(cache.buffer_pipeline.prepare_staged_prefetch(req))
                    self.assertIsNone(
                        cache.init_load_back(
                            InitLoadBackParams(
                                best_match_node=None,
                                host_hit_length=req.host_hit_length,
                                req=req,
                            )
                        )
                    )
                    self.assertIs(
                        pipeline.staged_prefetches[req.cache_request_handle], held
                    )
                    self.assertIs(
                        pipeline.anchor_locks[req.cache_request_handle], anchor
                    )
                    self.assertEqual(pipeline.anchor_locked_tokens_, 2)
                    self.assertEqual(
                        cache.storage_prefetch_retries.pop_ready([req], 0, 8), []
                    )
                    self.assertEqual(
                        cache.tree_core.match_full_device_prefix.call_count, attempt
                    )
                    self.assertEqual(
                        cache.tree_core.collect_full_device_indices.call_count, attempt
                    )
                cache.cache_controller.mem_pool_host.free.assert_not_called()
                self.assertEqual(cache.cache_controller.prefetch_tokens_occupied, 6)
                cache.tree_core.dec_full_pin.assert_not_called()
                pipeline.release_staged_hold(req.cache_request_handle)
                cache.tree_core.dec_full_pin.assert_called_once_with(anchor.node_id)
                self.assertEqual(pipeline.anchor_locked_tokens_, 0)

    def test_next_pass_replans_growth_and_refetches_anchor_loss_once(self):
        cache, pipeline, req = _staged_fixture()
        self.assertTrue(cache.buffer_pipeline.prepare_staged_prefetch(req))
        self.assertEqual((req.host_hit_length, req.swa_host_hit_length), (6, 4))

        # Tree changes occur while queued, before the next preparation pass.
        cache.tree_core.match_full_device_prefix.return_value = (6, 1, 6)
        req.prefix_len = 2
        self.assertTrue(cache.buffer_pipeline.prepare_staged_prefetch(req))
        self.assertEqual((req.host_hit_length, req.swa_host_hit_length), (2, 4))
        self.assertTrue(pipeline.has_staged(req.cache_request_handle))
        self.assertEqual(cache.storage_prefetch_retries.pop_ready([req], 0, 8), [])

        cache.tree_core.match_full_device_prefix.return_value = (0, 0, 0)
        req.prefix_len = 0
        self.assertFalse(cache.buffer_pipeline.prepare_staged_prefetch(req))
        self.assertFalse(pipeline.has_staged(req.cache_request_handle))
        self.assertEqual(
            cache.storage_prefetch_retries.pop_ready([req], 0, 8), [(req, 8)]
        )
        self.assertEqual(cache.storage_prefetch_retries.pop_ready([req], 0, 8), [])
        self.assertEqual(cache.cache_controller.prefetch_tokens_occupied, 0)
        cache.cache_controller.load.assert_not_called()

    def test_retry_budget_bounds_reissues_and_paces_capacity_misses(self):
        """Past --hicache-storage-prefetch-retry-max-attempts a request stops
        re-issuing; a rate-limited cache-mode query is paced, not re-issued."""
        retries = StoragePrefetchRetries()
        head = SimpleNamespace(rid="head", storage_prefetch_retry_attempts=0)
        req = SimpleNamespace(rid="r", storage_prefetch_retry_attempts=8)
        retries.refetch(req.rid, 8)
        self.assertEqual(retries.pop_ready([head, req], 0, 8), [])
        req.storage_prefetch_retry_attempts = 7
        retries.refetch(req.rid, 8)
        self.assertEqual(retries.pop_ready([head, req], 0, 8), [(req, 8)])
        # A paced retry yields to the queue head; an immediate one is re-issued.
        retries.poll_miss(head.rid)
        retries.refetch(req.rid, 8)
        self.assertEqual(retries.pop_ready([head, req], 2, 8), [(req, 8)])

        cache, _, req = _staged_fixture()
        cache.host_memory_mode = "cache"
        cache.buffer_pipeline = None
        cache.cache_controller.prefetch_rate_limited = lambda: True
        tokens = array("q", range(10))
        cache.prefetch_from_storage(
            req.cache_request_handle,
            0,
            tokens[2:],
            matched_prefix_tokens=tokens[:2],
            storage_hit_end=10,
        )
        self.assertEqual(cache.ongoing_prefetch, {})
        retries = cache.storage_prefetch_retries
        self.assertEqual(retries.pop_ready([head, req], 2, 8), [])
        self.assertEqual(retries.pop_ready([head, req], 2, 8), [])
        self.assertEqual(retries.pop_ready([head, req], 2, 8), [(req, 10)])

    def test_staged_hold_drops_after_bounded_admission_deferrals(self):
        """A hold that cannot be materialized after max_staged_admission_defers
        passes is released, and the request re-plans without a new L3 query."""
        cache, pipeline, req = _staged_fixture()
        cache.cache_controller.load.return_value = None
        pipeline.max_staged_admission_defers = 3
        params = lambda: InitLoadBackParams(None, req.host_hit_length, req=req)
        for attempt in range(1, 4):
            req.prefix_len = 2
            self.assertTrue(pipeline.prepare_staged_prefetch(req))
            self.assertIsNone(cache.init_load_back(params()))
            self.assertEqual(pipeline.has_staged(req.cache_request_handle), attempt < 3)
        self.assertEqual(cache.cache_controller.prefetch_tokens_occupied, 0)
        self.assertEqual(cache.storage_prefetch_retries.pop_ready([req], 0, 8), [])
        self.assertTrue(pipeline.prepare_staged_prefetch(req))
        self.assertEqual((req.staged_prefetch_plan, req.storage_hit_length), (None, 0))

    def test_controller_terminated_query_counts_as_an_l3_miss(self):
        """A query the controller terminated (store miss or short hit) must feed
        the L3-miss counters, or a store that lost pages reads as zero misses."""
        cache = _hit_drain_fixture()
        _enqueue_query_result(cache, "miss", hit_tokens=0, terminated=True)
        _enqueue_query_result(cache, "short", hit_tokens=2, terminated=True)
        _drain_hits(cache, 2)
        stats = cache._prefetch_outcome_stats
        self.assertEqual(
            (
                stats["revoked_full_miss"],
                stats["revoked_insufficient"],
                stats["l3_miss_tokens"],
            ),
            (1, 1, 14),
        )
        self.assertEqual(cache.revoke_pending_prefetch.call_count, 2)
        head = SimpleNamespace(rid="head", storage_prefetch_retry_attempts=0)
        req = SimpleNamespace(rid="miss", storage_prefetch_retry_attempts=0)
        retries = cache.storage_prefetch_retries
        self.assertEqual(retries.pop_ready([head, req], 1, 8), [])
        self.assertEqual(retries.pop_ready([head, req], 1, 8), [(req, None)])

    def test_unservable_anchor_declines_before_any_staging(self):
        """A resident but unreadable device prefix must decline the fetch
        outright: nothing is allocated or parked for a retry, and the loss is
        counted under its own reason rather than anchor loss or host capacity."""
        cache = _hit_drain_fixture()
        handle = _enqueue_query_result(cache, "unservable", hit_tokens=6).handle
        cache.buffer_pipeline.try_lock_anchor = Mock(return_value=("unservable", 2))
        cache.cache_controller.prefetch_rate_limited = lambda: False
        cache._storage_prefetch_hit_remaining_by_reqid[handle] = 6
        cache.storage_metrics_collector = Mock()
        _drain_hits(cache, 1)
        stats = cache._prefetch_outcome_stats
        self.assertEqual(
            (stats["declined_unservable_prefix"], stats["declined_anchor_lost"]),
            (1, 0),
        )
        self.assertEqual(list(cache.pending_hit_allocs), [])
        cache.revoke_pending_prefetch.assert_called_once_with(handle)
        collector = cache.storage_metrics_collector
        collector.log_storage_prefetch_unfulfilled_tokens.assert_called_once_with(
            6, "unservable_prefix"
        )


class _FakeMetric:
    """Records label sets like prometheus_client, so a label typo fails loudly."""

    def __init__(self, name, documentation, labelnames=(), **kwargs):
        self.labelnames = set(labelnames)
        self.values = {}

    def labels(self, **kwargs):
        assert set(kwargs) == self.labelnames, (kwargs, self.labelnames)
        values, key = self.values, tuple(sorted(kwargs.items()))

        class _Child:
            def inc(self, n=1):
                values[key] = values.get(key, 0) + n

            def observe(self, v):
                values.setdefault(key, []).append(v)

            def set(self, v):
                values[key] = v

        return _Child()


class _FakeStorageCollector(StorageMetricsCollector):
    _counter_cls = _FakeMetric
    _gauge_cls = _FakeMetric
    _histogram_cls = _FakeMetric


def _label_hits(metric, **labels):
    return [
        v
        for k, v in metric.values.items()
        if all(dict(k).get(a) == b for a, b in labels.items())
    ]


def _diagnostic_flag(test, on, metrics=True):
    """Install --enable-hicache-diagnostic-metrics for one test."""
    override = get_context().override_server_args(
        enable_metrics=metrics, enable_hicache_diagnostic_metrics=on
    )
    override.install()
    test.addCleanup(override.restore)


class TestHybridPrefetchOutcomeMetrics(CustomTestCase):
    def _run_outcome(self, completed, expected, ok, diagnostic=True, **op):
        _diagnostic_flag(self, True)
        collector = _FakeStorageCollector({"model_name": "m"})
        fake_self = SimpleNamespace(
            enable_storage_metrics=True,
            enable_diagnostic_metrics=diagnostic,
            storage_metrics_collector=collector,
        )
        fields = dict(
            assume_stored=False,
            skip_reason=None,
            query_done_ts=None,
            kv_last_ts=None,
            sidecar_ts=None,
        )
        fields.update(op)
        UnifiedRadixCache._log_hybrid_prefetch_outcome(
            fake_self, SimpleNamespace(**fields), completed, expected, ok
        )
        return collector

    def test_kind_classification_and_precedence(self):
        """Every kind the radix cache can emit has a pre-built collector child
        (a typo would raise KeyError on the scheduler thread), a terminated
        prefetch is never reported as a short KV read even though its
        completed_tokens is short too."""
        cases = [
            ("success", dict(completed=1024, expected=1024, ok=True)),
            (
                "discard_terminated",
                dict(completed=0, expected=2048, ok=False, skip_reason="terminated"),
            ),
            (
                "discard_kv_short",
                dict(completed=512, expected=2048, ok=False, skip_reason="kv_short"),
            ),
            ("discard_pool_short", dict(completed=2048, expected=2048, ok=False)),
        ]
        for kind, kwargs in cases:
            with self.subTest(kind=kind):
                collector = self._run_outcome(**kwargs)
                self.assertEqual(
                    _label_hits(collector.hybrid_prefetch_result_total, kind=kind),
                    [1],
                )

    def test_read_age_uses_the_last_read_started(self):
        """One age per prefetch, from the query to the last read that started:
        the non-KV pool read when it ran, else the last KV batch."""
        collector = self._run_outcome(
            2048,
            2048,
            False,
            assume_stored=True,
            query_done_ts=100.0,
            kv_last_ts=102.0,
            sidecar_ts=None,
        )
        ages = collector.storage_read_age_seconds
        self.assertEqual(
            _label_hits(ages, kind="discard_pool_short", assume_stored="1"), [[2.0]]
        )

        collector = self._run_outcome(
            2048, 2048, True, query_done_ts=100.0, kv_last_ts=102.0, sidecar_ts=103.5
        )
        ages = collector.storage_read_age_seconds
        self.assertEqual(_label_hits(ages, kind="success", assume_stored="0"), [[3.5]])

    def test_read_age_keeps_terminated_apart_from_pool_short(self):
        """Terminated prefetches are slow by construction under the timeout
        policy, so their age must not land in the series the lease check reads."""
        collector = self._run_outcome(
            0,
            2048,
            False,
            skip_reason="terminated",
            query_done_ts=100.0,
            kv_last_ts=109.0,
        )
        ages = collector.storage_read_age_seconds
        self.assertEqual(_label_hits(ages, kind="discard_terminated"), [[9.0]])
        self.assertEqual(_label_hits(ages, kind="discard_pool_short"), [])

        # No existence query timestamp (e.g. the query path raised): no age.
        collector = self._run_outcome(
            0, 2048, False, query_done_ts=None, kv_last_ts=5.0
        )
        self.assertEqual(collector.storage_read_age_seconds.values, {})


class _Pool:
    def __init__(self, size, free):
        self.size = self.logical_size = size
        self.free = free

    def available_size(self):
        return self.free


class _NoAllocatorPool(_Pool):
    def available_size(self):
        raise NotImplementedError("reuses SWA transfer indices and has no allocator")


class TestDiagnosticFlagOff(CustomTestCase):
    def test_flag_needs_enable_metrics(self):
        """Without --enable-metrics nothing would be recorded, so the flag must
        not switch the hit-count all-reduce to the packed shape either."""
        _diagnostic_flag(self, True, metrics=False)
        self.assertFalse(hicache_diagnostic_metrics_enabled())
        collector = _FakeStorageCollector({"model_name": "m"})
        self.assertFalse(hasattr(collector, "storage_read_failed_keys_total"))

        _diagnostic_flag(self, True, metrics=True)
        self.assertTrue(hicache_diagnostic_metrics_enabled())

    def test_collector_registers_no_diagnostic_metrics(self):
        """With the flag off the new series are never created, so /metrics
        shows nothing extra."""
        _diagnostic_flag(self, False)
        collector = _FakeStorageCollector({"model_name": "m"})
        for name in (
            "storage_read_failed_keys_total",
            "hybrid_prefetch_result_total",
            "storage_read_age_seconds",
            "prefetch_query_rank_spread_tokens",
        ):
            self.assertFalse(hasattr(collector, name), name)

    def test_outcome_logging_is_skipped(self):
        collector = TestHybridPrefetchOutcomeMetrics._run_outcome(
            self, 2048, 2048, False, diagnostic=False, query_done_ts=1.0, kv_last_ts=2.0
        )
        self.assertEqual(collector.hybrid_prefetch_result_total.values, {})
        self.assertEqual(collector.storage_read_age_seconds.values, {})


@unittest.skip(
    "v0.5.23 exports host Mamba occupancy itself (hicache_host_mamba_*_states); "
    "our generic hicache_host_pool_stats gauge was dropped in the v0.5.23 rebase"
)
class TestHostPoolStats(CustomTestCase):
    def _reporter(self):
        group = SimpleNamespace(
            entry_map={
                PoolName.KV: SimpleNamespace(host_pool=_Pool(1024, 1024)),
                PoolName.MAMBA: SimpleNamespace(host_pool=_Pool(64, 16)),
                PoolName.INDEXER: SimpleNamespace(host_pool=_Pool(1024, 1024)),
                PoolName.DEEPSEEK_V4_C4_STATE: SimpleNamespace(
                    host_pool=_NoAllocatorPool(32, 0)
                ),
            }
        )
        reporter = SchedulerMetricsReporter.__new__(SchedulerMetricsReporter)
        reporter.stats = SchedulerStats()
        reporter.scheduler = SimpleNamespace(
            enable_hierarchical_cache=True,
            tree_cache=SimpleNamespace(
                token_to_kv_pool_host=_Pool(1024, 1000), host_pool_group=group
            ),
        )
        return reporter

    @unittest.skip("host pool stats moved to v0.5.23 hicache_host_mamba_*_states")
    def test_flag_off_reports_no_pool_stats(self):
        _diagnostic_flag(self, False)
        reporter = self._reporter()
        reporter._log_hicache_stats()
        self.assertEqual(reporter.stats.hicache_host_pool_stats, {})
        self.assertEqual(reporter.stats.hicache_host_used_tokens, 24)

    def test_only_allocator_pools_are_read(self):
        """A pool whose available_size() raises (DeepSeek V4 state pools) must
        not take the scheduler down, and derived pools that never allocate must
        not be reported as idle."""
        _diagnostic_flag(self, True)
        reporter = self._reporter()
        reporter._log_hicache_stats()
        self.assertEqual(reporter.stats.hicache_host_pool_stats, {"mamba": (48, 64)})
        self.assertEqual(reporter.stats.hicache_host_used_tokens, 24)


def _peer_min(peers):
    """_all_reduce stand-in for a two-rank group: elementwise MIN with a peer."""

    def reduce(tensor, op, groups):
        assert op == torch.distributed.ReduceOp.MIN
        peer = peers.pop(0)
        assert tensor.shape == peer.shape, "ranks must pack identically"
        tensor.copy_(torch.minimum(tensor, peer))

    return reduce


class TestPrefetchRankSpread(CustomTestCase):
    def test_query_spread_drops_non_signal_samples(self):
        """Only clean queries where some rank hit are recorded: a rank that saw
        the terminate reports 0 without querying, assume_stored skips the query,
        and all-rank misses would flood the zero bucket."""
        cache = _hit_drain_fixture()
        cache.enable_storage_metrics = True
        cache.enable_diagnostic_metrics = True
        cache.storage_metrics_collector = Mock()
        cache._invalidate_absent_from_hit_query = Mock()
        cache.discard_storage_prefetch_accounting = Mock()
        cases = [
            ("clean", 1024, 0, False, False),
            ("disagree", 0, 2048, False, False),
            ("terminated", 0, 2048, True, False),
            ("assumed", 1024, 0, False, True),
            ("all_miss", 0, 0, False, False),
        ]
        for rid, hit, spread, terminated, assumed in cases:
            cache.cache_controller.prefetch_hit_queue.put(
                SimpleNamespace(
                    handle=CacheRequestHandle(rid, 0),
                    storage_hit_count=hit,
                    query_rank_spread=spread,
                    assume_stored=assumed,
                    is_terminated=lambda t=terminated: t,
                )
            )
        cache._drain_storage_control_queues_impl(
            n_storage_hit=len(cases),
            n_ack_prefetch=0,
            n_backup=0,
            n_release=0,
            extra_release_counts={},
            log_metrics=False,
        )
        logged = [
            c.args[0]
            for c in cache.storage_metrics_collector.log_prefetch_query_rank_spread.call_args_list
        ]
        self.assertEqual(logged, [0, 2048])

    def test_query_spread_flag_off_records_nothing(self):
        cache = _hit_drain_fixture()
        cache.enable_storage_metrics = True
        cache.storage_metrics_collector = Mock()
        cache._invalidate_absent_from_hit_query = Mock()
        cache.discard_storage_prefetch_accounting = Mock()
        cache.cache_controller.prefetch_hit_queue.put(
            SimpleNamespace(
                handle=CacheRequestHandle("disagree", 0),
                storage_hit_count=0,
                query_rank_spread=2048,
                assume_stored=False,
                is_terminated=lambda: False,
            )
        )
        cache._drain_storage_control_queues_impl(
            n_storage_hit=1,
            n_ack_prefetch=0,
            n_backup=0,
            n_release=0,
            extra_release_counts={},
            log_metrics=False,
        )
        cache.storage_metrics_collector.log_prefetch_query_rank_spread.assert_not_called()

    def test_ack_reduction_keeps_scalar_shape(self):
        """The completion-sync collectives carry no spread: completed_tokens is
        a scalar and pool hits one int per pool, as before."""
        ctrl = object.__new__(HybridCacheController)
        ctrl.prefetch_completion_sync_groups = []
        pools = list(PoolName)
        peer_hits = [0] * len(pools)
        peer_hits[pools.index(PoolName.MAMBA)] = 3
        ctrl._all_reduce = _peer_min(
            [
                torch.tensor(60, dtype=torch.int),
                torch.tensor(peer_hits, dtype=torch.int),
            ]
        )
        ack = PrefetchAck(
            rid="r",
            operation=PrefetchOperation(_REQ, []),
            completed_tokens=100,
            pool_hits={PoolName.MAMBA.value: 5},
        )
        ctrl._reduce_prefetch_ack(ack)
        self.assertEqual(ack.completed_tokens, 60)
        self.assertEqual(ack.pool_hits[PoolName.MAMBA.value], 3)

    def _query(self, ctrl, peer_tensor):
        ctrl.storage_stop_event = threading.Event()
        ctrl.prefetch_queue = Queue()
        ctrl.prefetch_hit_queue = Queue()
        ctrl.prefetch_hits_sync_groups = []
        ctrl.page_size = 64
        ctrl._storage_hit_query = lambda op: (["h"] * 4, 256)
        reduce = _peer_min([peer_tensor])

        def reduce_then_stop(tensor, op, groups):
            reduce(tensor, op, groups)
            ctrl.storage_stop_event.set()

        ctrl._all_reduce = reduce_then_stop
        ctrl.prefetch_queue.put(SimpleNamespace(is_terminated=lambda: False))
        HiCacheController.prefetch_thread_func(ctrl)
        return ctrl.prefetch_hit_queue.get_nowait()

    def test_query_reduction_shape_matches_the_other_collective_users(self):
        """The hit-sync groups are also reduced as a scalar by the PP prefetch
        ticket path; a rank that packs a different shape deadlocks the group.
        Packing is therefore enabled only when the PP ticket group is absent."""
        ctrl = object.__new__(HiCacheController)
        ctrl.enable_diagnostic_metrics = True
        ctrl.pp_prefetch_command_group = None
        op = self._query(ctrl, torch.tensor([128, -128], dtype=torch.int))
        self.assertEqual((op.storage_hit_count, op.query_rank_spread), (128, 128))
        self.assertEqual(op.hash_value, ["h"] * 2)

        ctrl = object.__new__(HiCacheController)
        ctrl.enable_diagnostic_metrics = True
        ctrl.pp_prefetch_command_group = object()
        op = self._query(ctrl, torch.tensor(128, dtype=torch.int))
        self.assertEqual(op.storage_hit_count, 128)
        self.assertFalse(hasattr(op, "query_rank_spread"))

    def test_flag_off_keeps_the_original_scalar_collective(self):
        """With the flag off the hit-count all-reduce has the pre-change shape,
        so a mixed rollout of this code with the flag off cannot mismatch."""
        ctrl = object.__new__(HiCacheController)
        ctrl.enable_diagnostic_metrics = False
        ctrl.pp_prefetch_command_group = None
        op = self._query(ctrl, torch.tensor(128, dtype=torch.int))
        self.assertEqual(op.storage_hit_count, 128)
        self.assertFalse(hasattr(op, "query_rank_spread"))


class _FakeNodeCollectives:
    """Two node ranks: the test runs node rank 0, ``peer_ticket`` plays rank 1.
    ``peer_ticket=None`` mirrors this rank's key with host slot 5."""

    def __init__(self, peer_ticket=None, peer_flag=1, gather_error=None):
        self.peer_ticket = peer_ticket
        self.peer_flag = peer_flag
        self.gather_error = gather_error
        self.calls = []

    def all_gather(self, out, tensor, group):
        self.calls.append(("gather", group, tensor.tolist()))
        if self.gather_error is not None:
            raise self.gather_error
        out[0].copy_(tensor)
        peer = self.peer_ticket or [5, int(tensor[1])]
        out[1].copy_(torch.tensor(peer, dtype=tensor.dtype))

    def all_reduce(self, tensor, op, group):
        self.calls.append(("min", group, tensor.tolist()))
        tensor.fill_(min(int(tensor.item()), self.peer_flag))

    def __enter__(self):
        self._patches = [
            patch("torch.distributed.all_gather", self.all_gather),
            patch("torch.distributed.all_reduce", self.all_reduce),
            patch("torch.distributed.get_world_size", return_value=2),
        ]
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in self._patches:
            p.stop()


class TestKDANodeAggregatedRead(CustomTestCase):
    def _setup(self, *, is_leader=True):
        ctrl = object.__new__(HybridCacheController)
        ctrl.kda_node_aggregate = SimpleNamespace(
            is_leader=is_leader, prefetch_group="pg"
        )
        ctrl.storage_backend = Mock()
        ctrl.storage_backend.batch_get_v2.return_value = {}
        ctrl.storage_backend.batch_io_node_aggregated_mamba.return_value = [True]
        ctrl.mem_pool_host = SimpleNamespace(
            entry_map={
                PoolName.MAMBA: SimpleNamespace(host_pool=SimpleNamespace(page_size=1))
            }
        )
        ctrl.storage_page_group = 1
        mamba = PoolTransfer(
            name=PoolName.MAMBA,
            keys=["__placeholder__"],
            host_indices=torch.tensor([3]),
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        operation = PrefetchOperation(_REQ, [0, 1], pool_transfers=[mamba])
        operation.hash_value = ["h0", "h1"]
        ctrl.prepare_prefetch_sidecars(operation, len(operation.hash_value))
        return ctrl, operation

    def test_leader_reads_one_object_with_every_rank_slot(self):
        ctrl, operation = self._setup()
        with _FakeNodeCollectives() as node:
            pool_hits = ctrl._page_transfer_sidecar(operation, 2)
        self.assertEqual(len(node.calls), 1)
        args = ctrl.storage_backend.batch_io_node_aggregated_mamba.call_args
        self.assertEqual(args.args[0].keys, ["h1"])
        self.assertEqual(args.args[1], [[3, 5]])
        self.assertEqual(pool_hits, {PoolName.MAMBA: 1})

    def test_peer_skip_stops_leader_io_and_reports_no_mamba_hit(self):
        """A peer without a slot cannot receive the leader's write into its
        share, so the leader must not read the node object and the node must
        report a Mamba miss instead of restoring stale state on that rank."""
        ctrl, operation = self._setup()
        with _FakeNodeCollectives(peer_ticket=[-1, 0]) as node:
            pool_hits = ctrl._page_transfer_sidecar(operation, 2)
        self.assertEqual(node.calls[0][2][0], 3)
        ctrl.storage_backend.batch_io_node_aggregated_mamba.assert_not_called()
        self.assertEqual(pool_hits, {PoolName.MAMBA: 0})
        self.assertEqual(operation.skip_reason, "node_peer_skip")

    def _out_of_step(self):
        """Peer names another checkpoint; the launcher signal is captured."""
        module = "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller"
        patches = [
            patch(f"{module}.psutil.Process"),
            patch.object(HybridCacheController, "_node_out_of_step", False),
        ]
        process = patches[0].start()
        patches[1].start()
        for p in patches:
            self.addCleanup(p.stop)
        return process.return_value.parent.return_value.send_signal

    def test_ranks_naming_different_checkpoints_skip_and_stop_the_server(self):
        """Out-of-step node collectives pair this op with a peer's other op;
        the leader must not read one key into slots of different requests,
        and the server must stop since nothing can realign the node."""
        send_signal = self._out_of_step()
        ctrl, operation = self._setup()
        with (
            _FakeNodeCollectives(peer_ticket=[5, 12345]),
            self.assertLogs(level="ERROR"),
        ):
            pool_hits = ctrl._page_transfer_sidecar(operation, 2)
        ctrl.storage_backend.batch_io_node_aggregated_mamba.assert_not_called()
        self.assertEqual(pool_hits, {PoolName.MAMBA: 0})
        send_signal.assert_called_once_with(signal.SIGQUIT)

    def test_out_of_step_node_signals_the_launcher_once(self):
        """Every later op mismatches too until the tree is killed; it must
        keep skipping without re-signalling or re-logging."""
        send_signal = self._out_of_step()
        ctrl, _ = self._setup()
        with (
            _FakeNodeCollectives(peer_ticket=[5, 12345]),
            self.assertLogs(level="ERROR") as logs,
        ):
            for _ in range(3):
                _, operation = self._setup()
                self.assertEqual(
                    ctrl._page_transfer_sidecar(operation, 2), {PoolName.MAMBA: 0}
                )
        self.assertEqual(len(logs.records), 1)
        send_signal.assert_called_once_with(signal.SIGQUIT)

    def test_locally_skipped_rank_still_joins_the_exchange(self):
        """A rank whose KV read fell short must still run the exchange once,
        or its node peers block in the collective forever."""
        ctrl, operation = self._setup()
        with _FakeNodeCollectives() as node:
            pool_hits = ctrl._page_transfer_sidecar(operation, 1)
        self.assertEqual([c[2] for c in node.calls], [[-1, 0]])
        ctrl.storage_backend.batch_io_node_aggregated_mamba.assert_not_called()
        ctrl.storage_backend.batch_get_v2.assert_not_called()
        self.assertEqual(pool_hits, {})
        self.assertEqual(operation.skip_reason, "kv_short")

    def test_failed_preparation_still_joins_the_exchange_as_a_skip(self):
        """An error before the exchange must not drop this rank's collective,
        or every later op on the node pairs with the wrong peer op."""
        ctrl, operation = self._setup()
        with (
            _FakeNodeCollectives() as node,
            patch.object(
                ctrl,
                "_resolve_sidecar_nonkv_derived_pool_transfers",
                side_effect=RuntimeError("boom"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                ctrl._page_transfer_sidecar(operation, 2)
        self.assertEqual([c[2] for c in node.calls], [[-1, 0]])

    def test_failed_ticket_still_joins_the_exchange_as_a_skip(self):
        """Computing this rank's ticket happens before the collective, so its
        failure must be covered by the skip exchange too."""
        ctrl, operation = self._setup()
        with (
            _FakeNodeCollectives() as node,
            patch.object(ctrl, "_node_mamba_ticket", side_effect=RuntimeError("t")),
        ):
            with self.assertRaisesRegex(RuntimeError, "t"):
                ctrl._page_transfer_sidecar(operation, 2)
        self.assertEqual([c[2] for c in node.calls], [[-1, 0]])


class TestKDANodeAggregatedBackup(CustomTestCase):
    def _setup(self):
        """Node rank 0 = TP0: a KDA follower that also writes the MLA KV."""
        ctrl = object.__new__(HybridCacheController)
        ctrl.mla_dcp_node_aggregate = None
        ctrl.kda_node_aggregate = SimpleNamespace(is_leader=False, backup_group="bg")
        ctrl.storage_config = SimpleNamespace(is_storage_writer=True)
        ctrl.storage_page_group = 1
        ctrl.storage_backend = Mock()
        ctrl.storage_backend.batch_set_v2.return_value = {}
        ctrl.should_backup = lambda transfer: True
        mamba = PoolTransfer(
            name=PoolName.MAMBA, keys=["h0"], host_indices=torch.tensor([3])
        )
        operation = SimpleNamespace(
            id="b",
            pool_transfers=[mamba],
            prefix_keys=None,
            hash_value=["h0"],
            start_page=0,
            pool_storage_result=Mock(),
        )
        module = "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller"
        self._trace = [
            patch(f"{module}._init_op_trace"),
            patch(f"{module}._finish_op_trace"),
        ]
        for p in self._trace:
            p.start()
            self.addCleanup(p.stop)
        return ctrl, operation

    def test_node_min_runs_after_the_kv_write(self):
        """TP0's MLA write must not wait for the leader's KDA write."""
        ctrl, operation = self._setup()
        with _FakeNodeCollectives() as node:
            ctrl._page_backup_kv_with_trace = Mock(
                side_effect=lambda op: node.calls.append(("kv",))
            )
            ctrl._page_backup_with_stable_layout(operation)
        self.assertEqual([c[0] for c in node.calls], ["gather", "kv", "min"])

    def test_node_min_runs_when_the_kv_write_fails(self):
        """Peers block in the MIN unless this rank joins it on every op."""
        ctrl, operation = self._setup()
        with _FakeNodeCollectives() as node:
            ctrl._page_backup_kv_with_trace = Mock(side_effect=RuntimeError("kv"))
            with self.assertRaisesRegex(RuntimeError, "kv"):
                ctrl._page_backup_with_stable_layout(operation)
        self.assertEqual([c[0] for c in node.calls], ["gather", "min"])

    def test_no_node_min_after_the_exchange_itself_fails(self):
        """A broken exchange leaves the group out of step; the MIN would only
        wait out another timeout."""
        ctrl, operation = self._setup()
        ctrl._page_backup_kv_with_trace = Mock()
        with _FakeNodeCollectives(gather_error=RuntimeError("gloo")) as node:
            with self.assertRaisesRegex(RuntimeError, "gloo"):
                ctrl._page_backup_with_stable_layout(operation)
        self.assertEqual([c[0] for c in node.calls], ["gather"])


class TestKDANodeAggregatedFailureInjector(CustomTestCase):
    def test_injector_forwards_and_fails_the_aggregated_io(self):
        """Test-only fault injection must cover the node-aggregated KDA path:
        a zero-probability wrapper forwards it, a certain failure skips IO."""
        transfer = PoolTransfer(name=PoolName.MAMBA, keys=["h0"])
        for prob, expected in ((0.0, [True]), (1.0, [False])):
            with self.subTest(prob=prob):
                backend = Mock()
                backend.batch_io_node_aggregated_mamba.return_value = [True]
                wrapper = HiCacheStorageFailureInjector(backend, 0.0, prob)
                result = wrapper.batch_io_node_aggregated_mamba(
                    transfer, [[3, 5]], is_set=True
                )
                self.assertEqual(result, expected)
                self.assertEqual(
                    backend.batch_io_node_aggregated_mamba.called, prob == 0.0
                )


class TestBufferOnlyKDANodeAggregation(CustomTestCase):
    def _make_backup_ctrl(self, *, is_leader: bool):
        ctrl = object.__new__(HybridCacheController)
        ctrl.host_memory_mode = "buffer_only"
        ctrl.mla_dcp_node_aggregate = None
        ctrl.kda_node_aggregate = SimpleNamespace(
            is_leader=is_leader, backup_group="bg"
        )
        ctrl.storage_config = SimpleNamespace(is_storage_writer=not is_leader)
        ctrl.page_size = 64
        ctrl.storage_page_group = 1
        ctrl.storage_backend = Mock()
        ctrl.storage_backend.batch_set_v2.return_value = {}
        ctrl.storage_backend.batch_io_node_aggregated_mamba.return_value = [True]
        ctrl.should_backup = lambda transfer: True
        ctrl._page_backup_kv_with_trace = Mock()
        return ctrl

    def test_buffer_only_alternating_kv_and_mamba_backups_stay_in_step(self):
        """Buffer mode submits KV-only and MAMBA-only backup ops separately.
        Both ranks must enter the node slot exchange and MIN reduction on every
        op in the same order: KV-only ops exchange skip tickets; MAMBA-only ops
        exchange host slots and let only the leader write."""
        module = "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller"
        kv_op = SimpleNamespace(
            id="kv-1",
            pool_transfers=[],
            prefix_keys=None,
            hash_value=["h0", "h1"],
            start_page=0,
            pool_storage_result=Mock(),
        )
        mamba_op = SimpleNamespace(
            id="mamba-1",
            pool_transfers=[
                PoolTransfer(
                    name=PoolName.MAMBA,
                    keys=["h1"],
                    host_indices=torch.tensor([4]),
                )
            ],
            prefix_keys=None,
            hash_value=[],
            start_page=0,
            pool_storage_result=Mock(),
        )
        with (
            patch(f"{module}._init_op_trace"),
            patch(f"{module}._finish_op_trace"),
        ):
            for is_leader in (False, True):
                with self.subTest(is_leader=is_leader):
                    ctrl = self._make_backup_ctrl(is_leader=is_leader)
                    calls = []

                    def fake_gather(out, tensor, group):
                        calls.append(("gather", group, tensor.tolist()))
                        out[0].copy_(tensor)
                        peer = [-1, 0] if int(tensor[0]) < 0 else [7, int(tensor[1])]
                        out[1].copy_(torch.tensor(peer, dtype=tensor.dtype))

                    def fake_reduce(tensor, op, group):
                        calls.append(("min", group, int(tensor.item())))

                    with (
                        patch("torch.distributed.all_gather", fake_gather),
                        patch("torch.distributed.all_reduce", fake_reduce),
                        patch("torch.distributed.get_world_size", return_value=2),
                    ):
                        ctrl._page_backup_with_stable_layout(kv_op)
                        ctrl._page_backup_with_stable_layout(mamba_op)
                        ctrl._page_backup_with_stable_layout(kv_op)

                    self.assertEqual(
                        [c[0] for c in calls],
                        ["gather", "min", "gather", "min", "gather", "min"],
                    )
                    # KV-only ops send skip ticket (-1); MAMBA-only sends slot 4.
                    self.assertEqual(calls[0][2][0], -1)
                    self.assertEqual(calls[2][2][0], 4)
                    self.assertEqual(calls[4][2][0], -1)
                    if is_leader:
                        ctrl.storage_backend.batch_io_node_aggregated_mamba.assert_called_once()
                    else:
                        ctrl.storage_backend.batch_io_node_aggregated_mamba.assert_not_called()

    def test_buffer_only_follower_mamba_slot_held_until_ack_reduced(self):
        """In buffer_only mode, abandoning an in-flight prefetch on a KDA
        node-aggregate follower must not release the MAMBA staging slot before
        pool_transfers_done is set by the MIN-reduced ACK; only the ACK drain
        releases it once the leader's read into the shared memfd has finished."""
        from array import array
        from queue import Queue

        from sglang.srt.managers.cache_controller import PrefetchAck
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            PrefetchOperation,
        )
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
        from sglang.srt.mem_cache.unified_radix_cache import (
            UnifiedRadixCache,
            _OngoingPrefetch,
        )

        mamba_xfer = PoolTransfer(
            name=PoolName.MAMBA,
            keys=["h1"],
            host_indices=torch.tensor([6]),
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        op = PrefetchOperation(
            CacheRequestHandle("r1", 1),
            [1, 2, 3, 4],
            pool_transfers=[mamba_xfer],
        )
        op.host_indices = torch.tensor([10, 11, 12, 13])
        op.completed_tokens = 0
        op.pool_transfers_done = False

        released = []
        cc = SimpleNamespace(
            pp_prefetch_command_group=None,
            terminate_prefetch=lambda o: (o.completed_tokens, None),
            append_host_mem_release=lambda host_indices=None, extra_pools=None: released.append(
                (host_indices, extra_pools)
            ),
            prefetch_tokens_occupied=4,
            prefetch_hit_queue=Queue(),
            ack_prefetch_queue=Queue(),
            ack_backup_queue=Queue(),
            host_mem_release_queue=Queue(),
            extra_host_mem_release_queues={},
        )
        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.host_memory_mode = "buffer_only"
        cache.cache_controller = cc
        cache.linker = None
        cache.buffer_pipeline = SimpleNamespace(
            release_staged_hold=lambda req: False,
            pop_prefix_ctx=lambda req: None,
            release_anchor_lock=lambda req: None,
        )
        cache.pending_hit_allocs = OrderedDict()
        cache._inflight_prefetch_io_ops = {op.id}
        cache._storage_prefetch_wait = {}
        cache.prefetch_loaded_tokens_by_reqid = {}
        cache.prefetch_loaded_storage_start_by_reqid = {}
        cache.prefetch_storage_kv_end_by_reqid = {}
        cache.storage_prefetch_retries = Mock()
        cache._storage_prefetch_hit_remaining_by_reqid = {}
        cache.ongoing_prefetch = {
            op.handle: _OngoingPrefetch(
                0,
                RadixKey(array("q", [1, 2, 3, 4])),
                op.host_indices,
                op,
                None,
                {ComponentType.MAMBA: [mamba_xfer]},
            )
        }

        # Follower abandons while leader read is still in flight (pool_transfers_done=False).
        cache._abandon_attempt(op.handle)
        self.assertEqual(len(released), 1)
        self.assertIsNone(released[0][1])  # MAMBA slot NOT released yet
        self.assertEqual(cache._inflight_prefetch_io_ops, {op.id})

        # A retry may already own the same handle when the old ACK arrives.
        retry = PrefetchOperation(op.handle, op.token_ids)
        retry.host_indices = torch.arange(20, 24)
        cache.ongoing_prefetch[retry.handle] = _OngoingPrefetch(
            0,
            RadixKey(array("q", retry.token_ids)),
            retry.host_indices,
            retry,
            None,
            {},
        )
        cache._inflight_prefetch_io_ops.add(retry.id)

        # Leader finishes and MIN-reduced ACK arrives: ACK drain releases the MAMBA slot.
        cc.ack_prefetch_queue.put(
            PrefetchAck(rid=op.request_id, operation=op, completed_req=True)
        )
        cache._drain_storage_control_queues_impl(
            n_storage_hit=0,
            n_ack_prefetch=1,
            n_backup=0,
            n_release=0,
            extra_release_counts={},
            log_metrics=False,
        )
        self.assertEqual(len(released), 2)
        self.assertEqual(released[1][1], [mamba_xfer])
        self.assertEqual(cache._inflight_prefetch_io_ops, {retry.id})
        self.assertIs(cache.ongoing_prefetch[retry.handle].operation, retry)


class TestStorageKvEndBranchCheckpoint(CustomTestCase):
    def _make_cache_for_prefetch_result(self, *, page_size=64, dropped=False):
        cache = Mock()
        cache.page_size = page_size
        cache.enable_storage_metrics = False
        cache.buffer_pipeline = None
        cache.kda_l3_stats = None
        cache._check_hybrid_prefetch_result.return_value = True
        cache.cache_controller.prefetch_tokens_occupied = 1024
        cache.prefetch_loaded_tokens_by_reqid = {}
        cache.prefetch_loaded_storage_start_by_reqid = {}
        cache.prefetch_storage_kv_end_by_reqid = {}
        cache.tree_core.insert_host.return_value = SimpleNamespace(
            cache_actions=[],
            prefix_len=0,
            host_insert_dropped=dropped,
        )
        return cache

    def _run_handle_prefetch_result(
        self,
        *,
        page_size=64,
        start_page=16,
        kv_pages=25,
        completed_tokens=512,
        dropped=False,
    ):
        cache = self._make_cache_for_prefetch_result(
            page_size=page_size, dropped=dropped
        )
        num_pages = completed_tokens // page_size
        operation = SimpleNamespace(
            handle=_REQ,
            completed_tokens=completed_tokens,
            hash_value=[f"h{i}" for i in range(num_pages)],
            storage_start=start_page * page_size,
            start_page=start_page,
            query_pool_hit_pages={PoolName.KV: kv_pages} if kv_pages else {},
            query_storage_kv_end=(start_page + kv_pages) * page_size
            if kv_pages
            else None,
            pool_storage_result=None,
        )
        cache.ongoing_prefetch = {
            _REQ: _OngoingPrefetch(
                0,
                list(range(completed_tokens)),
                torch.arange(completed_tokens),
                operation,
                None,
                {},
            )
        }
        UnifiedRadixCache._handle_prefetch_result(cache, operation)
        return cache

    def _make_req_for_match(
        self,
        *,
        prompt_len,
        storage_kv_end_hint,
        prefix_len=512,
        host_hit_length=512,
        local_branching=None,
        positional_embed_overrides=None,
    ):
        from sglang.srt.managers.schedule_batch import Req

        req = Req.__new__(Req)
        req.rid = "r-branch"
        req.is_dllm = lambda: False
        req.refresh_fill_ids = lambda: None
        req.full_untruncated_fill_ids = array("q", range(prompt_len))
        req._compute_max_prefix_len = lambda input_len: input_len - 1
        req.session = None
        req.return_logprob = False
        req.logprob_start_len = -1
        req.positional_embed_overrides = positional_embed_overrides
        req.prefix_len = prefix_len
        req.host_hit_length = host_hit_length
        req.mamba_branching_seqlen = None
        req.storage_kv_end_hint = storage_kv_end_hint
        req.is_retracted = False
        req.multimodal_inputs = None
        req.kv = Mock()

        tree_cache = SimpleNamespace(
            page_size=512,
            supports_mamba=lambda: True,
        )
        match_result = SimpleNamespace(
            mamba_branching_seqlen=local_branching,
            cache_protected_len=None,
        )
        return req, tree_cache, match_result

    def test_prefetch_records_kv_end_and_clears_on_drop_or_abandon(self):
        """A completed cache-mode prefetch must record the L3 KV extent, pop it
        once, and drop it on host-insert drop or request abandon."""
        cache = self._run_handle_prefetch_result(
            page_size=64, start_page=16, kv_pages=25, completed_tokens=512
        )
        self.assertEqual(
            UnifiedRadixCache.pop_prefetch_storage_kv_end(cache, _REQ),
            (16 + 25) * 64,
        )
        self.assertIsNone(UnifiedRadixCache.pop_prefetch_storage_kv_end(cache, _REQ))

        dropped_cache = self._run_handle_prefetch_result(
            page_size=64, start_page=16, kv_pages=25, completed_tokens=512, dropped=True
        )
        self.assertNotIn(_REQ, dropped_cache.prefetch_storage_kv_end_by_reqid)

        cache.prefetch_storage_kv_end_by_reqid[_REQ] = 4096
        cache._storage_prefetch_wait = {}
        cache.linker = None
        cache.storage_prefetch_retries = StoragePrefetchRetries()
        cache.discard_storage_prefetch_accounting = Mock()
        UnifiedRadixCache._abandon_attempt(cache, _REQ)
        self.assertNotIn(_REQ, cache.prefetch_storage_kv_end_by_reqid)

    def test_revoked_l3_miss_keeps_kv_end_unless_deadline_expired(self):
        """A KV hit with no restorable Mamba checkpoint still seeds the next
        Mamba checkpoint when the storage prefetch is revoked for a miss or a
        below-threshold hit."""
        cases = [
            ("full_miss", 0, True, False, 2560),
            ("below_threshold", 2, False, False, 2560),
            ("deadline", 0, True, True, None),
        ]
        for name, hit_tokens, terminated, deadline, expected in cases:
            with self.subTest(name=name):
                cache = _hit_drain_fixture()
                cache.prefetch_threshold = 4
                cache.prefetch_storage_kv_end_by_reqid = {}
                cache._invalidate_absent_from_hit_query = Mock()
                handle = CacheRequestHandle(name, 0)
                operation = SimpleNamespace(
                    request_id=name,
                    handle=handle,
                    storage_start=0,
                    storage_hit_count=hit_tokens,
                    stats_requested_tokens=4096,
                    all_hash_values=None,
                    deadline_expired=deadline,
                    query_storage_kv_end=2560,
                    query_rank_spread=None,
                    assume_stored=False,
                    is_terminated=lambda: terminated,
                )
                cache.ongoing_prefetch[handle] = _OngoingPrefetch(
                    0, RadixKey(array("q", range(8))), None, operation, None, {}
                )
                cache.cache_controller.prefetch_hit_queue.put(operation)

                cache._drain_storage_control_queues_impl(
                    n_storage_hit=1,
                    n_ack_prefetch=0,
                    n_backup=0,
                    n_release=0,
                    extra_release_counts={},
                    log_metrics=False,
                )

                actual = cache.prefetch_storage_kv_end_by_reqid.get(handle)
                self.assertEqual(actual, expected)
                cache.revoke_pending_prefetch.assert_called_once_with(handle)

    def test_late_query_from_superseded_op_does_not_overwrite_or_revoke_retry(self):
        """A late hit-query result from a revoked op must not publish its stale
        KV endpoint, touch accounting, or revoke a newer retry under the same
        request handle."""
        cache = _hit_drain_fixture()
        cache.prefetch_threshold = 4
        cache.prefetch_storage_kv_end_by_reqid = {}
        cache._invalidate_absent_from_hit_query = Mock()
        cache.discard_storage_prefetch_accounting = Mock()
        handle = CacheRequestHandle("stale_after_retry", 0)
        stale_op = SimpleNamespace(
            request_id=handle.rid,
            handle=handle,
            storage_start=0,
            storage_hit_count=8,
            stats_requested_tokens=4096,
            all_hash_values=None,
            deadline_expired=False,
            query_storage_kv_end=2560,
            query_rank_spread=None,
            assume_stored=False,
            is_terminated=lambda: True,
        )
        new_op = SimpleNamespace(
            request_id=handle.rid,
            handle=handle,
            storage_start=0,
            storage_hit_count=0,
            stats_requested_tokens=4096,
            all_hash_values=None,
            deadline_expired=False,
            query_storage_kv_end=None,
            query_rank_spread=None,
            assume_stored=False,
            is_terminated=lambda: False,
        )
        cache.ongoing_prefetch[handle] = _OngoingPrefetch(
            0, RadixKey(array("q", range(8))), None, new_op, None, {}
        )
        cache.cache_controller.prefetch_hit_queue.put(stale_op)

        cache._drain_storage_control_queues_impl(
            n_storage_hit=1,
            n_ack_prefetch=0,
            n_backup=0,
            n_release=0,
            extra_release_counts={},
            log_metrics=False,
        )

        self.assertNotIn(handle, cache.prefetch_storage_kv_end_by_reqid)
        cache.revoke_pending_prefetch.assert_not_called()
        cache.discard_storage_prefetch_accounting.assert_not_called()
        self.assertIs(cache.ongoing_prefetch[handle].operation, new_op)

    def test_retry_retires_only_the_declined_hit(self):
        """A declined FIFO head must neither underflow nor drop the next read."""
        for reason, count, paused in (
            ("device_covered", 1, False),
            ("anchor_lost", 2, False),
            ("anchor_lost", 2, True),
        ):
            with self.subTest(reason=reason, paused=paused):
                cache, pipeline = _pending_hit_fixture()
                cc = cache.cache_controller
                cc.can_fit_prefetch_host_buffers = lambda op, tokens: True
                cc.allocate_storage_hit = lambda op, n, **kw: (torch.arange(n), n)
                ops = [
                    _enqueue_query_result(cache, f"waiting-{i}", hit_tokens=8)
                    for i in range(count)
                ]
                for op in ops:
                    op.hash_value = ["h0", "h1", "h2", "h3"]

                stats = cache._prefetch_outcome_stats
                cc.prefetch_rate_limited = lambda: True
                _drain_hits(cache, count, admit=not paused)
                if paused:
                    self.assertEqual(stats["declined_rate_limited"], 0)
                    _drain_hits(cache, 0)
                _drain_hits(cache, 0)
                self.assertEqual(stats["declined_rate_limited"], count)
                self.assertEqual(list(cache.pending_hit_allocs.values()), ops)
                self.assertTrue(cc.prefetch_buffer.empty())
                self.assertEqual(len(cache.ongoing_prefetch), count)

                cc.prefetch_rate_limited = lambda: False
                first_anchor = "anchor_lost" if reason == "anchor_lost" else "no_anchor"
                pipeline.try_lock_anchor = lambda handle, n: (
                    first_anchor if handle == ops[0].handle else "no_anchor",
                    0,
                )
                pipeline.staged_span_covered = lambda handle, n: handle == ops[0].handle
                _drain_hits(cache, 0)

                self.assertFalse(cache.pending_hit_allocs)
                self.assertNotIn(ops[0].handle, cache.ongoing_prefetch)
                self.assertEqual(stats[f"declined_{reason}"], 1)
                self.assertEqual(stats["declined_rate_limited"], count)
                if count == 2:
                    self.assertIs(cc.prefetch_buffer.get_nowait(), ops[1])
                    self.assertEqual(cc.prefetch_tokens_occupied, 8)
                self.assertTrue(cc.prefetch_buffer.empty())

    def test_parked_superseded_op_does_not_revoke_retry(self):
        """A parked hit from an earlier attempt must not revoke a newer retry
        installed under the same handle."""
        cache = _hit_drain_fixture()
        cache.host_memory_mode = "buffer_only"
        handle = CacheRequestHandle("parked_after_retry", 0)
        stale_op = PrefetchOperation(handle, list(range(8)))
        stale_op.mark_terminate()
        new_op = PrefetchOperation(handle, list(range(8)))
        cache.pending_hit_allocs[handle] = stale_op
        cache.ongoing_prefetch[handle] = _OngoingPrefetch(
            0, RadixKey(array("q", range(8))), None, new_op, None, {}
        )

        _drain_hits(cache, 0)

        self.assertFalse(cache.pending_hit_allocs)
        cache.revoke_pending_prefetch.assert_not_called()
        self.assertIs(cache.ongoing_prefetch[handle].operation, new_op)

    def test_paused_drain_prunes_cancelled_parked_hit_and_retires_miss(self):
        """A paused cache retires misses and cancellations without issuing GETs."""
        cache, pipeline = _pending_hit_fixture()
        cancel_op = _enqueue_query_result(cache, "cancel_parked", hit_tokens=8)
        _drain_hits(cache, 1, admit=False)
        self.assertFalse(pipeline.is_idle())
        cache._abandon_attempt(cancel_op.handle)
        self.assertFalse(cache.pending_hit_allocs)
        self.assertTrue(pipeline.is_idle())

        stale_op = _enqueue_query_result(cache, "retry_parked", hit_tokens=8)
        live_op = _enqueue_query_result(cache, "live_parked", hit_tokens=8)
        _drain_hits(cache, 2, admit=False)
        stale_op.mark_terminate()
        miss = _enqueue_query_result(
            cache, "paused_miss", hit_tokens=0, terminated=True
        )
        retry = _enqueue_query_result(cache, stale_op.request_id, hit_tokens=8)
        _drain_hits(cache, 2, admit=False)

        self.assertEqual(list(cache.pending_hit_allocs.values()), [live_op, retry])
        self.assertNotIn(miss.handle, cache.ongoing_prefetch)
        self.assertIs(cache.ongoing_prefetch[retry.handle].operation, retry)
        self.assertTrue(cache.cache_controller.prefetch_buffer.empty())

    def test_storage_prefetch_retry_discards_unconsumed_kv_end(self):
        """A reissued lookup must not reuse the preceding attempt's endpoint."""
        from sglang.srt.managers.scheduler import Scheduler

        cache = _hit_drain_fixture()
        handle = CacheRequestHandle("retry", 0)
        cache.prefetch_storage_kv_end_by_reqid = {handle: 2560}
        cache.pop_prefetch_storage_kv_end = lambda request: (
            cache.prefetch_storage_kv_end_by_reqid.pop(request, None)
        )
        req = SimpleNamespace(
            rid=handle.rid,
            cache_request_handle=handle,
            storage_kv_end_hint=2560,
            storage_prefetch_retry_attempts=0,
        )
        scheduler = SimpleNamespace(
            tree_cache=cache,
            _prefetch_kvcache=Mock(),
        )
        memory = SimpleNamespace(hicache_storage_prefetch_retry_max_attempts=8)

        with patch("sglang.srt.managers.scheduler.get_memory", return_value=memory):
            Scheduler._retry_storage_prefetch(scheduler, req)

        self.assertNotIn(handle, cache.prefetch_storage_kv_end_by_reqid)
        self.assertIsNone(req.storage_kv_end_hint)
        scheduler._prefetch_kvcache.assert_called_once_with(req, None)

    def test_init_next_round_input_places_and_bounds_l3_branch_checkpoint(self):
        """L3 fallback past an earlier Mamba state must align the KV extent to
        the checkpoint grid, cap it inside the prompt, keep deeper local
        branches, and skip non-advancing or embed-override cases."""
        from sglang.srt.managers import schedule_batch as sb

        cases = [
            # kv_end=2624 -> floor512(2624)=2560 > boundary=1024
            ("fallback_sets_aligned_branch", 4000, 2624, 512, 512, None, None, 2560),
            # kv_end == boundary -> no branch checkpoint
            ("no_fallback_stays_none", 4000, 1024, 512, 512, None, None, None),
            # local branch (3072) deeper than L3 hint (2560) -> preserve local
            ("deeper_local_branch_kept", 4000, 2624, 512, 512, 3072, None, 3072),
            # kv_end beyond prompt -> clamp to len(prompt) - 1 then align
            ("hint_clamped_to_prompt", 2100, 4096, 512, 512, None, None, 2048),
            # positional_embed_overrides disables prefix cache -> ignore hint
            ("embed_overrides_ignored", 4000, 2624, 512, 512, None, object(), None),
        ]
        for (
            name,
            prompt_len,
            hint,
            prefix_len,
            host_hit,
            local_branch,
            embed_overrides,
            expected,
        ) in cases:
            with self.subTest(name=name):
                req, tree_cache, match_result = self._make_req_for_match(
                    prompt_len=prompt_len,
                    storage_kv_end_hint=hint,
                    prefix_len=prefix_len,
                    host_hit_length=host_hit,
                    local_branching=local_branch,
                    positional_embed_overrides=embed_overrides,
                )
                with (
                    patch.object(sb, "match_kv_cache", return_value=match_result),
                    patch.object(sb, "mamba_checkpoint_grid", return_value=512),
                ):
                    req.init_next_round_input(tree_cache)
                self.assertEqual(req.mamba_branching_seqlen, expected)

    def test_base_prefix_cache_default_and_retract_clear_storage_kv_end(self):
        """Non-unified caches must return None by default, and retraction must
        clear any prior L3 KV-end hint."""
        self.assertIsNone(BasePrefixCache.pop_prefetch_storage_kv_end(object(), _REQ))

        from sglang.srt.managers.schedule_batch import Req

        req = Req.__new__(Req)
        req.retraction_count = 0
        req.input_embeds = None
        req.kv = Mock()
        req.storage_kv_end_hint = 2560
        req.mamba_branching_seqlen = 2560
        req.reset_for_retract()
        self.assertIsNone(req.storage_kv_end_hint)
        self.assertIsNone(req.mamba_branching_seqlen)

    def _sync_query(self, *, kv_pages=30, peer_pages=25, ticketed=False, assumed=False):
        ctrl = HybridCacheController.__new__(HybridCacheController)
        ctrl.page_size = 64
        ctrl.storage_page_group = 1
        ctrl.enable_diagnostic_metrics = False
        ctrl._kda_l3_stats_enabled = False
        ctrl.prefetch_hits_sync_groups = []
        mamba = PoolTransfer(
            name=PoolName.MAMBA, hit_policy=PoolHitPolicy.TRAILING_PAGES
        )
        op = PrefetchOperation(
            _REQ,
            list(range(2048)),
            start_page=16,
            pool_transfers=[mamba],
            assume_stored=assumed,
        )
        self.assertFalse(op.is_pp_broadcast)
        op.pool_storage_result.restorable_prefix_pages = [8]
        if ticketed:
            op.is_pp_broadcast = True
        op.query_pool_hit_pages = {} if kv_pages is None else {PoolName.KV: kv_pages}

        def peer_min(packed, reduce_op, groups):
            self.assertEqual(reduce_op, torch.distributed.ReduceOp.MIN)
            if peer_pages is not None:
                i = (
                    len(op.token_ids) // ctrl.page_size
                    + 1
                    + list(PoolName).index(PoolName.KV)
                )
                packed[i] = min(int(packed[i]), peer_pages)

        ctrl._all_reduce = peer_min
        self.assertEqual(ctrl._sync_prefetch_hit_query(op, 512), 512)
        op.hash_value = [f"h{i}" for i in range(8)]
        op.storage_hit_count = 512
        op.storage_start = 1024
        return ctrl, op

    def _stage_buffer_result(self, *, trim_tokens=0, drop=False):
        ctrl, op = self._sync_query()
        ctrl.trim_prefetch_full_head(op, trim_tokens)
        remaining = 512 - trim_tokens
        op.completed_tokens = remaining
        op.host_indices = torch.arange(remaining)
        op.buffer_host_occupied_units = remaining
        mamba = PoolTransfer(
            name=PoolName.MAMBA, keys=["h7"], host_indices=torch.tensor([4])
        )
        op.pool_transfers = [mamba]
        cache = self._make_cache_for_prefetch_result()
        cache.cache_controller.prefetch_tokens_occupied = remaining
        cache.cache_controller.pp_prefetch_command_group = None
        cache.ongoing_prefetch = {
            _REQ: _OngoingPrefetch(
                0,
                RadixKey(array("q", range(1024 + trim_tokens, 1536))),
                op.host_indices,
                op,
                None,
                {ComponentType.MAMBA: [mamba]},
            )
        }
        pipeline = BufferModePipeline.__new__(BufferModePipeline)
        pipeline._cache = cache
        pipeline.reset()
        pipeline._free_staging_now = Mock()
        cache.buffer_pipeline = pipeline
        if not drop:
            pipeline.set_prefix_ctx(_REQ, list(range(1024 + trim_tokens)))
        else:
            # No prefix context means the completed bounce cannot be spliced.
            cache.prefetch_storage_kv_end_by_reqid[_REQ] = 4096
        UnifiedRadixCache._handle_prefetch_result(cache, op)
        return cache, pipeline, op

    def test_query_kv_endpoint_uses_rank_min_and_survives_head_trim(self):
        for trim in (0, 256, 512):
            with self.subTest(trim=trim):
                ctrl, op = self._sync_query()
                self.assertEqual(op.query_pool_hit_pages[PoolName.KV], 25)
                self.assertEqual(op.query_storage_kv_end, 2624)
                ctrl.trim_prefetch_full_head(op, trim)
                self.assertEqual(op.start_page, 16 + trim // 64)
                self.assertEqual(op.query_storage_kv_end, 2624)

    def test_unverified_or_ticketed_query_has_no_checkpoint_endpoint(self):
        for args in (
            {"kv_pages": None, "peer_pages": None},
            {"kv_pages": None, "peer_pages": None, "assumed": True},
            {"kv_pages": 0, "peer_pages": 0},
            {"ticketed": True},
        ):
            with self.subTest(args=args):
                _, op = self._sync_query(**args)
                self.assertIsNone(op.query_storage_kv_end)

    def test_assumed_query_skips_backend_and_has_no_checkpoint_endpoint(self):
        ctrl = HybridCacheController.__new__(HybridCacheController)
        ctrl.page_size = 64
        ctrl.storage_page_group = 1
        ctrl.enable_diagnostic_metrics = False
        ctrl._kda_l3_stats_enabled = False
        ctrl.prefetch_hits_sync_groups = []
        ctrl._all_reduce = Mock()
        ctrl.storage_backend = Mock()
        op = PrefetchOperation(
            _REQ, list(range(2048)), assume_stored=True, start_page=16
        )
        self.assertFalse(op.is_pp_broadcast)
        _, hit = ctrl._storage_hit_query(op)
        self.assertEqual(hit, 2048)
        self.assertEqual(op.query_pool_hit_pages, {})
        ctrl.storage_backend.batch_exists.assert_not_called()
        ctrl.storage_backend.batch_exists_v2.assert_not_called()
        self.assertEqual(ctrl._sync_prefetch_hit_query(op, hit), hit)
        self.assertIsNone(op.query_storage_kv_end)

    def test_buffer_staging_keeps_original_endpoint_with_aux_only_tail(self):
        for trim in (0, 256, 512):
            with self.subTest(trim=trim):
                cache, pipeline, op = self._stage_buffer_result(trim_tokens=trim)
                held = pipeline.staged_prefetches[_REQ]
                self.assertEqual(held.matched_len + held.num_tokens, 1536)
                self.assertEqual(held.num_tokens, 512 - trim)
                self.assertEqual(len(held.aux_xfers), 1)
                hint = UnifiedRadixCache.pop_prefetch_storage_kv_end(cache, _REQ)
                self.assertEqual(hint, 2624)
                self.assertIsNone(
                    UnifiedRadixCache.pop_prefetch_storage_kv_end(cache, _REQ)
                )
                req, tree, match = self._make_req_for_match(
                    prompt_len=4000,
                    storage_kv_end_hint=hint,
                    prefix_len=1536,
                    host_hit_length=0,
                )
                with (
                    patch(
                        "sglang.srt.managers.schedule_batch.match_kv_cache",
                        return_value=match,
                    ),
                    patch(
                        "sglang.srt.managers.schedule_batch.mamba_checkpoint_grid",
                        return_value=512,
                    ),
                ):
                    req.init_next_round_input(tree)
                self.assertEqual(req.mamba_branching_seqlen, 2560)
                self.assertEqual(op.query_storage_kv_end, 2624)

    def test_buffer_drop_and_release_clear_unconsumed_endpoint(self):
        cache, pipeline, _ = self._stage_buffer_result(drop=True)
        self.assertNotIn(_REQ, pipeline.staged_prefetches)
        self.assertNotIn(_REQ, cache.prefetch_storage_kv_end_by_reqid)
        for cleanup in ("release", "refetch", "abandon"):
            with self.subTest(cleanup=cleanup):
                cache, pipeline, _ = self._stage_buffer_result()
                self.assertEqual(cache.prefetch_storage_kv_end_by_reqid[_REQ], 2624)
                if cleanup == "release":
                    pipeline.release_staged_hold(_REQ, reason="device_capacity")
                elif cleanup == "refetch":
                    pipeline._refetch_staged(pipeline.staged_prefetches[_REQ])
                    cache.storage_prefetch_retries.refetch.assert_called_once_with(
                        _REQ.rid, 1536
                    )
                else:
                    UnifiedRadixCache._abandon_attempt(cache, _REQ)
                self.assertNotIn(_REQ, cache.prefetch_storage_kv_end_by_reqid)
                self.assertNotIn(_REQ, pipeline.staged_prefetches)
                pipeline._free_staging_now.assert_called_once()

    def test_admission_deferral_preserves_hint_until_hold_is_dropped(self):
        # Match scheduler handoff order: _get_new_batch_prefill_raw pops the
        # hint onto req before adder.add_one_req can trigger deferral.
        cache, pipeline, _ = self._stage_buffer_result()
        req = SimpleNamespace(
            rid=_REQ.rid,
            cache_request_handle=_REQ,
            staged_prefetch_plan=object(),
            storage_kv_end_hint=UnifiedRadixCache.pop_prefetch_storage_kv_end(
                cache, _REQ
            ),
        )
        self.assertEqual(req.storage_kv_end_hint, 2624)
        self.assertNotIn(_REQ, cache.prefetch_storage_kv_end_by_reqid)
        pipeline.max_staged_admission_defers = 2
        pipeline.defer_staged_admission(req, "mamba")
        self.assertIn(_REQ, pipeline.staged_prefetches)
        self.assertEqual(req.storage_kv_end_hint, 2624)
        pipeline._free_staging_now.assert_not_called()
        pipeline.defer_staged_admission(req, "mamba")
        self.assertNotIn(_REQ, pipeline.staged_prefetches)
        self.assertNotIn(_REQ, cache.prefetch_storage_kv_end_by_reqid)
        self.assertIsNone(req.staged_prefetch_plan)
        self.assertIsNone(req.storage_kv_end_hint)

    def test_pop_prefetch_loaded_tokens_clears_storage_kv_end(self):
        """Callers that only consume pop_prefetch_loaded_tokens (such as
        decode HiCache restore) must not leak prefetch_storage_kv_end_by_reqid."""
        cache = self._run_handle_prefetch_result(
            page_size=64, start_page=16, kv_pages=25, completed_tokens=512
        )
        self.assertEqual(cache.prefetch_storage_kv_end_by_reqid[_REQ], (16 + 25) * 64)
        self.assertEqual(UnifiedRadixCache.pop_prefetch_loaded_tokens(cache, _REQ), 512)
        self.assertNotIn(_REQ, cache.prefetch_storage_kv_end_by_reqid)
        self.assertNotIn(_REQ, cache.prefetch_loaded_storage_start_by_reqid)

    def test_device_covered_release_does_not_erase_consumed_request_hint(self):
        cache, pipeline, _ = self._stage_buffer_result()
        req = SimpleNamespace(
            rid=_REQ.rid,
            cache_request_handle=_REQ,
            storage_kv_end_hint=UnifiedRadixCache.pop_prefetch_storage_kv_end(
                cache, _REQ
            ),
        )
        pipeline._resolve_device_covered(req)
        self.assertEqual(req.storage_kv_end_hint, 2624)
        self.assertNotIn(_REQ, cache.prefetch_storage_kv_end_by_reqid)
        self.assertNotIn(_REQ, pipeline.staged_prefetches)


def _dcp_real_gloo_worker(rank, port, scenario, results):
    import os
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch.distributed as dist

    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        HybridCacheController,
    )

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
    )
    try:
        group = dist.new_group([0, 1], backend="gloo")
        ctrl = object.__new__(HybridCacheController)
        ctrl.page_size = 4
        ctrl.mla_dcp_node_aggregate = SimpleNamespace(
            is_leader=(rank == 0), backup_group=group
        )
        if scenario == "count_mismatch":
            pages = ["h0"] if rank == 0 else ["h0", "h1"]
            host_indices = torch.arange(len(pages) * 4) + rank * 40
        else:
            pages = ["h0", "h1", "h2"]
            host_indices = torch.arange((8 if rank == 0 else 20) * 4, (11 if rank == 0 else 23) * 4)
        op = SimpleNamespace(
            hash_value=pages,
            host_indices=host_indices,
            start_page=0,
            dcp_node_page_starts=None,
        )
        module = "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller"
        with (
            patch(f"{module}.psutil.Process") as process,
            patch.object(HybridCacheController, "_node_out_of_step", False),
        ):
            status = ctrl._exchange_dcp_node_pages(group, op)
            # Verify the Gloo group remains usable for the trailing backup MIN fence.
            reduced = ctrl._min_reduce_int(
                group, 0 if op.dcp_node_page_starts is None else 12
            )
            sigquit_calls = process.return_value.parent.return_value.send_signal.call_count
        results.put(
            (
                rank,
                status.name,
                None
                if op.dcp_node_page_starts is None
                else op.dcp_node_page_starts.tolist(),
                reduced,
                sigquit_calls,
            )
        )
    finally:
        dist.destroy_process_group()


def _dcp_kda_backup_gloo_worker(rank: int, port: int, scenario: str, results) -> None:
    """Two real Gloo ranks with BOTH mla_dcp_node_aggregate and kda_node_aggregate
    enabled: rank 0 is DCP KV leader / KDA follower, rank 1 is DCP KV follower /
    KDA leader."""
    import torch.distributed as dist
    from sglang.srt.mem_cache.hicache_storage import PoolTransferResult
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        HybridCacheController,
    )

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
    )
    try:
        dcp_bg = dist.new_group([0, 1], backend="gloo")
        kda_bg = dist.new_group([0, 1], backend="gloo")
        ctrl = object.__new__(HybridCacheController)
        ctrl.page_size = 4
        ctrl.storage_page_group = 1
        ctrl.storage_config = SimpleNamespace(is_storage_writer=True)
        ctrl.mla_dcp_node_aggregate = SimpleNamespace(
            is_leader=(rank == 0), backup_group=dcp_bg
        )
        ctrl.kda_node_aggregate = SimpleNamespace(
            is_leader=(rank == 1), backup_group=kda_bg
        )
        ctrl._resolve_sidecar_nonkv_derived_pool_transfers = lambda op: None
        ctrl.mem_pool_host = SimpleNamespace(
            layout_lease=contextlib.nullcontext,
            entry_map={
                PoolName.INDEXER: SimpleNamespace(
                    host_pool=SimpleNamespace(host_buffer_read_only=False)
                ),
            },
        )
        ctrl._resolve_sidecar_kv_derived_pool_transfers = lambda op: None
        ctrl._resolve_sidecar_nonkv_derived_pool_transfers = lambda op: None
        ctrl.storage_backend = Mock()
        ctrl.storage_backend.batch_set_v2.return_value = {}
        ctrl.storage_backend.batch_io_node_aggregated_mamba.return_value = [True]
        kv_writes = []
        ctrl.page_set_func = lambda hashes, indices, extra_info=None: (
            kv_writes.append((list(hashes), extra_info.node_host_indices)) or True
        )
        ctrl.should_backup = lambda transfer: True

        def make_op(op_id: str):
            return SimpleNamespace(
                id=op_id,
                pool_transfers=[
                    PoolTransfer(
                        name=PoolName.MAMBA,
                        keys=["m0"],
                        host_indices=torch.tensor([3 + rank]),
                    )
                ],
                prefix_keys=None,
                hash_value=["h0", "h1"],
                host_indices=torch.arange((4 + rank * 10) * 4, (6 + rank * 10) * 4),
                start_page=0,
                completed_tokens=0,
                dcp_node_page_starts=None,
                pool_storage_result=PoolTransferResult.empty(),
            )

        module = "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller"
        op1 = make_op("op-fail")
        fail_this_rank = (
            (rank == 0 and scenario in ("rank0_init_trace", "rank0_should_backup"))
            or (rank == 1 and scenario == "rank1_should_backup")
        )
        init_side_effect = (
            RuntimeError("prep trace boom")
            if fail_this_rank and scenario == "rank0_init_trace"
            else None
        )
        if fail_this_rank and scenario in ("rank0_should_backup", "rank1_should_backup"):
            ctrl.should_backup = Mock(side_effect=RuntimeError("prep policy boom"))

        with (
            patch(f"{module}._init_op_trace", side_effect=init_side_effect),
            patch(f"{module}._finish_op_trace"),
        ):
            ctrl._page_backup_or_log(op1)

        mamba_calls_after_op1 = (
            ctrl.storage_backend.batch_io_node_aggregated_mamba.call_count
        )
        kv_calls_after_op1 = len(kv_writes)

        # Restore clean hooks and verify both Gloo groups remain synchronized on op2.
        ctrl.should_backup = lambda transfer: True
        op2 = make_op("op-ok")
        with (
            patch(f"{module}._init_op_trace"),
            patch(f"{module}._finish_op_trace"),
        ):
            ctrl._page_backup_or_log(op2)

        results.put(
            (
                rank,
                op1.completed_tokens,
                kv_calls_after_op1,
                mamba_calls_after_op1,
                op2.completed_tokens,
                len(kv_writes),
                ctrl.storage_backend.batch_io_node_aggregated_mamba.call_count,
                op2.pool_storage_result.extra_pool_hit_pages.get(
                    PoolName.MAMBA.value, 0
                ),
            )
        )
    finally:
        dist.destroy_process_group()


def _dcp_prefetch_gloo_worker(rank: int, port: int, scenario: str, results) -> None:
    """Two real Gloo ranks running prefetch across the 128-page batch boundary
    with Mamba sidecar through prefetch_io_aux_func's unconditional completion
    ACK and prefetch_sync_thread_func."""
    from array import array
    from queue import Queue
    import threading
    import torch.distributed as dist

    from sglang.srt.managers.cache_controller import PrefetchAck
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        HybridCacheController,
        PrefetchOperation,
    )
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    from sglang.srt.mem_cache.unified_radix_cache import (
        UnifiedRadixCache,
        _OngoingPrefetch,
    )

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
    )
    try:
        dcp_pg = dist.new_group([0, 1], backend="gloo")
        kda_pg = dist.new_group([0, 1], backend="gloo")
        sync_pg = dist.new_group([0, 1], backend="gloo")

        ctrl = object.__new__(HybridCacheController)
        ctrl.page_size = 4
        ctrl.storage_page_group = 1
        ctrl.storage_stop_event = threading.Event()
        ctrl.prefetch_sync_queue = Queue()
        ctrl.ack_prefetch_queue = Queue()
        ctrl.prefetch_completion_sync_groups = [sync_pg]
        ctrl._dcp_prefetch_halted = False
        ctrl.mla_dcp_node_aggregate = SimpleNamespace(
            is_leader=(rank == 0), prefetch_group=dcp_pg
        )
        ctrl.kda_node_aggregate = SimpleNamespace(
            is_leader=(rank == 1), prefetch_group=kda_pg
        )
        ctrl._resolve_sidecar_nonkv_derived_pool_transfers = lambda op: None
        ctrl.mem_pool_host = SimpleNamespace(
            layout_lease=contextlib.nullcontext,
            entry_map={
                PoolName.INDEXER: SimpleNamespace(
                    host_pool=SimpleNamespace(host_buffer_read_only=False)
                ),
            },
        )
        ctrl._resolve_sidecar_nonkv_derived_pool_transfers = lambda op: None
        ctrl.storage_backend = Mock()
        ctrl.storage_backend.batch_get_v2.return_value = {}
        ctrl.storage_backend.batch_io_node_aggregated_mamba.return_value = [True]
        ctrl.page_get_func = lambda op, hashes, indices, extra_info=None: len(hashes)

        def run_one_prefetch(op: PrefetchOperation) -> list[PrefetchAck]:
            try:
                ctrl._page_transfer(op)
            finally:
                ctrl.prefetch_sync_queue.put(
                    PrefetchAck(
                        rid=op.request_id, completed_req=True, operation=op
                    )
                )
            while not ctrl.prefetch_sync_queue.empty():
                ack = ctrl.prefetch_sync_queue.get_nowait()
                ctrl._reduce_prefetch_ack(ack)
                if ack.operation.dcp_node_aborted:
                    continue
                ctrl.ack_prefetch_queue.put(ack)
            published = []
            while not ctrl.ack_prefetch_queue.empty():
                published.append(ctrl.ack_prefetch_queue.get_nowait())
            return published

        def build_op(
            rid: str,
            num_pages: int,
            *,
            truncate_self: bool = False,
            none_self: bool = False,
        ):
            mamba_xfer = PoolTransfer(
                name=PoolName.MAMBA,
                keys=[f"h{num_pages - 1}"],
                host_indices=torch.tensor([2 + rank]),
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )
            op = PrefetchOperation(
                CacheRequestHandle(rid, 1),
                list(range(num_pages * 4)),
                pool_transfers=[mamba_xfer],
            )
            op.hash_value = [f"h{i}" for i in range(num_pages)]
            if none_self:
                op.host_indices = None
            elif truncate_self:
                op.host_indices = torch.arange(10)
            else:
                op.host_indices = torch.arange(
                    rank * 1000, rank * 1000 + num_pages * 4
                )
            return op, mamba_xfer

        module = "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller"
        with (
            patch(f"{module}._init_op_trace"),
            patch(f"{module}._finish_op_trace"),
            patch(f"{module}.psutil.Process") as process,
            patch.object(HybridCacheController, "_node_out_of_step", False),
        ):
            if scenario in (
                "count_mismatch_128_vs_129",
                "header_error_128_vs_129",
                "truncated_129_fails_closed",
            ):
                if scenario == "truncated_129_fails_closed":
                    num_pages = 129
                    op, mamba_xfer = build_op(
                        "req-truncated", num_pages, truncate_self=(rank == 0)
                    )
                else:
                    num_pages = 128 if rank == 0 else 129
                    op, mamba_xfer = build_op("req-mismatch", num_pages)
                orig_all_gather = dist.all_gather

                def fail_header_gather(out, tensor, group=None):
                    if group is dcp_pg:
                        raise RuntimeError("gloo header timeout")
                    return orig_all_gather(out, tensor, group=group)

                gather_ctx = (
                    patch("torch.distributed.all_gather", fail_header_gather)
                    if scenario == "header_error_128_vs_129"
                    else contextlib.nullcontext()
                )
                with gather_ctx:
                    published = run_one_prefetch(op)

                # Simulate scheduler-thread _abandon_attempt during shutdown and
                # verify neither shared KV pages nor Mamba slots are released.
                released = []
                cc = SimpleNamespace(
                    pp_prefetch_command_group=None,
                    terminate_prefetch=lambda o: (o.completed_tokens, None),
                    append_host_mem_release=lambda host_indices=None, extra_pools=None: released.append(
                        (
                            0 if host_indices is None else int(host_indices.numel()),
                            extra_pools,
                        )
                    ),
                    prefetch_tokens_occupied=num_pages * 4,
                )
                cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
                cache.host_memory_mode = "buffer_only"
                cache.cache_controller = cc
                cache.linker = None
                cache.buffer_pipeline = SimpleNamespace(
                    release_staged_hold=lambda req: False,
                    pop_prefix_ctx=lambda req: None,
                    release_anchor_lock=lambda req: None,
                )
                cache.pending_hit_allocs = OrderedDict()
                cache._storage_prefetch_wait = {}
                cache.prefetch_loaded_tokens_by_reqid = {}
                cache.prefetch_loaded_storage_start_by_reqid = {}
                cache.prefetch_storage_kv_end_by_reqid = {}
                cache.storage_prefetch_retries = Mock()
                cache._storage_prefetch_hit_remaining_by_reqid = {}
                cache.ongoing_prefetch = {
                    op.handle: _OngoingPrefetch(
                        0,
                        RadixKey(array("q", range(num_pages * 4))),
                        op.host_indices,
                        op,
                        None,
                        {ComponentType.MAMBA: [mamba_xfer]},
                    )
                }
                cache._abandon_attempt(op.handle)
                sigquits = (
                    process.return_value.parent.return_value.send_signal.call_count
                )
                results.put(
                    (
                        rank,
                        sigquits,
                        len(published),
                        op.dcp_node_aborted,
                        op.ack_releases_incomplete_host_indices,
                        op.pool_transfers_done,
                        op.skip_reason,
                        released,
                    )
                )
            else:
                # Coordinated skip on 129 pages (host_indices=None on rank 0:
                # 2 KV batches + Mamba), verify released slots remain page-aligned
                # on both ranks (0 vs 516), followed by a clean 129-page prefetch.
                op1, _ = build_op("req-skip", 129, none_self=(rank == 0))
                published1 = run_one_prefetch(op1)
                released_op1_slots = int(op1.host_indices[op1.completed_tokens :].numel())
                op2, _ = build_op("req-ok", 129, none_self=False)
                published2 = run_one_prefetch(op2)
                sigquits = (
                    process.return_value.parent.return_value.send_signal.call_count
                )
                results.put(
                    (
                        rank,
                        sigquits,
                        [
                            (
                                a.completed_tokens,
                                None
                                if a.pool_hits is None
                                else a.pool_hits.get(PoolName.MAMBA.value, 0),
                                a.completed_req,
                            )
                            for a in published1
                        ],
                        [
                            (
                                a.completed_tokens,
                                None
                                if a.pool_hits is None
                                else a.pool_hits.get(PoolName.MAMBA.value, 0),
                                a.completed_req,
                            )
                            for a in published2
                        ],
                        released_op1_slots,
                    )
                )
    finally:
        dist.destroy_process_group()


def _dcp_buffer_only_cancel_gloo_worker(rank: int, port: int, results) -> None:
    """Two real Gloo ranks running prefetch_io_aux_func and
    prefetch_sync_thread_func concurrently across back-to-back operations under
    buffer_only + MLA DCP node aggregation:
    1) op1 (129 pages, 2 batches) is abandoned after batch 1 reduces while rank 0
       (leader) is still blocked inside batch 2's Mooncake read; rank 1 (follower)
       must not enqueue completed_req (which frees batch 2's shared memfd pages)
       before rank 0's batch 2 read finishes.
    2) op2 (3 pages) and op3 (0 KV pages, MAMBA-only) are already queued on
       prefetch_buffer so prefetch_io_aux_func immediately dequeues them after
       op1's completed_req is put onto prefetch_sync_queue, proving
       prefetch_group never experiences cross-thread collective interleaving
       with prefetch_sync_thread_func."""
    from array import array
    from queue import Queue
    import threading
    import time
    import torch.distributed as dist

    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        HybridCacheController,
        PrefetchOperation,
    )
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_radix_cache import (
        UnifiedRadixCache,
        _OngoingPrefetch,
    )

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
    )
    try:
        dcp_pg = dist.new_group([0, 1], backend="gloo")
        sync_pg = dist.new_group([0, 1], backend="gloo")
        gate_pg = dist.new_group([0, 1], backend="gloo")

        ctrl = object.__new__(HybridCacheController)
        ctrl.host_memory_mode = "buffer_only"
        ctrl.page_size = 4
        ctrl.storage_page_group = 1
        ctrl.storage_stop_event = threading.Event()
        ctrl.prefetch_buffer = Queue()
        ctrl.prefetch_sync_queue = Queue()
        ctrl.ack_prefetch_queue = Queue()
        ctrl.host_mem_release_queue = Queue()
        ctrl.extra_host_mem_release_queues = {}
        ctrl.prefetch_completion_sync_groups = [sync_pg]
        ctrl._dcp_prefetch_halted = False
        ctrl.mla_dcp_node_aggregate = SimpleNamespace(
            is_leader=(rank == 0), prefetch_group=dcp_pg
        )
        ctrl.kda_node_aggregate = None
        ctrl._register_thread_trace_info = lambda *a, **kw: None
        ctrl._resolve_sidecar_nonkv_derived_pool_transfers = lambda op: None
        ctrl.mem_pool_host = SimpleNamespace(
            layout_lease=contextlib.nullcontext,
            page_size=4,
            entry_map={
                PoolName.INDEXER: SimpleNamespace(
                    is_primary_index_anchor=False,
                    host_pool=SimpleNamespace(page_size=4, host_buffer_read_only=True),
                ),
            },
        )
        ctrl.storage_backend = Mock()
        ctrl.storage_backend.batch_get_v2.return_value = {}

        batch2_entered = threading.Event()
        allow_batch2_exit = threading.Event()
        op1_calls = 0

        def leader_page_get(op, hashes, indices, extra_info=None):
            nonlocal op1_calls
            if op.request_id == "req-cancel":
                op1_calls += 1
                if op1_calls == 2:
                    batch2_entered.set()
                    assert allow_batch2_exit.wait(timeout=5)
                    # Simulate Mooncake returning short after cancellation/timeout.
                    return 0
            return len(hashes)

        ctrl.page_get_func = (
            leader_page_get if rank == 0 else ctrl._page_get_shared_by_leader
        )

        num_pages1 = 129
        op1 = PrefetchOperation(
            CacheRequestHandle("req-cancel", 1),
            list(range(num_pages1 * 4)),
            # Bundled INDEXER is KV-derived (indices_from_pool=PoolName.KV), so
            # real HybridCacheController.append_host_mem_release ignores it and
            # releases only KV host pages into host_mem_release_queue.
            pool_transfers=[
                PoolTransfer(
                    name=PoolName.INDEXER,
                    indices_from_pool=PoolName.KV,
                ),
            ],
        )
        op1.hash_value = [f"h{i}" for i in range(num_pages1)]
        op1.host_indices = torch.arange(rank * 1000, rank * 1000 + num_pages1 * 4)

        num_pages2 = 3
        op2 = PrefetchOperation(
            CacheRequestHandle("req-follow", 1),
            list(range(num_pages2 * 4)),
            pool_transfers=None,
        )
        op2.hash_value = [f"g{i}" for i in range(num_pages2)]
        op2.host_indices = torch.arange(
            2000 + rank * 100, 2000 + rank * 100 + num_pages2 * 4
        )

        # 0-KV-page op (e.g. FULL head trimmed on device; pool_transfers=None so
        # _check_hybrid_prefetch_result skips sidecar key checks).
        op3 = PrefetchOperation(
            CacheRequestHandle("req-zero-kv", 1),
            [],
            pool_transfers=None,
        )
        op3.hash_value = []
        op3.host_indices = torch.empty(0, dtype=torch.int64)

        ctrl.terminate_prefetch = lambda o: (
            o.mark_terminate(),
            (o.completed_tokens, None),
        )[1]
        ctrl.pp_prefetch_command_group = None
        ctrl.prefetch_tokens_occupied = (num_pages1 + num_pages2) * 4
        ctrl.prefetch_hit_queue = Queue()
        ctrl.ack_backup_queue = Queue()

        staged_calls = []
        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.tree_core = SimpleNamespace(page_size=4)
        cache.host_memory_mode = "buffer_only"
        cache.enable_storage_metrics = False
        cache.cache_controller = ctrl
        cache.linker = None
        cache.buffer_pipeline = SimpleNamespace(
            release_staged_hold=lambda req: False,
            pop_prefix_ctx=lambda req: None,
            release_anchor_lock=lambda req: None,
            stage_completed_prefetch=lambda req, tokens, hashes: (
                staged_calls.append((req.rid, tokens, list(hashes))),
                cache.ongoing_prefetch.pop(req, None),
                True,
            )[-1],
        )
        cache.pending_hit_allocs = OrderedDict()
        cache._inflight_prefetch_io_ops = {op1.id, op2.id, op3.id}
        cache._storage_prefetch_wait = {}
        cache._check_hybrid_prefetch_result = lambda *a, **kw: True
        cache.prefetch_loaded_tokens_by_reqid = {}
        cache.prefetch_loaded_storage_start_by_reqid = {}
        cache.prefetch_storage_kv_end_by_reqid = {}
        cache.storage_prefetch_retries = Mock()
        cache._storage_prefetch_hit_remaining_by_reqid = {}
        cache.ongoing_prefetch = {
            op1.handle: _OngoingPrefetch(
                0,
                RadixKey(array("q", range(num_pages1 * 4))),
                op1.host_indices,
                op1,
                None,
                {},
            ),
            op2.handle: _OngoingPrefetch(
                0,
                RadixKey(array("q", range(num_pages2 * 4))),
                op2.host_indices,
                op2,
                None,
                {},
            ),
            op3.handle: _OngoingPrefetch(
                0,
                RadixKey(array("q", [])),
                op3.host_indices,
                op3,
                None,
                {},
            ),
        }

        # Queue all three ops back-to-back before starting the IO and sync threads.
        ctrl.prefetch_buffer.put(op1)
        ctrl.prefetch_buffer.put(op2)
        ctrl.prefetch_buffer.put(op3)

        sync_thread = threading.Thread(
            target=ctrl.prefetch_sync_thread_func, daemon=True
        )
        io_thread = threading.Thread(target=ctrl.prefetch_io_aux_func, daemon=True)
        sync_thread.start()
        io_thread.start()

        try:
            # Wait for op1 batch 1's reduced progress ACK (512 tokens) on both ranks.
            deadline = time.monotonic() + 5
            while ctrl.ack_prefetch_queue.qsize() < 1:
                assert time.monotonic() < deadline
                time.sleep(0.005)
            cache._drain_storage_control_queues_impl(
                n_storage_hit=0,
                n_ack_prefetch=1,
                n_backup=0,
                n_release=0,
                extra_release_counts={},
                log_metrics=False,
            )
            assert op1.completed_tokens == 512

            # Ensure rank 0 is parked inside op1 batch 2's Mooncake read before abandon.
            if rank == 0:
                assert batch2_entered.wait(timeout=5)
            dist.barrier(group=gate_pg)

            # Abandon op1 while leader batch 2 IO is active; real
            # append_host_mem_release splits 512 slots into 128 KV pages.
            cache._abandon_attempt(op1.handle)
            abandon_release_pages = ctrl.host_mem_release_queue.qsize()
            abandon_release_slots = sum(
                int(p.numel()) for p in list(ctrl.host_mem_release_queue.queue)
            )

            # Follower's IO thread is held at the post-prefetch fence in
            # _page_transfer_with_stable_layout, so neither completed_req for op1
            # nor any ACK for op2 can appear yet.
            time.sleep(0.05)
            ack_before_leader_done = any(
                getattr(item, "completed_req", False)
                or item.rid != "req-cancel"
                for item in list(ctrl.ack_prefetch_queue.queue)
            )
            dist.barrier(group=gate_pg)

            if rank == 0:
                allow_batch2_exit.set()

            # Expected remaining ACKs:
            # - op1: batch 2 progress ACK + sidecar pool_hits ACK + completed_req ACK (3)
            # - op2: batch 1 progress ACK (12 tokens) + completed_req ACK (2)
            # - op3: completed_req ACK (1, 0 KV batches and no non-KV sidecar)
            expected_acks = 6
            deadline = time.monotonic() + 5
            while ctrl.ack_prefetch_queue.qsize() < expected_acks:
                assert time.monotonic() < deadline
                time.sleep(0.005)
            cache._drain_storage_control_queues_impl(
                n_storage_hit=0,
                n_ack_prefetch=expected_acks,
                n_backup=0,
                n_release=0,
                extra_release_counts={},
                log_metrics=False,
            )

            total_release_pages = ctrl.host_mem_release_queue.qsize()
            total_release_slots = sum(
                int(p.numel()) for p in list(ctrl.host_mem_release_queue.queue)
            )
            results.put(
                (
                    rank,
                    ack_before_leader_done,
                    (abandon_release_pages, abandon_release_slots),
                    (
                        total_release_pages - abandon_release_pages,
                        total_release_slots - abandon_release_slots,
                    ),
                    staged_calls,
                    op1.dcp_node_aborted or op2.dcp_node_aborted or op3.dcp_node_aborted,
                )
            )
        finally:
            ctrl.storage_stop_event.set()
            ctrl.prefetch_buffer.put(None)
            ctrl.prefetch_sync_queue.put(None)
            io_thread.join(timeout=5)
            sync_thread.join(timeout=5)
    finally:
        dist.destroy_process_group()


def _dcp_buffer_only_mamba_short_read_gloo_worker(
    rank: int, port: int, scenario: str, results
) -> None:
    """Two real Gloo ranks under buffer_only + MLA DCP + KDA node aggregation +
    bundled INDEXER testing:
    - leader short read on the last KV object (15/16 pages),
    - best_effort early retirement while the leader is still reading,
    - head-trimmed short read (trim_prefetch_full_head + 11/12 pages).
    Verifies Mamba's trailing placeholder key is resolved before prefetch_buffer
    enqueue on every rank, both ranks heal StorageExistenceCache identically,
    and the next backup queues and executes identical op sequences without SIGQUIT."""
    from array import array
    from queue import Queue
    import threading
    import torch.distributed as dist

    from sglang.srt.mem_cache.buffer_mode.pipeline import BufferModePipeline
    from sglang.srt.mem_cache.buffer_mode.storage_existence_cache import (
        StorageExistenceCache,
    )
    from sglang.srt.mem_cache.hicache_storage import PoolTransferResult
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        HybridCacheController,
        PrefetchOperation,
    )
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_radix_cache import (
        UnifiedRadixCache,
        _OngoingPrefetch,
    )

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
    )
    try:
        dcp_prefetch_pg = dist.new_group([0, 1], backend="gloo")
        dcp_backup_pg = dist.new_group([0, 1], backend="gloo")
        kda_prefetch_pg = dist.new_group([0, 1], backend="gloo")
        kda_backup_pg = dist.new_group([0, 1], backend="gloo")
        sync_pg = dist.new_group([0, 1], backend="gloo")
        gate_pg = dist.new_group([0, 1], backend="gloo")

        page_size = 4
        total_pages = 16
        all_hashes = [f"h{i}" for i in range(total_pages)]

        ctrl = object.__new__(HybridCacheController)
        ctrl.host_memory_mode = "buffer_only"
        ctrl.page_size = page_size
        ctrl.storage_page_group = 1
        ctrl.storage_config = SimpleNamespace(is_storage_writer=True)
        ctrl.prefetch_buffer = Queue()
        ctrl.prefetch_sync_queue = Queue()
        ctrl.ack_prefetch_queue = Queue()
        ctrl.prefetch_hit_queue = Queue()
        ctrl.ack_backup_queue = Queue()
        ctrl.host_mem_release_queue = Queue()
        ctrl.extra_host_mem_release_queues = {}
        ctrl.prefetch_tokens_occupied = 0
        ctrl.prefetch_completion_sync_groups = [sync_pg]
        ctrl._dcp_prefetch_halted = False
        ctrl.mla_dcp_node_aggregate = SimpleNamespace(
            is_leader=(rank == 0),
            prefetch_group=dcp_prefetch_pg,
            backup_group=dcp_backup_pg,
        )
        ctrl.kda_node_aggregate = SimpleNamespace(
            is_leader=(rank == 1),
            prefetch_group=kda_prefetch_pg,
            backup_group=kda_backup_pg,
        )
        ctrl._resolve_sidecar_nonkv_derived_pool_transfers = lambda op: None
        ctrl.mem_pool_host = SimpleNamespace(
            layout_lease=contextlib.nullcontext,
            page_size=page_size,
            anchor_entry=SimpleNamespace(
                host_pool=SimpleNamespace(
                    shared_allocation_domain=None,
                    size_per_token=1,
                    host_buffer_read_only=False,
                )
            ),
            entry_map={
                PoolName.INDEXER: SimpleNamespace(
                    is_primary_index_anchor=False,
                    host_pool=SimpleNamespace(
                        page_size=page_size, host_buffer_read_only=False
                    ),
                ),
                PoolName.MAMBA: SimpleNamespace(
                    is_primary_index_anchor=False,
                    host_pool=SimpleNamespace(
                        page_size=1,
                        logical_page_size=1,
                        host_buffer_read_only=False,
                    ),
                ),
            },
        )
        ctrl.storage_backend = Mock()
        ctrl.storage_backend.batch_get_v2.return_value = {}
        ctrl.storage_backend.batch_set_v2.return_value = {}
        ctrl.storage_backend.batch_io_node_aggregated_mamba.return_value = [True]
        ctrl.should_backup = lambda transfer: True
        ctrl._page_backup_kv_with_trace = Mock(
            side_effect=lambda op: setattr(
                op, "completed_tokens", len(op.hash_value) * page_size
            )
        )

        # Build UnifiedRadixCache + real BufferModePipeline + StorageExistenceCache.
        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.tree_core = SimpleNamespace(page_size=page_size)
        cache.components = {}
        cache.host_memory_mode = "buffer_only"
        cache.enable_storage_metrics = False
        cache.enable_diagnostic_metrics = False
        cache.storage_metrics_collector = None
        cache.cache_controller = ctrl
        cache.linker = None
        cache._inflight_prefetch_io_ops = set()
        cache.pending_hit_allocs = OrderedDict()
        cache._storage_prefetch_wait = {}
        cache.prefetch_loaded_tokens_by_reqid = {}
        cache.prefetch_loaded_storage_start_by_reqid = {}
        cache.prefetch_storage_kv_end_by_reqid = {}
        cache.storage_prefetch_retries = Mock()
        cache._storage_prefetch_hit_remaining_by_reqid = {}
        cache._resolve_storage_prefetch_tokens = lambda *a, **kw: None
        cache._finish_storage_prefetch = lambda *a, **kw: None
        cache.storage_existence_cache = StorageExistenceCache()
        cache.storage_existence_cache.pool(PoolName.KV).add(all_hashes)
        cache.storage_existence_cache.pool(PoolName.MAMBA).add([all_hashes[-1]])

        pipeline = BufferModePipeline.__new__(BufferModePipeline)
        pipeline._cache = cache
        pipeline._swa_component = None
        pipeline._auxiliary_swa_component = None
        pipeline.reset()
        cache.buffer_pipeline = pipeline

        mamba_xfer = PoolTransfer(
            name=PoolName.MAMBA,
            keys=["__placeholder__"],
            host_indices=torch.tensor([2 + rank]),
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        indexer_xfer = PoolTransfer(
            name=PoolName.INDEXER,
            indices_from_pool=PoolName.KV,
        )
        op = PrefetchOperation(
            CacheRequestHandle(f"req-{scenario}", 1),
            list(range(total_pages * page_size)),
            pool_transfers=[indexer_xfer, mamba_xfer],
        )
        op.hash_value = list(all_hashes)
        op.storage_hit_count = total_pages * page_size
        if scenario == "head_trimmed_short_read":
            ctrl.trim_prefetch_full_head(op, 4 * page_size)
        alloc_pages = len(op.hash_value)
        alloc_len = alloc_pages * page_size
        host_indices = torch.arange(
            rank * 1000, rank * 1000 + alloc_len, dtype=torch.int64
        )
        info = _OngoingPrefetch(
            0,
            RadixKey(array("q", range(alloc_len))),
            None,
            op,
            None,
            {ComponentType.MAMBA: [mamba_xfer]},
        )
        cache.ongoing_prefetch = {op.handle: info}

        # Even a short read must invalidate the original sidecar endpoint.
        cache._queue_prefetch(
            op,
            info,
            hit_tokens=alloc_len,
            host_indices=host_indices,
            alloc_len=alloc_len,
        )
        keys_before_io = list(mamba_xfer.keys)
        queued_op = ctrl.prefetch_buffer.get_nowait()
        assert queued_op is op

        # Configure leader KV read behavior for each scenario.
        def leader_page_get(operation, hashes, indices, extra_info=None):
            if scenario == "early_retire":
                # Simulate best_effort retirement firing while leader is reading.
                operation.mark_terminate()
                return len(hashes)
            # Leader short read: missing the last KV object.
            return len(hashes) - 1

        ctrl.page_get_func = (
            leader_page_get if rank == 0 else ctrl._page_get_shared_by_leader
        )

        module = "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller"
        with (
            patch(f"{module}._init_op_trace"),
            patch(f"{module}._finish_op_trace"),
            patch(f"{module}.psutil.Process") as process,
            patch.object(HybridCacheController, "_node_out_of_step", False),
        ):
            try:
                ctrl._page_transfer(op)
            finally:
                ctrl.prefetch_sync_queue.put(
                    PrefetchAck(
                        rid=op.request_id, completed_req=True, operation=op
                    )
                )
            while not ctrl.prefetch_sync_queue.empty():
                ack = ctrl.prefetch_sync_queue.get_nowait()
                ctrl._reduce_prefetch_ack(ack)
                ctrl.ack_prefetch_queue.put(ack)
            n_acks = ctrl.ack_prefetch_queue.qsize()
            cache._drain_storage_control_queues_impl(
                n_storage_hit=0,
                n_ack_prefetch=n_acks,
                n_backup=0,
                n_release=0,
                extra_release_counts={},
                log_metrics=False,
            )

            mamba_still_believed = cache.storage_existence_cache.pool(
                PoolName.MAMBA
            ).contains(all_hashes[-1])
            # Recompute + next backup planning: both ranks check the belief cache
            # to decide which ops to submit (KV 16 pages + Mamba-only if not believed).
            backup_ops = [
                SimpleNamespace(
                    id="backup-kv",
                    pool_transfers=[
                        PoolTransfer(
                            name=PoolName.INDEXER,
                            indices_from_pool=PoolName.KV,
                        )
                    ],
                    prefix_keys=None,
                    hash_value=list(all_hashes),
                    host_indices=torch.arange(
                        rank * 2000, rank * 2000 + total_pages * page_size
                    ),
                    start_page=0,
                    completed_tokens=0,
                    dcp_node_page_starts=None,
                    pool_storage_result=PoolTransferResult.empty(),
                )
            ]
            if not mamba_still_believed:
                backup_ops.append(
                    SimpleNamespace(
                        id="backup-mamba",
                        pool_transfers=[
                            PoolTransfer(
                                name=PoolName.MAMBA,
                                keys=[all_hashes[-1]],
                                host_indices=torch.tensor([4 + rank]),
                            )
                        ],
                        prefix_keys=None,
                        hash_value=[],
                        host_indices=torch.empty(0, dtype=torch.int64),
                        start_page=0,
                        completed_tokens=0,
                        dcp_node_page_starts=None,
                        pool_storage_result=PoolTransferResult.empty(),
                    )
                )
            backup_seq = [len(b.hash_value) for b in backup_ops]
            dist.barrier(group=gate_pg)
            for b_op in backup_ops:
                ctrl._page_backup_with_stable_layout(b_op)
            sigquits = process.return_value.parent.return_value.send_signal.call_count
            results.put(
                (
                    rank,
                    keys_before_io,
                    list(mamba_xfer.keys),
                    mamba_still_believed,
                    backup_seq,
                    [b.completed_tokens for b in backup_ops],
                    sigquits,
                )
            )
    finally:
        dist.destroy_process_group()


def _dcp_buffer_only_cancel_deferred_flush_gloo_worker(
    rank: int, port: int, results
) -> None:
    """Two real Gloo ranks reproducing the cancel + deferred flush race:
    1) Queue prefetches A and B via UnifiedRadixCache._queue_prefetch.
    2) Cancel both A and B while rank 0 is still inside A's Mooncake read,
       clearing ongoing_prefetch on both ranks.
    3) Hold rank 1 between A's exit fence and its loop check while rank 0
       enters B's _exchange_dcp_node_pages header collective.
    4) Verify buffer_pipeline.is_idle() and Scheduler.is_fully_idle() stay
       False until BOTH A and B drain their final completed_req ACKs, and
       that stopping storage threads afterward exits cleanly with 0 SIGQUITs."""
    from array import array
    from queue import Queue
    import threading
    import time
    import torch.distributed as dist

    try:
        from sglang.srt.managers.scheduler import Scheduler
    except ModuleNotFoundError:
        Scheduler = None
    from sglang.srt.mem_cache.buffer_mode.pipeline import BufferModePipeline
    from sglang.srt.mem_cache.buffer_mode.storage_existence_cache import (
        StorageExistenceCache,
    )
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        HybridCacheController,
        PrefetchOperation,
    )
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.storage_prefetch import StoragePrefetchRetries
    from sglang.srt.mem_cache.unified_radix_cache import (
        UnifiedRadixCache,
        _OngoingPrefetch,
    )

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
    )
    try:
        dcp_pg = dist.new_group([0, 1], backend="gloo")
        sync_pg = dist.new_group([0, 1], backend="gloo")
        gate_pg = dist.new_group([0, 1], backend="gloo")

        page_size = 4
        ctrl = object.__new__(HybridCacheController)
        ctrl.host_memory_mode = "buffer_only"
        ctrl.page_size = page_size
        ctrl.storage_page_group = 1
        ctrl.storage_stop_event = threading.Event()
        ctrl.prefetch_buffer = Queue()
        ctrl.prefetch_sync_queue = Queue()
        ctrl.ack_prefetch_queue = Queue()
        ctrl.prefetch_hit_queue = Queue()
        ctrl.ack_backup_queue = Queue()
        ctrl.host_mem_release_queue = Queue()
        ctrl.extra_host_mem_release_queues = {}
        ctrl.prefetch_tokens_occupied = 0
        ctrl.pp_prefetch_command_group = None
        ctrl.prefetch_completion_sync_groups = [sync_pg]
        ctrl._dcp_prefetch_halted = False
        ctrl.mla_dcp_node_aggregate = SimpleNamespace(
            is_leader=(rank == 0), prefetch_group=dcp_pg
        )
        ctrl.kda_node_aggregate = None
        ctrl._register_thread_trace_info = lambda *a, **kw: None
        ctrl._resolve_sidecar_nonkv_derived_pool_transfers = lambda op: None
        ctrl.terminate_prefetch = lambda o: (
            o.mark_terminate(),
            (o.completed_tokens, None),
        )[1]
        ctrl.mem_pool_host = SimpleNamespace(
            layout_lease=contextlib.nullcontext,
            page_size=page_size,
            anchor_entry=SimpleNamespace(
                host_pool=SimpleNamespace(
                    shared_allocation_domain=None,
                    size_per_token=1,
                    host_buffer_read_only=False,
                )
            ),
            entry_map={},
        )
        ctrl.storage_backend = Mock()
        ctrl.storage_backend.batch_get_v2.return_value = {}

        a_in_read = threading.Event()
        allow_a_exit = threading.Event()
        rank0_entered_b_header = threading.Event()
        rank1_paused_after_a = threading.Event()
        allow_rank1_enter_b = threading.Event()

        def leader_page_get(operation, hashes, indices, extra_info=None):
            if operation.request_id == "req-A":
                a_in_read.set()
                assert allow_a_exit.wait(timeout=5)
                return 0
            return len(hashes)

        ctrl.page_get_func = (
            leader_page_get if rank == 0 else ctrl._page_get_shared_by_leader
        )

        orig_exchange = ctrl._exchange_dcp_node_pages
        orig_transfer_stable = ctrl._page_transfer_with_stable_layout

        def tracked_exchange(group, operation):
            if rank == 0 and operation.request_id == "req-B":
                rank0_entered_b_header.set()
            return orig_exchange(group, operation)

        def tracked_transfer_stable(operation):
            try:
                return orig_transfer_stable(operation)
            finally:
                if rank == 1 and operation.request_id == "req-A":
                    # Pause rank 1 right after A's post-prefetch exit fence
                    # and before returning to prefetch_io_aux_func's loop check.
                    rank1_paused_after_a.set()
                    assert allow_rank1_enter_b.wait(timeout=5)

        ctrl._exchange_dcp_node_pages = tracked_exchange
        ctrl._page_transfer_with_stable_layout = tracked_transfer_stable

        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.tree_core = SimpleNamespace(page_size=page_size)
        cache.host_memory_mode = "buffer_only"
        cache.enable_storage = True
        cache.enable_storage_metrics = False
        cache.cache_controller = ctrl
        cache.linker = None
        cache.ongoing_write_through = {}
        cache.ongoing_load_back = {}
        cache.ongoing_backup = {}
        cache.ongoing_prefetch = {}
        cache._inflight_prefetch_io_ops = set()
        cache.pending_hit_allocs = OrderedDict()
        cache._storage_prefetch_wait = {}
        cache.prefetch_loaded_tokens_by_reqid = {}
        cache.prefetch_loaded_storage_start_by_reqid = {}
        cache.prefetch_storage_kv_end_by_reqid = {}
        cache.storage_prefetch_retries = Mock()
        cache._storage_prefetch_hit_remaining_by_reqid = {}
        cache._resolve_storage_prefetch_tokens = lambda *a, **kw: None

        pipeline = BufferModePipeline.__new__(BufferModePipeline)
        pipeline._cache = cache
        pipeline._swa_component = None
        pipeline._auxiliary_swa_component = None
        pipeline.reset()
        cache.buffer_pipeline = pipeline

        # Minimal Scheduler stub to exercise real Scheduler.is_fully_idle().
        sched = SimpleNamespace(
            waiting_queue=[],
            running_batch=SimpleNamespace(is_empty=lambda: True),
            dllm_manager=SimpleNamespace(any_staging_reqs=lambda: False),
            cur_batch=None,
            last_batch=None,
            enable_overlap=False,
            result_queue=[],
            _pp_microbatches_drained=lambda: True,
            request_lists=lambda: {},
            disaggregation_mode=None,
            disagg_prefill_bootstrap_queue=[],
            disagg_prefill_inflight_queue=[],
            disagg_decode_prealloc_queue=SimpleNamespace(queue=[]),
            disagg_decode_transfer_queue=None,
            request_receiver=SimpleNamespace(has_pending=lambda: False),
            uocr_runtime=None,
            decode_offload_manager=None,
            enable_hierarchical_cache=True,
            enable_lmcache=False,
            tree_cache=cache,
        )

        def check_fully_idle() -> bool:
            if Scheduler is None:
                return (
                    len(cache.ongoing_prefetch) == 0
                    and not cache._inflight_prefetch_io_ops
                    and pipeline.is_idle()
                )
            with patch(
                "sglang.srt.managers.scheduler.get_memory",
                return_value=SimpleNamespace(hicache_host_memory_mode="buffer_only"),
            ):
                return Scheduler.is_fully_idle(sched)

        def queue_op(rid: str, base_slot: int) -> PrefetchOperation:
            op = PrefetchOperation(
                CacheRequestHandle(rid, 1),
                list(range(2 * page_size)),
                pool_transfers=None,
            )
            op.hash_value = [f"{rid}-p0", f"{rid}-p1"]
            indices = torch.arange(
                base_slot, base_slot + 2 * page_size, dtype=torch.int64
            )
            info = _OngoingPrefetch(
                0,
                RadixKey(array("q", range(2 * page_size))),
                None,
                op,
                None,
                {},
            )
            cache.ongoing_prefetch[op.handle] = info
            cache._queue_prefetch(
                op,
                info,
                hit_tokens=2 * page_size,
                host_indices=indices,
                alloc_len=2 * page_size,
            )
            return op

        op_a = queue_op("req-A", rank * 1000)
        op_b = queue_op("req-B", 2000 + rank * 1000)

        io_thread = threading.Thread(target=ctrl.prefetch_io_aux_func, daemon=True)
        sync_thread = threading.Thread(
            target=ctrl.prefetch_sync_thread_func, daemon=True
        )
        module = "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller"
        with (
            patch(f"{module}._init_op_trace"),
            patch(f"{module}._finish_op_trace"),
            patch(f"{module}.psutil.Process") as process,
            patch.object(HybridCacheController, "_node_out_of_step", False),
        ):
            sync_thread.start()
            io_thread.start()
            try:
                if rank == 0:
                    assert a_in_read.wait(timeout=5)
                dist.barrier(group=gate_pg)

                # Cancel BOTH A and B while A is still reading on rank 0.
                cache._abandon_attempt(op_a.handle)
                cache._abandon_attempt(op_b.handle)
                assert len(cache.ongoing_prefetch) == 0
                idle_after_cancel = (pipeline.is_idle(), check_fully_idle())

                if rank == 0:
                    allow_a_exit.set()
                    assert rank0_entered_b_header.wait(timeout=5)
                else:
                    assert rank1_paused_after_a.wait(timeout=5)

                # Rank 0 is now inside B's header collective while rank 1 is
                # paused between A's exit fence and its loop check. Deferred
                # flush must still see non-idle on both ranks!
                dist.barrier(group=gate_pg)
                idle_during_race_window = (pipeline.is_idle(), check_fully_idle())

                if rank == 1:
                    allow_rank1_enter_b.set()

                # Wait for all ACKs from A (batch + completed_req = 2) and
                # B (batch + completed_req = 2) -> 4 ACKs total.
                deadline = time.monotonic() + 5
                while ctrl.ack_prefetch_queue.qsize() < 2:
                    assert time.monotonic() < deadline
                    time.sleep(0.005)
                cache._drain_storage_control_queues_impl(
                    n_storage_hit=0,
                    n_ack_prefetch=2,
                    n_backup=0,
                    n_release=0,
                    extra_release_counts={},
                    log_metrics=False,
                )
                # After draining A's completed_req ACK only, B is still in flight.
                idle_after_a_ack = (pipeline.is_idle(), check_fully_idle())

                deadline = time.monotonic() + 5
                while ctrl.ack_prefetch_queue.qsize() < 2:
                    assert time.monotonic() < deadline
                    time.sleep(0.005)
                cache._drain_storage_control_queues_impl(
                    n_storage_hit=0,
                    n_ack_prefetch=2,
                    n_backup=0,
                    n_release=0,
                    extra_release_counts={},
                    log_metrics=False,
                )
                idle_after_all_acks = (pipeline.is_idle(), check_fully_idle())
                dist.barrier(group=gate_pg)
            finally:
                # Deferred flush now stops storage threads safely.
                ctrl.storage_stop_event.set()
                ctrl.prefetch_buffer.put(None)
                ctrl.prefetch_sync_queue.put(None)
                io_thread.join(timeout=5)
                sync_thread.join(timeout=5)

            sigquits = process.return_value.parent.return_value.send_signal.call_count
            results.put(
                (
                    rank,
                    idle_after_cancel,
                    idle_during_race_window,
                    idle_after_a_ack,
                    idle_after_all_acks,
                    io_thread.is_alive(),
                    sync_thread.is_alive(),
                    sigquits,
                )
            )
    finally:
        dist.destroy_process_group()


def _dcp_buffer_only_paused_flush_gloo_worker(rank: int, port: int, results) -> None:
    """Two real Gloo ranks reproducing cancel + pause + flush_cache across
    (in_place, retract) x (overlap=False, True) x (aggregate=True, False)
    for both immediate (timeout_s=0) and deferred (timeout_s>0) flushes:
    1) Queue prefetches A and B in buffer_only mode and cancel both while A is
       reading, leaving 2 IDs in _inflight_prefetch_io_ops.
    2) Plant a parked hit and a prefetch_hit_queue entry, then pause before
       draining the final ACKs.
    3) While A is still reading, verify immediate flush returns False, deferred
       flush stays pending, and paused ticks do NOT admit new prefetches.
    4) Once both completed_req ACKs are queued, verify paused lockstep draining
       clears _inflight_prefetch_io_ops without admitting new prefetches and
       lets BOTH immediate and deferred flushes succeed without a resume."""
    from array import array
    from collections import deque
    from queue import Queue
    import threading
    import time
    import torch.distributed as dist

    from sglang.srt.managers.io_struct import (
        FlushCacheReqInput,
        FlushCacheReqOutput,
        PauseGenerationReqInput,
    )
    from sglang.srt.managers.scheduler_components.request_list import (
        IndexedReqList,
        KeyedReqList,
        ListKind,
    )
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.scheduler_components.flush_wrapper import (
        SchedulerFlushWrapper,
    )
    from sglang.srt.mem_cache.buffer_mode.pipeline import BufferModePipeline
    from sglang.srt.mem_cache.buffer_mode.storage_existence_cache import (
        StorageExistenceCache,
    )
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        HybridCacheController,
        PrefetchOperation,
    )
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.storage_prefetch import StoragePrefetchRetries
    from sglang.srt.mem_cache.unified_radix_cache import (
        UnifiedRadixCache,
        _OngoingPrefetch,
    )
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.server_args import ServerArgs

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
    )
    try:
        tp_pg = dist.new_group([0, 1], backend="gloo")
        dcp_pg = dist.new_group([0, 1], backend="gloo")
        sync_pg = dist.new_group([0, 1], backend="gloo")
        gate_pg = dist.new_group([0, 1], backend="gloo")

        scenarios = [
            # (pause_mode, enable_overlap, aggregate, flush_kind)
            ("in_place", False, True, "immediate"),
            ("in_place", True, True, "deferred"),
            ("retract", False, True, "deferred"),
            ("retract", True, False, "immediate"),
            ("retract", True, False, "deferred"),
        ]

        publish(
            ServerArgs(model_path="dummy", hicache_host_memory_mode="buffer_only"),
            role="test",
        )
        try:
            scenario_outcomes = []
            for pause_mode, enable_overlap, aggregate, flush_kind in scenarios:
                page_size = 4
                ctrl = object.__new__(HybridCacheController)
                ctrl.host_memory_mode = "buffer_only"
                ctrl.page_size = page_size
                ctrl.storage_page_group = 1
                ctrl.storage_stop_event = threading.Event()
                ctrl.prefetch_buffer = Queue()
                ctrl.prefetch_sync_queue = Queue()
                ctrl.write_queue = []
                ctrl.ack_write_queue = []
                ctrl.ack_load_queue = []
                ctrl.ack_prefetch_queue = Queue()
                ctrl.prefetch_hit_queue = Queue()
                ctrl.ack_backup_queue = Queue()
                ctrl.host_mem_release_queue = Queue()
                ctrl.extra_host_mem_release_queues = {}
                ctrl.prefetch_tokens_occupied = 0
                ctrl.pp_prefetch_command_group = None
                ctrl.prefetch_completion_sync_groups = [sync_pg]
                ctrl._dcp_prefetch_halted = False
                ctrl.mla_dcp_node_aggregate = (
                    SimpleNamespace(is_leader=(rank == 0), prefetch_group=dcp_pg)
                    if aggregate
                    else None
                )
                ctrl.kda_node_aggregate = None
                ctrl._register_thread_trace_info = lambda *a, **kw: None
                ctrl._resolve_sidecar_nonkv_derived_pool_transfers = lambda op: None
                ctrl.terminate_prefetch = lambda o: (
                    o.mark_terminate(),
                    (o.completed_tokens, None),
                )[1]
                ctrl.mem_pool_host = SimpleNamespace(
                    layout_lease=contextlib.nullcontext,
                    page_size=page_size,
                    anchor_entry=SimpleNamespace(
                        host_pool=SimpleNamespace(
                            shared_allocation_domain=None,
                            size_per_token=1,
                            host_buffer_read_only=False,
                        )
                    ),
                    entry_map={},
                    free=Mock(),
                )
                ctrl.storage_backend = Mock()
                ctrl.storage_backend.batch_get_v2.return_value = {}

                a_in_read = threading.Event()
                allow_a_exit = threading.Event()

                def page_get(operation, hashes, indices, extra_info=None):
                    if operation.request_id == "req-A":
                        a_in_read.set()
                        assert allow_a_exit.wait(timeout=5)
                        return 0
                    return len(hashes)

                ctrl.page_get_func = (
                    page_get
                    if (not aggregate or rank == 0)
                    else ctrl._page_get_shared_by_leader
                )

                cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
                cache.tree_core = SimpleNamespace(
                    page_size=page_size,
                    write_back_duplicate_reclaim_digest=0,
                )
                cache.host_memory_mode = "buffer_only"
                cache.enable_storage = True
                cache.enable_storage_metrics = False
                cache.enable_diagnostic_metrics = False
                cache.storage_metrics_collector = None
                cache.metrics_collector = None
                cache.components = {}
                cache.prefetch_threshold = page_size
                cache._prefetch_outcome_stats = defaultdict(int)
                cache.storage_existence_cache = StorageExistenceCache()
                cache.cache_controller = ctrl
                cache.linker = None
                cache.pp_rank = 0
                cache.pp_size = 1
                cache.pp_group = None
                cache.attn_cp_group = None
                cache.attn_tp_group = tp_pg
                cache.tp_group = tp_pg
                cache.tp_world_size = 2
                cache.work_list = []
                cache.ongoing_write_through = {}
                cache.ongoing_load_back = {}
                cache.ongoing_backup = {}
                cache.ongoing_prefetch = {}
                cache._inflight_prefetch_io_ops = set()
                cache.pending_hit_allocs = OrderedDict()
                cache._storage_prefetch_wait = {}
                cache.prefetch_loaded_tokens_by_reqid = {}
                cache.prefetch_loaded_storage_start_by_reqid = {}
                cache.prefetch_storage_kv_end_by_reqid = {}
                cache.storage_prefetch_retries = Mock()
                cache._storage_prefetch_hit_remaining_by_reqid = {}
                cache._resolve_storage_prefetch_tokens = lambda *a, **kw: None
                reset_calls = []
                cache.reset = lambda: reset_calls.append(True)

                pipeline = BufferModePipeline.__new__(BufferModePipeline)
                pipeline._cache = cache
                pipeline._swa_component = None
                pipeline._auxiliary_swa_component = None
                pipeline.reset()
                cache.buffer_pipeline = pipeline

                sched = Scheduler.__new__(Scheduler)
                sched._engine_paused = False
                sched._pause_started_at = None
                sched._pause_intervals = deque()
                sched.enable_overlap = enable_overlap
                sched.enable_overlap_mlx = False
                sched.enable_chunked_prefill_round_robin = False
                sched.waiting_queue = IndexedReqList(ListKind.WAITING)
                sched.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
                sched.running_reqs = KeyedReqList(ListKind.DECODING)
                sched.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
                sched.running_batch = SimpleNamespace(reqs=[], is_empty=lambda: True)
                sched.cur_batch_for_debug = None
                sched.last_batch = None
                sched.chunked_req = None
                sched.result_queue = deque()
                sched.dllm_config = None
                sched.dllm_manager = SimpleNamespace(any_staging_reqs=lambda: False)
                sched.hisparse_coordinator = None
                sched.disaggregation_mode = None
                sched.disagg_prefill_bootstrap_queue = None
                sched.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
                sched.disagg_decode_prealloc_queue = None
                sched.disagg_decode_transfer_queue = None
                sched.decode_offload_manager = None
                sched.request_receiver = SimpleNamespace(has_pending=lambda: False)
                sched.uocr_runtime = None
                sched.enable_hierarchical_cache = True
                sched.enable_lmcache = False
                sched.tree_cache = cache
                sched.req_to_token_pool = Mock()
                sched.token_to_kv_pool_allocator = Mock()
                sched.grammar_manager = Mock(grammar_queue=[])
                sched.draft_worker = None
                sched.deferred_responses = SimpleNamespace(
                    has_pending=lambda: False,
                    request_lists=lambda: {},
                )
                sched.metrics_reporter = Mock(is_stats_logging_rank=False)
                sched.scheduler_stage_metrics = None
                sched.kv_events_publisher = Mock()
                sched.session_controller = Mock()
                sched.external_corpus_manager = None
                sched.rust_server = None
                sched.ipc_channels = SimpleNamespace(recv_from_rpc=None)
                sent_outputs = []
                sched.send_control_output = lambda out, req: sent_outputs.append(
                    (out, req)
                )
                sched.flush_wrapper = SchedulerFlushWrapper(
                    flush_cache=lambda: sched.flush_cache(empty_cache=False),
                    is_fully_idle=sched.is_fully_idle,
                    send_output=sched.send_control_output,
                )
                sched._request_dispatcher = (
                    lambda req: sched.flush_wrapper.handle(req)
                    if isinstance(req, FlushCacheReqInput)
                    else None
                )

                def queue_op(rid: str, base_slot: int) -> PrefetchOperation:
                    op = PrefetchOperation(
                        CacheRequestHandle(rid, 1),
                        list(range(2 * page_size)),
                        pool_transfers=None,
                    )
                    op.hash_value = [f"{rid}-p0", f"{rid}-p1"]
                    indices = torch.arange(
                        base_slot, base_slot + 2 * page_size, dtype=torch.int64
                    )
                    info = _OngoingPrefetch(
                        0,
                        RadixKey(array("q", range(2 * page_size))),
                        None,
                        op,
                        None,
                        {},
                    )
                    cache.ongoing_prefetch[op.handle] = info
                    cache._queue_prefetch(
                        op,
                        info,
                        hit_tokens=2 * page_size,
                        host_indices=indices,
                        alloc_len=2 * page_size,
                    )
                    return op

                op_a = queue_op("req-A", rank * 1000)
                op_b = queue_op("req-B", 2000 + rank * 1000)

                # A cancelled hit must not block flush while the engine is paused.
                cancelled_parked_handle = CacheRequestHandle("req-cancel-parked", 1)
                cancelled_parked_op = PrefetchOperation(
                    cancelled_parked_handle,
                    list(range(page_size)),
                    pool_transfers=None,
                )
                cache.ongoing_prefetch[cancelled_parked_handle] = _OngoingPrefetch(
                    0,
                    RadixKey(array("q", range(page_size))),
                    None,
                    cancelled_parked_op,
                    None,
                    {},
                )
                cache.pending_hit_allocs[cancelled_parked_handle] = cancelled_parked_op
                submitted_ops = []
                orig_put = ctrl.prefetch_buffer.put

                def tracked_put(item):
                    if item is not None:
                        submitted_ops.append(item.request_id)
                    return orig_put(item)

                ctrl.prefetch_buffer.put = tracked_put

                io_thread = threading.Thread(
                    target=ctrl.prefetch_io_aux_func, daemon=True
                )
                sync_thread = threading.Thread(
                    target=ctrl.prefetch_sync_thread_func, daemon=True
                )
                module = "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller"
                with (
                    patch(f"{module}._init_op_trace"),
                    patch(f"{module}._finish_op_trace"),
                    patch(f"{module}.psutil.Process") as process,
                    patch.object(HybridCacheController, "_node_out_of_step", False),
                ):
                    sync_thread.start()
                    io_thread.start()
                    try:
                        if not aggregate or rank == 0:
                            assert a_in_read.wait(timeout=5)
                        dist.barrier(group=gate_pg)

                        # Cancel A, B, and the parked hit while A is still
                        # reading, then pause before consuming final ACKs.
                        cache._abandon_attempt(op_a.handle)
                        cache._abandon_attempt(op_b.handle)
                        cache._abandon_attempt(cancelled_parked_handle)
                        assert len(cache.ongoing_prefetch) == 0
                        assert not cache.pending_hit_allocs
                        assert len(cache._inflight_prefetch_io_ops) == 2

                        sched.pause_generation(
                            PauseGenerationReqInput(mode=pause_mode)
                        )
                        assert sched._engine_paused

                        # While A's I/O is still in flight, flush must remain
                        # blocked and paused ticks must not admit new prefetches.
                        sched._record_scheduler_state_for_paused_engine()
                        idle_during_io = sched.is_fully_idle()

                        if flush_kind == "immediate":
                            sched.process_input_requests(
                                [FlushCacheReqInput(timeout_s=0.0)]
                            )
                            blocked_during_io = (
                                len(sent_outputs) == 1
                                and isinstance(sent_outputs[0][0], FlushCacheReqOutput)
                                and not sent_outputs[0][0].success
                                and len(reset_calls) == 0
                            )
                            sent_outputs.clear()
                        else:
                            sched.process_input_requests(
                                [FlushCacheReqInput(timeout_s=5.0)]
                            )
                            sched._record_scheduler_state_for_paused_engine()
                            blocked_during_io = (
                                len(sent_outputs) == 0
                                and sched.flush_wrapper._pending is not None
                                and len(reset_calls) == 0
                            )

                        no_new_admit_during_io = submitted_ops == []

                        # Release A so both A and B finish and push both final
                        # completed_req ACKs on both ranks before requesting /
                        # completing the flush while still paused.
                        allow_a_exit.set()
                        deadline = time.monotonic() + 5
                        while ctrl.ack_prefetch_queue.qsize() < 4:
                            assert time.monotonic() < deadline
                            time.sleep(0.005)
                        dist.barrier(group=gate_pg)

                        if flush_kind == "immediate":
                            # Paused loop tick drains the queued ACKs at the
                            # fixed paused polling point before the immediate
                            # flush request arrives on the next tick.
                            sched._record_scheduler_state_for_paused_engine()
                            sched.process_input_requests(
                                [FlushCacheReqInput(timeout_s=0.0)]
                            )
                            flush_succeeded = (
                                len(sent_outputs) == 1
                                and isinstance(sent_outputs[0][0], FlushCacheReqOutput)
                                and sent_outputs[0][0].success
                                and len(reset_calls) == 1
                            )
                        else:
                            # Deferred flush completes on the next paused loop
                            # tick after the fixed paused polling point drains
                            # the final ACKs, without any resume.
                            sched._record_scheduler_state_for_paused_engine()
                            sched.process_input_requests([])
                            flush_succeeded = (
                                len(sent_outputs) == 1
                                and isinstance(sent_outputs[0][0], FlushCacheReqOutput)
                                and sent_outputs[0][0].success
                                and sched.flush_wrapper._pending is None
                                and len(reset_calls) == 1
                            )

                        # Keep the live FIFO order across a superseded attempt.
                        parked_handle = CacheRequestHandle("req-parked", 1)
                        parked_op = PrefetchOperation(
                            parked_handle,
                            list(range(page_size)),
                            pool_transfers=None,
                        )
                        parked_op.storage_hit_count = page_size
                        cache.ongoing_prefetch[parked_handle] = _OngoingPrefetch(
                            0,
                            RadixKey(array("q", range(page_size))),
                            None,
                            parked_op,
                            None,
                            {},
                        )
                        retry_handle = CacheRequestHandle("req-retry", 1)
                        stale_parked_op = PrefetchOperation(
                            retry_handle,
                            list(range(page_size)),
                            pool_transfers=None,
                        )
                        live_retry_op = PrefetchOperation(
                            retry_handle,
                            list(range(page_size)),
                            pool_transfers=None,
                        )
                        live_retry_op.storage_hit_count = page_size
                        cache.ongoing_prefetch[retry_handle] = _OngoingPrefetch(
                            0,
                            RadixKey(array("q", range(page_size))),
                            None,
                            live_retry_op,
                            None,
                            {},
                        )
                        cache.pending_hit_allocs[retry_handle] = stale_parked_op
                        cache.pending_hit_allocs[parked_handle] = parked_op
                        ctrl.prefetch_hit_queue.put(live_retry_op)
                        sched._record_scheduler_state_for_paused_engine()
                        no_new_admit_after_drain = (
                            list(cache.pending_hit_allocs.values())
                            == [parked_op, live_retry_op]
                            and ctrl.prefetch_hit_queue.qsize() == 0
                            and cache.ongoing_prefetch[retry_handle].operation
                            is live_retry_op
                            and submitted_ops == []
                        )
                        cache._abandon_attempt(parked_handle)
                        cache._abandon_attempt(retry_handle)
                        still_paused = sched._engine_paused
                        inflight_after = len(cache._inflight_prefetch_io_ops)
                        dist.barrier(group=gate_pg)
                    finally:
                        ctrl.storage_stop_event.set()
                        ctrl.prefetch_buffer.put(None)
                        ctrl.prefetch_sync_queue.put(None)
                        io_thread.join(timeout=5)
                        sync_thread.join(timeout=5)

                    sigquits = (
                        process.return_value.parent.return_value.send_signal.call_count
                    )
                    scenario_outcomes.append(
                        (
                            (pause_mode, enable_overlap, aggregate, flush_kind),
                            idle_during_io,
                            blocked_during_io,
                            no_new_admit_during_io,
                            flush_succeeded,
                            no_new_admit_after_drain,
                            still_paused,
                            inflight_after,
                            io_thread.is_alive(),
                            sync_thread.is_alive(),
                            sigquits,
                        )
                    )
            results.put((rank, scenario_outcomes))
        finally:
            reset_context()
    finally:
        dist.destroy_process_group()


def _pp2_cache_paused_flush_gloo_worker(rank: int, port: int, results) -> None:
    """Two real Gloo processes (PP0 and PP1) verifying PP=2 paused polling
    (both aggregation flags off):
    1) Tick 1-2: pause in_place on PP0, relay to PP1, immediate /flush_cache
       with empty queues does not hang.
    2) Cycle 2: in-flight L3 prefetch ACK + deferred flush while paused.
    3) Cycle 3 (D2H) & Cycle 4 (H2D): ready D2H/H2D ACKs drain while paused
       with L3 queues empty.
    4) Cycle 5 (cache + wait_complete): zero-hit L3 miss with no other ACKs
       retires while paused (releasing prefetch_tokens_occupied and letting
       flush_cache succeed with ignore_waiting=True), while a live hit stays
       held without allocation/GET/retries until resume.
    5) Cycle 6 (buffer_only, TP=1): two queued backups (second waiting for the
       first ACK's staging space) advance through check_hicache_events(
       admit_new_prefetches=False) -> flush_pending_writes() while paused so
       deferred /flush_cache resets both ranks once without resuming."""
    from array import array
    from collections import defaultdict, deque
    from queue import Queue
    import torch.distributed as dist

    from sglang.srt.managers.io_struct import (
        FlushCacheReqInput,
        FlushCacheReqOutput,
        PauseGenerationReqInput,
    )
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.scheduler_components.flush_wrapper import (
        SchedulerFlushWrapper,
    )
    from sglang.srt.managers.scheduler_components.request_list import (
        IndexedReqList,
        KeyedReqList,
        ListKind,
    )
    from sglang.srt.mem_cache.buffer_mode.pipeline import (
        BufferModePipeline,
        _UnifiedBackupIntent,
        _UnifiedBufferBackupEntry,
    )
    from sglang.srt.mem_cache.buffer_mode.storage_existence_cache import (
        StorageExistenceCache,
    )
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        HybridCacheController,
        PrefetchOperation,
    )
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.storage_prefetch import StoragePrefetchRetries
    from sglang.srt.mem_cache.unified_radix_cache import (
        UnifiedRadixCache,
        _OngoingPrefetch,
    )
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils import point_to_point_pyobj

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
    )
    try:
        pp_pg = dist.new_group([0, 1], backend="gloo")
        req_pg = dist.new_group([0, 1], backend="gloo")
        gate_pg = dist.new_group([0, 1], backend="gloo")

        publish(
            ServerArgs(model_path="dummy", hicache_host_memory_mode="cache"),
            role="test",
        )
        try:
            ctrl = object.__new__(HybridCacheController)
            ctrl.host_memory_mode = "cache"
            ctrl.page_size = 4
            ctrl.write_queue = []
            ctrl.ack_write_queue = []
            ctrl.ack_load_queue = []
            ctrl.prefetch_hit_queue = Queue()
            ctrl.ack_prefetch_queue = Queue()
            ctrl.ack_backup_queue = Queue()
            ctrl.host_mem_release_queue = Queue()
            ctrl.extra_host_mem_release_queues = {}
            ctrl.prefetch_buffer = Queue()
            ctrl.prefetch_tokens_occupied = 0
            ctrl.pp_prefetch_decisions = {}
            ctrl.mla_dcp_node_aggregate = None
            ctrl.kda_node_aggregate = None
            ctrl.mem_pool_host = SimpleNamespace(page_size=4, free=Mock())
            ctrl._finish_op_trace = lambda op: None
            ctrl.append_host_mem_release = lambda *a, **kw: None
            ctrl.allocate_storage_hit = Mock(
                side_effect=lambda op, hit_tokens, **kw: (
                    torch.arange(hit_tokens, dtype=torch.int64),
                    hit_tokens,
                )
            )

            cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
            cache.tree_core = SimpleNamespace(
                page_size=4,
                write_back_duplicate_reclaim_digest=0,
                finish_write_through=Mock(),
                finish_load_back=Mock(),
            )
            cache.host_memory_mode = "cache"
            cache.enable_storage = True
            cache.enable_storage_metrics = False
            cache.enable_diagnostic_metrics = False
            cache.storage_metrics_collector = None
            cache.metrics_collector = None
            cache.components = {}
            cache.prefetch_stop_policy = "wait_complete"
            cache.prefetch_threshold = 256
            cache._prefetch_outcome_stats = defaultdict(int)
            cache.storage_existence_cache = StorageExistenceCache()
            cache.storage_prefetch_retries = StoragePrefetchRetries()
            cache._storage_prefetch_wait = {}
            cache._storage_prefetch_hit_remaining_by_reqid = {}
            cache.prefetch_loaded_tokens_by_reqid = {}
            cache.prefetch_loaded_storage_start_by_reqid = {}
            cache.prefetch_storage_kv_end_by_reqid = {}
            cache.cache_controller = ctrl
            cache.linker = None
            cache.pp_rank = rank
            cache.pp_size = 2
            cache.pp_group = pp_pg
            cache.attn_cp_group = None
            cache.attn_tp_group = None
            cache.tp_group = None
            cache.tp_world_size = 1
            cache.work_list = []
            cache.ongoing_write_through = {}
            cache.ongoing_load_back = {}
            cache.ongoing_backup = {}
            cache.ongoing_prefetch = {}
            cache._inflight_prefetch_io_ops = set()
            cache.pending_hit_allocs = OrderedDict()
            cache.buffer_pipeline = None
            cache.dec_lock_ref = Mock()
            cache.dec_host_lock_ref = Mock()
            cache.write_backup_storage = Mock()
            reset_calls = []
            cache.reset = lambda: reset_calls.append(True)

            sched = Scheduler.__new__(Scheduler)
            sched._engine_paused = False
            sched._pause_started_at = None
            sched._pause_intervals = deque()
            sched.enable_overlap = False
            sched.enable_overlap_mlx = False
            sched.enable_chunked_prefill_round_robin = False
            sched.waiting_queue = IndexedReqList(ListKind.WAITING)
            sched.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
            sched.running_reqs = KeyedReqList(ListKind.DECODING)
            sched.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
            sched.running_batch = SimpleNamespace(reqs=[], is_empty=lambda: True)
            sched.cur_batch_for_debug = None
            sched.last_batch = None
            sched.chunked_req = None
            sched.result_queue = deque()
            sched.dllm_config = None
            sched.dllm_manager = SimpleNamespace(any_staging_reqs=lambda: False)
            sched.hisparse_coordinator = None
            sched.disaggregation_mode = None
            sched.disagg_prefill_bootstrap_queue = None
            sched.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
            sched.disagg_decode_prealloc_queue = None
            sched.disagg_decode_transfer_queue = None
            sched.decode_offload_manager = None
            sched.request_receiver = SimpleNamespace(has_pending=lambda: False)
            sched.uocr_runtime = None
            sched.enable_hierarchical_cache = True
            sched.enable_unified_cache_external_linker = False
            sched.enable_lmcache = False
            sched.enable_hicache_storage = True
            sched.tree_cache = cache
            sched.req_to_token_pool = Mock()
            sched.token_to_kv_pool_allocator = Mock()
            sched.grammar_manager = Mock(grammar_queue=[])
            sched.draft_worker = None
            sched.deferred_responses = SimpleNamespace(
                has_pending=lambda: False,
                request_lists=lambda: {},
            )
            sched.metrics_reporter = Mock(is_stats_logging_rank=False)
            sched.scheduler_stage_metrics = None
            sched.kv_events_publisher = Mock()
            sched.session_controller = Mock()
            sched.external_corpus_manager = None
            sched.rust_server = None
            sched.ipc_channels = SimpleNamespace(recv_from_rpc=None)
            sched._pp_microbatches_drained = lambda: True
            sched._process_storage_prefetch_retries = Mock()
            sent_outputs = []
            sched.send_control_output = lambda out, req: sent_outputs.append((out, req))
            sched.flush_wrapper = SchedulerFlushWrapper(
                flush_cache=lambda: sched.flush_cache(empty_cache=False),
                is_fully_idle=sched.is_fully_idle,
                send_output=sched.send_control_output,
            )

            def dispatch_req(req):
                if isinstance(req, PauseGenerationReqInput):
                    sched.pause_generation(req)
                    return None
                if isinstance(req, FlushCacheReqInput):
                    return sched.flush_wrapper.handle(req)
                return None

            sched._request_dispatcher = dispatch_req

            send_req_work = []

            def run_pp_tick(pp0_reqs):
                """Mirror event_loop_pp: ingest -> relay to PP1 -> _process_hicache_events."""
                nonlocal send_req_work
                if rank == 0:
                    recv_reqs = list(pp0_reqs)
                else:
                    recv_reqs = point_to_point_pyobj([], 1, req_pg, 0, 1)
                sched.process_input_requests(recv_reqs)
                if rank == 0:
                    for p2p in send_req_work:
                        p2p.work.wait()
                    send_req_work = point_to_point_pyobj(
                        recv_reqs, 0, req_pg, 0, 1, async_send=True
                    )
                sched._process_hicache_events()

            # Tick 1: pause in_place with empty queues.
            run_pp_tick([PauseGenerationReqInput(mode="in_place")])

            # Tick 2: separate immediate /flush_cache on the next tick.
            # Previously deadlocked because PP0 drained a second time in
            # flush_cache() before relaying /flush_cache to PP1.
            run_pp_tick([FlushCacheReqInput(timeout_s=0.0)])
            empty_flush_ok = (
                len(sent_outputs) == 1
                and isinstance(sent_outputs[0][0], FlushCacheReqOutput)
                and sent_outputs[0][0].success
                and len(reset_calls) == 1
            )
            sent_outputs.clear()

            # Cycle 2: in-flight prefetch ACK + deferred flush while paused.
            inflight_op = PrefetchOperation(
                CacheRequestHandle("pp2-req", 1),
                list(range(4)),
                pool_transfers=None,
            )
            inflight_op.host_indices = torch.arange(4, dtype=torch.int64)
            cache._inflight_prefetch_io_ops.add(inflight_op.id)

            # Tick 3: deferred flush stays pending while prefetch I/O is active.
            run_pp_tick([FlushCacheReqInput(timeout_s=5.0)])
            deferred_blocked_during_io = (
                len(sent_outputs) == 0
                and sched.flush_wrapper._pending is not None
                and len(reset_calls) == 1
                and ctrl.prefetch_buffer.qsize() == 0
            )

            # Enqueue the final completed_req ACK on both ranks; Tick 4's fixed
            # PP polling point drains it in lockstep without admitting new hits.
            ctrl.ack_prefetch_queue.put(
                SimpleNamespace(
                    operation=inflight_op,
                    completed_tokens=4,
                    pool_hits=None,
                    completed_req=True,
                )
            )
            dist.barrier(group=gate_pg)
            run_pp_tick([])
            inflight_after_drain = len(cache._inflight_prefetch_io_ops)

            # Tick 5: deferred flush completes cleanly on both PP ranks.
            run_pp_tick([])
            deferred_flush_ok = (
                len(sent_outputs) == 1
                and isinstance(sent_outputs[0][0], FlushCacheReqOutput)
                and sent_outputs[0][0].success
                and sched.flush_wrapper._pending is None
                and len(reset_calls) == 2
            )
            sent_outputs.clear()

            # Cycle 3 (D2H): with all L3 queues empty and one completed D2H
            # write-through ACK already queued while paused, deferred
            # /flush_cache must drain the write ACK before the L3 early return
            # and complete on both PP ranks.
            d2h_event = SimpleNamespace(
                query=lambda: True,
                synchronize=lambda: None,
            )
            cache.ongoing_write_through[101] = (101, "d2h-lock", [101])
            ctrl.ack_write_queue.append(
                SimpleNamespace(finish_event=d2h_event, node_ids=[101])
            )
            dist.barrier(group=gate_pg)
            run_pp_tick([FlushCacheReqInput(timeout_s=5.0)])
            d2h_drained_on_paused_tick = (
                len(cache.ongoing_write_through) == 0
                and len(ctrl.ack_write_queue) == 0
                and sched.flush_wrapper._pending is not None
            )
            run_pp_tick([])
            d2h_deferred_flush_ok = (
                len(sent_outputs) == 1
                and isinstance(sent_outputs[0][0], FlushCacheReqOutput)
                and sent_outputs[0][0].success
                and sched.flush_wrapper._pending is None
                and len(reset_calls) == 3
            )
            sent_outputs.clear()

            # Cycle 4 (H2D): with all L3 queues empty, an unready H2D load-back
            # ACK keeps deferred /flush_cache pending; once the copy event
            # completes, the fixed PP polling path drains it before the L3
            # early return and deferred /flush_cache succeeds on both ranks.
            h2d_ready = False
            h2d_event = SimpleNamespace(
                query=lambda: h2d_ready,
                synchronize=lambda: None,
            )
            cache.ongoing_load_back[202] = (202, "dev-lock", "host-lock")
            ctrl.ack_load_queue.append(
                SimpleNamespace(finish_event=h2d_event, node_ids=[202])
            )
            dist.barrier(group=gate_pg)
            run_pp_tick([FlushCacheReqInput(timeout_s=5.0)])
            h2d_blocked_while_unready = (
                len(sent_outputs) == 0
                and sched.flush_wrapper._pending is not None
                and len(cache.ongoing_load_back) == 1
                and len(reset_calls) == 3
            )
            h2d_ready = True
            dist.barrier(group=gate_pg)
            run_pp_tick([])
            h2d_drained_on_paused_tick = (
                len(cache.ongoing_load_back) == 0
                and len(ctrl.ack_load_queue) == 0
            )
            run_pp_tick([])
            if rank == 0:
                for p2p in send_req_work:
                    p2p.work.wait()
                send_req_work = []
            cache._drain_async_work()

            h2d_deferred_flush_ok = (
                len(sent_outputs) == 1
                and isinstance(sent_outputs[0][0], FlushCacheReqOutput)
                and sent_outputs[0][0].success
                and sched.flush_wrapper._pending is None
                and len(reset_calls) == 4
            )
            sent_outputs.clear()

            # Cycle 5 (cache + wait_complete): zero-hit L3 miss with no other
            # ACKs retires while paused (releasing the 256-token reservation
            # and allowing flush_cache with ignore_waiting=True), while a live
            # hit is preserved for resume with no new GETs or retries.
            miss_handle = CacheRequestHandle("pp2-miss", 1)
            waiting_req = SimpleNamespace(
                rid="pp2-miss", kv=SimpleNamespace(holds_kv=False)
            )
            sched.waiting_queue.join([waiting_req])
            miss_op = PrefetchOperation(
                miss_handle, list(range(256)), pool_transfers=None
            )
            miss_op.storage_hit_count = 0
            miss_op.stats_requested_tokens = 256
            miss_op.mark_terminate()
            cache.ongoing_prefetch[miss_handle] = _OngoingPrefetch(
                0, RadixKey(array("q", range(256))), None, miss_op, None, {}
            )
            ctrl.prefetch_tokens_occupied = 256
            ctrl.prefetch_hit_queue.put(miss_op)
            dist.barrier(group=gate_pg)
            run_pp_tick([])
            miss_retired_and_flushed = (
                ctrl.prefetch_hit_queue.qsize() == 0
                and len(cache.ongoing_prefetch) == 0
                and ctrl.prefetch_tokens_occupied == 0
                and cache.check_prefetch_progress(miss_handle)
                and sched.flush_cache(empty_cache=False)
                and len(reset_calls) == 5
                and ctrl.prefetch_buffer.qsize() == 0
                and ctrl.allocate_storage_hit.call_count == 0
                and sched._process_storage_prefetch_retries.call_count == 0
            )
            sched.waiting_queue.clear()

            # Live hit + miss together while paused: miss retires immediately,
            # live hit stays held with no GETs/retries until resume.
            live_handle = CacheRequestHandle("pp2-live-hit", 1)
            live_op = PrefetchOperation(
                live_handle, list(range(256)), pool_transfers=None
            )
            live_op.storage_hit_count = 256
            live_op.stats_requested_tokens = 256
            live_op.hash_value = [f"h{i}" for i in range(64)]
            cache.ongoing_prefetch[live_handle] = _OngoingPrefetch(
                0, RadixKey(array("q", range(256))), None, live_op, None, {}
            )
            miss2_handle = CacheRequestHandle("pp2-miss-2", 1)
            miss2_op = PrefetchOperation(
                miss2_handle, list(range(256)), pool_transfers=None
            )
            miss2_op.storage_hit_count = 0
            miss2_op.stats_requested_tokens = 256
            cache.ongoing_prefetch[miss2_handle] = _OngoingPrefetch(
                0, RadixKey(array("q", range(256))), None, miss2_op, None, {}
            )
            ctrl.prefetch_tokens_occupied = 512
            ctrl.prefetch_hit_queue.put(live_op)
            ctrl.prefetch_hit_queue.put(miss2_op)
            dist.barrier(group=gate_pg)
            run_pp_tick([])
            live_hit_preserved_while_paused = (
                miss2_handle not in cache.ongoing_prefetch
                and live_handle in cache.ongoing_prefetch
                and live_op.host_indices is None
                and list(cache.pending_hit_allocs.values()) == [live_op]
                and ctrl.prefetch_tokens_occupied == 256
                and ctrl.prefetch_buffer.qsize() == 0
                and ctrl.allocate_storage_hit.call_count == 0
                and sched._process_storage_prefetch_retries.call_count == 0
            )
            # Resume: held live hit is allocated and queued on the next tick.
            sched._engine_paused = False
            dist.barrier(group=gate_pg)
            run_pp_tick([])
            live_hit_admitted_on_resume = (
                not cache.pending_hit_allocs
                and live_op.host_indices is not None
                and ctrl.allocate_storage_hit.call_count == 1
                and ctrl.prefetch_buffer.qsize() == 1
                and ctrl.prefetch_buffer.get() is live_op
            )
            cache.ongoing_prefetch.clear()
            cache._inflight_prefetch_io_ops.clear()
            ctrl.prefetch_tokens_occupied = 0
            sched._process_storage_prefetch_retries.reset_mock()

            # Cycle 6 (PP=2, TP=1, buffer_only): two queued KV backups where the
            # second waits for the first ACK's staging space must advance via
            # flush_pending_writes() while paused so deferred /flush_cache resets
            # both ranks exactly once without resuming.
            reset_context()
            publish(
                ServerArgs(model_path="dummy", hicache_host_memory_mode="buffer_only"),
                role="test",
            )
            cache.host_memory_mode = "buffer_only"
            ctrl.host_memory_mode = "buffer_only"
            pipeline = BufferModePipeline.__new__(BufferModePipeline)
            pipeline._cache = cache
            pipeline._swa_component = None
            pipeline._auxiliary_swa_component = None
            pipeline.reset()
            cache.buffer_pipeline = pipeline
            cache.inc_lock_ref = Mock(
                return_value=SimpleNamespace(to_dec_params=lambda: "dev-lock")
            )
            cache.write_backup_storage = lambda *a, **kw: None
            free_tokens = [4]
            pending_d2h = []
            backup_op_seq = [0]

            def buf_write(device_value, node_id, extra_pools=None, flush=False):
                n = len(device_value)
                if free_tokens[0] < n:
                    return None
                free_tokens[0] -= n
                pending_d2h.append(node_id)
                return torch.arange(n, dtype=torch.int64)

            def buf_start_writing():
                while pending_d2h:
                    nid = pending_d2h.pop(0)
                    ctrl.ack_write_queue.append(
                        SimpleNamespace(
                            finish_event=SimpleNamespace(
                                query=lambda: True, synchronize=lambda: None
                            ),
                            node_ids=[nid],
                        )
                    )

            def buf_write_storage(
                host_indices, token_ids, hash_value, prefix_keys, extra_pools=None
            ):
                backup_op_seq[0] += 1
                op_id = backup_op_seq[0]
                ctrl.ack_backup_queue.put(
                    SimpleNamespace(
                        id=op_id,
                        completed_tokens=len(host_indices),
                    )
                )
                return op_id

            ctrl.write = buf_write
            ctrl.start_writing = buf_start_writing
            ctrl.write_storage = buf_write_storage
            ctrl.append_host_mem_release = (
                lambda host_indices=None, extra_pools=None: (
                    ctrl.host_mem_release_queue.put(host_indices)
                    if host_indices is not None and len(host_indices) > 0
                    else None
                )
            )
            ctrl.mem_pool_host = SimpleNamespace(
                page_size=4,
                logical_size=16,
                anchor_entry=SimpleNamespace(
                    host_pool=SimpleNamespace(
                        size_per_token=1,
                        shared_allocation_domain=None,
                    )
                ),
                entry_map={},
                free=lambda indices, **_kw: free_tokens.__setitem__(
                    0, free_tokens[0] + len(indices)
                ),
            )
            intent_1 = _UnifiedBackupIntent(
                snapshot=SimpleNamespace(
                    node_id=1,
                    key=RadixKey(array("q", range(4))),
                    hash_values=["b1"],
                    prefix_keys=[],
                ),
                pool=PoolName.KV,
                keys=["b1"],
            )
            intent_2 = _UnifiedBackupIntent(
                snapshot=SimpleNamespace(
                    node_id=2,
                    key=RadixKey(array("q", range(4, 8))),
                    hash_values=["b2"],
                    prefix_keys=["b1"],
                ),
                pool=PoolName.KV,
                keys=["b2"],
            )
            pipeline._refresh_pending_backup_intents = lambda: {
                1: SimpleNamespace(parent_is_root=True, parent_node_id=0),
                2: SimpleNamespace(parent_is_root=True, parent_node_id=0),
            }
            pipeline._backup_parent_covered = lambda *a: True
            pipeline._launch_transfers = lambda intent: (
                torch.arange(4, dtype=torch.int64),
                {PoolName.KV: list(intent.keys)},
                [],
            )
            pipeline._backup_oversize = lambda *a: False
            pipeline._aux_budget_blocked = lambda *a: False
            pipeline._release_queued_span = lambda intent: None
            pipeline.pending_write_queue.extend([intent_1, intent_2])
            pipeline.inflight_backup_pools = {
                1: {PoolName.KV},
                2: {PoolName.KV},
            }

            buf_resets_before = len(reset_calls)
            run_pp_tick([PauseGenerationReqInput(mode="in_place")])
            # First paused tick staged intent_1 (filling all 4 free tokens);
            # intent_2 still waits in pending_write_queue.
            buf_write1_staged_write2_queued = (
                len(pipeline.pending_write_queue) == 1
                and len(ctrl.ack_write_queue) == 1
            )
            run_pp_tick([FlushCacheReqInput(timeout_s=5.0)])
            for _ in range(8):
                if sent_outputs:
                    break
                run_pp_tick([])
            if rank == 0:
                for p2p in send_req_work:
                    p2p.work.wait()
                send_req_work = []
            cache._drain_async_work()

            buf_paused_backups_flushed_once = (
                buf_write1_staged_write2_queued
                and sched._engine_paused
                and len(sent_outputs) == 1
                and isinstance(sent_outputs[0][0], FlushCacheReqOutput)
                and sent_outputs[0][0].success
                and sched.flush_wrapper._pending is None
                and len(reset_calls) - buf_resets_before == 1
                and backup_op_seq[0] == 2
                and pipeline.is_idle()
                and ctrl.prefetch_buffer.qsize() == 0
                and sched._process_storage_prefetch_retries.call_count == 0
            )
            dist.barrier(group=gate_pg)

            results.put(
                (
                    rank,
                    empty_flush_ok,
                    deferred_blocked_during_io,
                    inflight_after_drain,
                    deferred_flush_ok,
                    d2h_drained_on_paused_tick,
                    d2h_deferred_flush_ok,
                    h2d_blocked_while_unready,
                    h2d_drained_on_paused_tick,
                    h2d_deferred_flush_ok,
                    miss_retired_and_flushed,
                    live_hit_preserved_while_paused,
                    live_hit_admitted_on_resume,
                    buf_paused_backups_flushed_once,
                )
            )
        finally:
            reset_context()
    finally:
        dist.destroy_process_group()


class _FakeDCPNodeCollectives:
    """Two-phase DCP node collectives for rank 0 with a scripted peer rank 1:
    phase 1 gathers 3-int64 ``[valid, num_pages, fingerprint]`` headers,
    phase 2 gathers ``num_pages``-int64 page starts."""

    def __init__(
        self,
        *,
        peer_header=None,
        peer_starts=None,
        peer_flag=0,
        header_error=None,
        starts_error=None,
    ):
        self.peer_header = peer_header
        self.peer_starts = peer_starts
        self.peer_flag = peer_flag
        self.header_error = header_error
        self.starts_error = starts_error
        self.calls = []
        self._dcp_gather_count = 0

    def all_gather(self, out, tensor, group):
        self.calls.append(("gather", group, tensor.tolist()))
        self._dcp_gather_count += 1
        if self._dcp_gather_count == 1:
            if self.header_error is not None:
                raise self.header_error
            out[0].copy_(tensor)
            peer = (
                [1, int(tensor[1]), int(tensor[2])]
                if self.peer_header is None
                else self.peer_header
            )
            out[1].copy_(torch.tensor(peer, dtype=tensor.dtype))
            return
        if self.starts_error is not None:
            raise self.starts_error
        out[0].copy_(tensor)
        out[1].copy_(torch.tensor(self.peer_starts, dtype=tensor.dtype))

    def all_reduce(self, tensor, op, group):
        self.calls.append(("min", group, tensor.tolist()))
        tensor.fill_(min(int(tensor.item()), self.peer_flag))

    def __enter__(self):
        self._patches = [
            patch("torch.distributed.all_gather", self.all_gather),
            patch("torch.distributed.all_reduce", self.all_reduce),
            patch("torch.distributed.get_world_size", return_value=2),
        ]
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in self._patches:
            p.stop()


class TestMLADCPNodeAggregatedPages(CustomTestCase):
    """Node ranks allocate host pages on their own threads, so the leader's KV
    IO must address each rank's share at that rank's own host pages."""

    PAGE = 4  # logical tokens per HiCache page

    def _setup(self, *, is_leader=True):
        ctrl = object.__new__(HybridCacheController)
        ctrl.page_size = self.PAGE
        ctrl.mla_dcp_node_aggregate = SimpleNamespace(is_leader=is_leader)
        operation = SimpleNamespace(
            hash_value=["h0", "h1", "h2"],
            host_indices=torch.arange(8 * self.PAGE, 11 * self.PAGE),
            start_page=6,
            dcp_node_page_starts=None,
        )
        return ctrl, operation

    def test_leader_addresses_every_rank_at_its_own_host_pages(self):
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            _DCPNodeExchange,
            _keys_fingerprint,
        )

        ctrl, operation = self._setup()
        fp = _keys_fingerprint(operation.hash_value)
        # Rank 1 holds the same op at host pages 20..22.
        with _FakeDCPNodeCollectives(
            peer_header=[1, 3, fp], peer_starts=[80, 84, 88]
        ) as node:
            status = ctrl._exchange_dcp_node_pages("bg", operation)
        self.assertIs(status, _DCPNodeExchange.READY)
        self.assertEqual([c[0] for c in node.calls], ["gather", "gather"])
        self.assertEqual(node.calls[0][2], [1, 3, fp])
        self.assertEqual(node.calls[1][2], [32, 36, 40])
        self.assertEqual(
            operation.dcp_node_page_starts.tolist(),
            [[32, 36, 40], [80, 84, 88]],
        )
        rank0, rank1 = ctrl._dcp_node_batch_indices(operation, 7, 2)
        self.assertEqual(rank0.tolist(), list(range(36, 44)))
        self.assertEqual(rank1.tolist(), list(range(84, 92)))

    def test_a_rank_without_valid_host_pages_skips_the_op_for_the_node(self):
        """Missing host_indices (nothing allocated) skip cleanly after the header
        exchange, whereas truncated, non-contiguous, or unaligned host_indices
        fail closed (OUT_OF_STEP + SIGQUIT) so partial slots cannot corrupt the
        host allocator."""
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            _DCPNodeExchange,
            _keys_fingerprint,
        )

        module = "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller"
        for broken in ("self_none", "peer"):
            with self.subTest(skip=broken):
                ctrl, operation = self._setup()
                fp = _keys_fingerprint(operation.hash_value)
                peer_header = [1, 3, fp]
                if broken == "self_none":
                    operation.host_indices = None
                else:
                    peer_header = [0, 3, fp]
                with (
                    patch(f"{module}.psutil.Process") as process,
                    _FakeDCPNodeCollectives(peer_header=peer_header) as node,
                    self.assertLogs(level="ERROR")
                    if broken == "self_none"
                    else contextlib.nullcontext(),
                ):
                    status = ctrl._exchange_dcp_node_pages("bg", operation)
                self.assertIs(status, _DCPNodeExchange.SKIP)
                self.assertEqual(len(node.calls), 1)
                self.assertIsNone(operation.dcp_node_page_starts)
                process.return_value.parent.return_value.send_signal.assert_not_called()

        for broken in (
            "self_truncated",
            "self_non_contiguous",
            "self_unaligned_start",
            "peer_corrupted",
        ):
            with self.subTest(fail_closed=broken):
                ctrl, operation = self._setup()
                fp = _keys_fingerprint(operation.hash_value)
                peer_header = [1, 3, fp]
                if broken == "self_truncated":
                    # 10 slots for 3 pages of size 4 cannot be safely reclaimed.
                    operation.host_indices = torch.arange(10)
                elif broken == "self_non_contiguous":
                    # Split page [8, 9, 516, 517] must never pass [::page_size].
                    operation.host_indices = torch.tensor(
                        [8, 9, 516, 517, 36, 37, 38, 39, 40, 41, 42, 43],
                        dtype=torch.int64,
                    )
                elif broken == "self_unaligned_start":
                    operation.host_indices = torch.arange(1, 1 + 3 * self.PAGE)
                else:
                    peer_header = [-1, 3, fp]
                with (
                    patch(f"{module}.psutil.Process") as process,
                    patch.object(HybridCacheController, "_node_out_of_step", False),
                    _FakeDCPNodeCollectives(peer_header=peer_header) as node,
                    self.assertLogs(level="ERROR"),
                ):
                    status = ctrl._exchange_dcp_node_pages("bg", operation)
                self.assertIs(status, _DCPNodeExchange.OUT_OF_STEP)
                self.assertEqual(len(node.calls), 1)
                self.assertIsNone(operation.dcp_node_page_starts)
                process.return_value.parent.return_value.send_signal.assert_called_once_with(
                    signal.SIGQUIT
                )

    def test_follower_and_default_off_pass_no_node_indices(self):
        ctrl, operation = self._setup(is_leader=False)
        operation.dcp_node_page_starts = torch.tensor([[32, 36, 40], [80, 84, 88]])
        self.assertIsNone(ctrl._dcp_node_batch_indices(operation, 6, 3))

        # Default-off controller must not read dcp_node_page_starts on legacy ops.
        ctrl.mla_dcp_node_aggregate = None
        self.assertIsNone(ctrl._dcp_node_batch_indices(SimpleNamespace(), 0, 1))

    def test_ranks_disagreeing_on_count_or_fingerprint_stop_the_server(self):
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            _DCPNodeExchange,
        )

        module = "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller"
        for case, peer_header in (
            ("count_mismatch", [1, 2, 999]),
            ("peer_unknown_count", [0, -1, 0]),
            ("fingerprint_mismatch", [1, 3, 12345]),
            ("peer_skip_fingerprint_mismatch", [0, 3, 12345]),
        ):
            with (
                self.subTest(case=case),
                patch(f"{module}.psutil.Process") as process,
                patch.object(HybridCacheController, "_node_out_of_step", False),
                _FakeDCPNodeCollectives(peer_header=peer_header) as node,
                self.assertLogs(level="ERROR"),
            ):
                ctrl, operation = self._setup()
                status = ctrl._exchange_dcp_node_pages("bg", operation)
                self.assertIs(status, _DCPNodeExchange.OUT_OF_STEP)
                # Neither mismatch enters the variable-size second all_gather.
                self.assertEqual(len(node.calls), 1)
                self.assertIsNone(operation.dcp_node_page_starts)
                self.assertIsNone(ctrl._dcp_node_batch_indices(operation, 6, 3))
                process.return_value.parent.return_value.send_signal.assert_called_once_with(
                    signal.SIGQUIT
                )

    def test_real_gloo_processes_handle_count_mismatch_and_matching_pages(self):
        """Reproduces two real Gloo ranks with 1 vs 2 pages (no SIGABRT/timeout)
        and with matching 3-page ops at distinct host offsets."""
        import socket
        import torch.multiprocessing as mp

        ctx = mp.get_context("spawn")
        for scenario in ("count_mismatch", "matched"):
            with self.subTest(scenario=scenario):
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                results = ctx.Queue()
                mp.spawn(
                    _dcp_real_gloo_worker,
                    args=(port, scenario, results),
                    nprocs=2,
                    join=True,
                )
                by_rank = {
                    row[0]: row for row in (results.get(timeout=5) for _ in range(2))
                }
                for rank in (0, 1):
                    _, status_name, starts, reduced, sigquits = by_rank[rank]
                    if scenario == "count_mismatch":
                        self.assertEqual(status_name, "OUT_OF_STEP")
                        self.assertIsNone(starts)
                        self.assertEqual(reduced, 0)
                        self.assertEqual(sigquits, 1)
                    else:
                        self.assertEqual(status_name, "READY")
                        self.assertEqual(starts, [[32, 36, 40], [80, 84, 88]])
                        self.assertEqual(reduced, 12)
                        self.assertEqual(sigquits, 0)

    def test_real_gloo_backup_prep_failure_with_both_dcp_and_kda_enabled(self):
        """When BOTH MLA DCP and KDA node aggregation are enabled, a single-rank
        failure in _init_op_trace or should_backup must still join KDA's skip
        exchange + MIN before DCP's MIN fence, leaving both groups usable."""
        import socket
        import torch.multiprocessing as mp

        ctx = mp.get_context("spawn")
        for scenario in (
            "rank0_init_trace",
            "rank0_should_backup",
            "rank1_should_backup",
        ):
            with self.subTest(scenario=scenario):
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                results = ctx.Queue()
                mp.spawn(
                    _dcp_kda_backup_gloo_worker,
                    args=(port, scenario, results),
                    nprocs=2,
                    join=True,
                )
                by_rank = {
                    row[0]: row for row in (results.get(timeout=5) for _ in range(2))
                }
                for rank in (0, 1):
                    (
                        _,
                        op1_tokens,
                        op1_kv_calls,
                        op1_mamba_calls,
                        op2_tokens,
                        total_kv_calls,
                        total_mamba_calls,
                        op2_mamba_hits,
                    ) = by_rank[rank]
                    self.assertEqual(op1_tokens, 0)
                    # On rank1_should_backup, rank 0 wrote KV before learning rank 1
                    # failed at the post-KV MIN, which still reduces op1_tokens to 0.
                    expected_op1_kv = (
                        1 if (rank == 0 and scenario == "rank1_should_backup") else 0
                    )
                    self.assertEqual(op1_kv_calls, expected_op1_kv)
                    self.assertEqual(op1_mamba_calls, 0)
                    self.assertEqual(op2_tokens, 8)
                    self.assertEqual(
                        total_kv_calls - op1_kv_calls, 1 if rank == 0 else 0
                    )
                    self.assertEqual(total_mamba_calls, 1 if rank == 1 else 0)
                    self.assertEqual(op2_mamba_hits, 1)

    def test_real_gloo_prefetch_across_batch_boundary_handles_mismatch_and_skip(self):
        """128 vs 129 pages with Mamba spans a different number of KV batches:
        fatal mismatches/errors must abort before rank-local ACKs reach
        _reduce_prefetch_ack and keep shared memfd pages pinned, while a
        coordinated skip on 129 pages stays in step."""
        import socket
        import torch.multiprocessing as mp

        ctx = mp.get_context("spawn")
        for scenario in (
            "count_mismatch_128_vs_129",
            "header_error_128_vs_129",
            "truncated_129_fails_closed",
            "coordinated_skip_129_then_matched_129",
        ):
            with self.subTest(scenario=scenario):
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                results = ctx.Queue()
                mp.spawn(
                    _dcp_prefetch_gloo_worker,
                    args=(port, scenario, results),
                    nprocs=2,
                    join=True,
                )
                by_rank = {
                    row[0]: row for row in (results.get(timeout=5) for _ in range(2))
                }
                if scenario in (
                    "count_mismatch_128_vs_129",
                    "header_error_128_vs_129",
                    "truncated_129_fails_closed",
                ):
                    expected_reason = (
                        "node_exchange_failed"
                        if scenario == "header_error_128_vs_129"
                        else "node_out_of_step"
                    )
                    for rank in (0, 1):
                        (
                            _,
                            sigquits,
                            published_count,
                            aborted,
                            ack_releases,
                            pool_done,
                            reason,
                            released,
                        ) = by_rank[rank]
                        self.assertEqual(sigquits, 1)
                        self.assertEqual(published_count, 0)
                        self.assertTrue(aborted)
                        self.assertFalse(ack_releases)
                        self.assertFalse(pool_done)
                        self.assertEqual(reason, expected_reason)
                        # _abandon_attempt released 0 KV slots and no sidecars.
                        self.assertEqual(released, [(0, None)])
                else:
                    for rank in (0, 1):
                        _, sigquits, pub1, pub2, released_op1_slots = by_rank[rank]
                        self.assertEqual(sigquits, 0)
                        # Clean SKIP (host_indices=None on rank 0): rank 0 frees
                        # 0 slots and rank 1 frees all 516 page-aligned slots.
                        self.assertEqual(released_op1_slots, 0 if rank == 0 else 516)
                        self.assertEqual(released_op1_slots % self.PAGE, 0)
                        self.assertEqual(
                            pub1,
                            [
                                (0, None, None),
                                (0, None, None),
                                (None, 0, None),
                                (None, None, True),
                            ],
                        )
                        self.assertEqual(
                            pub2,
                            [
                                (512, None, None),
                                (516, None, None),
                                (None, 1, None),
                                (None, None, True),
                            ],
                        )

    def test_zero_kv_page_op_exchanges_empty_starts_without_error(self):
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            _DCPNodeExchange,
            _keys_fingerprint,
        )

        ctrl, operation = self._setup()
        operation.hash_value = []
        operation.host_indices = None
        peer_header = [1, 0, _keys_fingerprint([])]
        with _FakeDCPNodeCollectives(peer_header=peer_header) as node:
            status = ctrl._exchange_dcp_node_pages("bg", operation)
        self.assertIs(status, _DCPNodeExchange.READY)
        self.assertEqual(len(node.calls), 1)
        self.assertEqual(list(operation.dcp_node_page_starts.shape), [2, 0])

    def _make_backup_ctrl(self, *, is_leader: bool):
        ctrl = object.__new__(HybridCacheController)
        ctrl.page_size = self.PAGE
        ctrl.storage_page_group = 1
        ctrl.storage_config = SimpleNamespace(is_storage_writer=True)
        ctrl.mla_dcp_node_aggregate = SimpleNamespace(
            is_leader=is_leader, backup_group="dcp_bg"
        )
        ctrl.storage_backend = Mock()
        ctrl.storage_backend.batch_set_v2.return_value = {}
        ctrl.should_backup = lambda transfer: True
        return ctrl

    def test_failed_backup_fence_stops_without_publishing_an_ack(self):
        """A failed node fence must not release staging or start the next PUT."""
        module = "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller"
        for is_leader in (True, False):
            with (
                self.subTest(is_leader=is_leader),
                patch(f"{module}.psutil.Process") as process,
                patch.object(HybridCacheController, "_node_out_of_step", False),
                patch(f"{module}._init_op_trace"),
                _FakeDCPNodeCollectives(peer_starts=[80]),
                patch(
                    "torch.distributed.all_reduce", side_effect=RuntimeError("fence")
                ),
                self.assertLogs(level="ERROR"),
            ):
                ctrl = self._make_backup_ctrl(is_leader=is_leader)
                ctrl.mem_pool_host = SimpleNamespace(
                    layout_lease=contextlib.nullcontext
                )
                ctrl._register_thread_trace_info = Mock()
                ctrl.page_set_func = Mock(return_value=True)
                ctrl.storage_stop_event = Mock()
                ctrl.storage_stop_event.is_set.side_effect = [False, False, True]
                ctrl.backup_queue = Queue()
                ctrl.ack_backup_queue = Queue()
                for start in (0, self.PAGE):
                    ctrl.write_storage(
                        torch.arange(start, start + self.PAGE),
                        [0] * self.PAGE,
                        hash_value=[f"h{start}"],
                    )
                ctrl.backup_thread_func()
                self.assertTrue(ctrl.ack_backup_queue.empty())
                self.assertEqual(ctrl.backup_queue.qsize(), 1)
                self.assertEqual(ctrl.page_set_func.call_count, int(is_leader))
                process.return_value.parent.return_value.send_signal.assert_called_once_with(
                    signal.SIGQUIT
                )

    def test_backup_fences_followers_and_propagates_completed_tokens(self):
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            _keys_fingerprint,
        )

        module = "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller"
        hashes = ["h0", "h1", "h2"]
        fp = _keys_fingerprint(hashes)

        with (
            patch(f"{module}._init_op_trace") as init_trace,
            patch(f"{module}._finish_op_trace") as finish_trace,
        ):
            # Leader writes KV before the post-KV MIN fence; partial write (8 tokens)
            # propagates through the MIN.
            leader = self._make_backup_ctrl(is_leader=True)
            leader_op = SimpleNamespace(
                id="b-leader",
                pool_transfers=[],
                prefix_keys=None,
                hash_value=list(hashes),
                host_indices=torch.arange(8 * self.PAGE, 11 * self.PAGE),
                start_page=6,
                completed_tokens=0,
                dcp_node_page_starts=None,
                pool_storage_result=Mock(),
            )
            with _FakeDCPNodeCollectives(
                peer_header=[1, 3, fp], peer_starts=[80, 84, 88], peer_flag=12
            ) as node:
                leader._page_backup_kv_with_trace = Mock(
                    side_effect=lambda op: (
                        node.calls.append(("kv",)),
                        setattr(op, "completed_tokens", 8),
                    )
                )
                leader._page_backup_with_stable_layout(leader_op)
            self.assertEqual(
                [c[0] for c in node.calls], ["gather", "gather", "kv", "min"]
            )
            self.assertEqual(leader_op.completed_tokens, 8)
            init_trace.assert_called_once()
            finish_trace.assert_called_once()

            # Follower skips KV write, waits at the MIN fence, and receives leader's count.
            follower = self._make_backup_ctrl(is_leader=False)
            follower._page_backup_kv_with_trace = Mock()
            follower_op = SimpleNamespace(
                id="b-follower",
                pool_transfers=[],
                prefix_keys=None,
                hash_value=list(hashes),
                host_indices=torch.arange(20 * self.PAGE, 23 * self.PAGE),
                start_page=6,
                completed_tokens=0,
                dcp_node_page_starts=None,
                pool_storage_result=Mock(),
            )
            with _FakeDCPNodeCollectives(
                peer_header=[1, 3, fp], peer_starts=[32, 36, 40], peer_flag=8
            ) as node:
                follower._page_backup_with_stable_layout(follower_op)
            follower._page_backup_kv_with_trace.assert_not_called()
            self.assertEqual([c[0] for c in node.calls], ["gather", "gather", "min"])
            self.assertEqual(follower_op.completed_tokens, 8)

    def test_backup_skip_and_error_paths_keep_collectives_and_trace_clean(self):
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            _keys_fingerprint,
        )

        module = "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller"
        hashes = ["h0", "h1", "h2"]
        fp = _keys_fingerprint(hashes)

        def make_op(pool_transfers=None):
            return SimpleNamespace(
                id="b-err",
                pool_transfers=[] if pool_transfers is None else pool_transfers,
                prefix_keys=None,
                hash_value=list(hashes),
                host_indices=torch.arange(8 * self.PAGE, 11 * self.PAGE),
                start_page=6,
                completed_tokens=0,
                dcp_node_page_starts=None,
                pool_storage_result=Mock(),
            )

        # 1) Peer skip: leader skips _page_backup_kv_with_trace cleanly and joins MIN.
        with (
            patch(f"{module}._init_op_trace"),
            patch(f"{module}._finish_op_trace") as finish_trace,
            _FakeDCPNodeCollectives(peer_header=[0, 3, fp], peer_flag=0) as node,
        ):
            ctrl = self._make_backup_ctrl(is_leader=True)
            ctrl._page_backup_kv_with_trace = Mock()
            op = make_op()
            ctrl._page_backup_with_stable_layout(op)
        ctrl._page_backup_kv_with_trace.assert_not_called()
        self.assertEqual([c[0] for c in node.calls], ["gather", "min"])
        self.assertEqual(op.completed_tokens, 0)
        finish_trace.assert_called_once()

        # 2) Leader KV write raises: MIN still runs so followers unblock, and trace finishes.
        with (
            patch(f"{module}._init_op_trace"),
            patch(f"{module}._finish_op_trace") as finish_trace,
            _FakeDCPNodeCollectives(
                peer_header=[1, 3, fp], peer_starts=[80, 84, 88], peer_flag=12
            ) as node,
        ):
            ctrl = self._make_backup_ctrl(is_leader=True)
            ctrl._page_backup_kv_with_trace = Mock(side_effect=RuntimeError("kv"))
            with self.assertRaisesRegex(RuntimeError, "kv"):
                ctrl._page_backup_with_stable_layout(make_op())
        self.assertEqual([c[0] for c in node.calls], ["gather", "gather", "min"])
        finish_trace.assert_called_once()

        # 3) Preparation failure (_init_op_trace or should_backup) after page exchange:
        # leader still joins the post-KV MIN fence with 0 tokens so followers do not hang.
        for prep_fail in ("init_trace", "should_backup"):
            with (
                self.subTest(prep_fail=prep_fail),
                patch(
                    f"{module}._init_op_trace",
                    side_effect=(
                        RuntimeError("trace boom") if prep_fail == "init_trace" else None
                    ),
                ),
                patch(f"{module}._finish_op_trace") as finish_trace,
                _FakeDCPNodeCollectives(
                    peer_header=[1, 3, fp], peer_starts=[80, 84, 88], peer_flag=12
                ) as node,
            ):
                ctrl = self._make_backup_ctrl(is_leader=True)
                ctrl._page_backup_kv_with_trace = Mock()
                if prep_fail == "should_backup":
                    ctrl.should_backup = Mock(side_effect=RuntimeError("policy boom"))
                op = make_op(
                    pool_transfers=(
                        [PoolTransfer(name=PoolName.SWA)]
                        if prep_fail == "should_backup"
                        else []
                    )
                )
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    ctrl._page_backup_with_stable_layout(op)
            ctrl._page_backup_kv_with_trace.assert_not_called()
            self.assertEqual([c[0] for c in node.calls], ["gather", "gather", "min"])
            # Leader contributed 0 tokens to the MIN.
            self.assertEqual(node.calls[-1][2], [0])
            if prep_fail == "init_trace":
                finish_trace.assert_called_once()
            else:
                finish_trace.assert_not_called()

        # 4) Preceding KDA cleanup failure in finally cannot bypass the DCP MIN fence.
        with (
            patch(f"{module}._init_op_trace"),
            patch(f"{module}._finish_op_trace") as finish_trace,
            _FakeDCPNodeCollectives(
                peer_header=[1, 3, fp], peer_starts=[80, 84, 88], peer_flag=12
            ) as node,
        ):
            ctrl = self._make_backup_ctrl(is_leader=True)
            ctrl.kda_node_aggregate = SimpleNamespace(is_leader=False, backup_group="kda_bg")
            ctrl._exchange_node_slots = Mock(side_effect=RuntimeError("kda gloo"))
            ctrl._page_backup_kv_with_trace = Mock()
            with self.assertRaisesRegex(RuntimeError, "kda gloo"):
                ctrl._page_backup_with_stable_layout(make_op())
        self.assertEqual([c[0] for c in node.calls], ["gather", "gather", "min"])
        self.assertEqual(node.calls[-1][1], "dcp_bg")
        finish_trace.assert_called_once()

        # 5) Exchange itself fails (header or starts): stops server, skips writes
        # and trailing MIN on the broken group.
        for phase in ("header", "starts"):
            with (
                self.subTest(phase=phase),
                patch(f"{module}._init_op_trace") as init_trace,
                patch(f"{module}._finish_op_trace") as finish_trace,
                patch(f"{module}.psutil.Process") as process,
                patch.object(HybridCacheController, "_node_out_of_step", False),
                _FakeDCPNodeCollectives(
                    peer_header=[1, 3, fp],
                    header_error=(
                        RuntimeError("gloo header") if phase == "header" else None
                    ),
                    starts_error=(
                        RuntimeError("gloo starts") if phase == "starts" else None
                    ),
                ) as node,
                self.assertLogs(level="ERROR"),
            ):
                ctrl = self._make_backup_ctrl(is_leader=True)
                ctrl._page_backup_kv_with_trace = Mock()
                ctrl._page_backup_with_stable_layout(make_op())
            ctrl._page_backup_kv_with_trace.assert_not_called()
            expected_calls = ["gather"] if phase == "header" else ["gather", "gather"]
            self.assertEqual([c[0] for c in node.calls], expected_calls)
            init_trace.assert_not_called()
            finish_trace.assert_not_called()
            process.return_value.parent.return_value.send_signal.assert_called_once_with(
                signal.SIGQUIT
            )

    def test_prefetch_skip_emits_zero_acks_without_backend_or_sidecar_error(self):
        from queue import Queue

        from sglang.srt.mem_cache.hybrid_cache import (
            hybrid_cache_controller as hybrid_cc_module,
        )
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            PrefetchOperation,
            _keys_fingerprint,
        )

        hashes = ["h0", "h1", "h2"]
        fp = _keys_fingerprint(hashes)
        for broken in ("self", "peer"):
            with self.subTest(broken=broken):
                ctrl = object.__new__(HybridCacheController)
                ctrl.page_size = self.PAGE
                ctrl.storage_page_group = 1
                ctrl._dcp_prefetch_halted = False
                ctrl.mla_dcp_node_aggregate = SimpleNamespace(
                    is_leader=True, prefetch_group="dcp_pg"
                )
                ctrl.prefetch_sync_queue = Queue()
                ctrl.page_get_func = Mock(side_effect=AssertionError("must not read"))
                ctrl.storage_backend = Mock()
                op = PrefetchOperation(
                    CacheRequestHandle("req-skip", 1),
                    list(range(len(hashes) * self.PAGE)),
                    pool_transfers=[PoolTransfer(name=PoolName.SWA)],
                    start_page=6,
                )
                op.hash_value = list(hashes)
                op.host_indices = (
                    None
                    if broken == "self"
                    else torch.arange(8 * self.PAGE, 11 * self.PAGE)
                )
                peer_header = [1, 3, fp] if broken == "self" else [0, 3, fp]
                with (
                    _FakeDCPNodeCollectives(peer_header=peer_header) as node,
                    patch.object(hybrid_cc_module.logger, "error") as log_err,
                ):
                    ctrl._page_transfer_with_stable_layout(op)
                # 1 header gather (SKIP) + 1 post-prefetch exit fence on prefetch_group.
                self.assertEqual([c[0] for c in node.calls], ["gather", "min"])
                ctrl.page_get_func.assert_not_called()
                ctrl.storage_backend.batch_get_v2.assert_not_called()
                self.assertEqual(op.skip_reason, "node_peer_skip")
                if broken == "peer":
                    log_err.assert_not_called()
                else:
                    log_err.assert_called_once_with(
                        "MLA DCP node aggregation: missing host_indices for %d page keys.",
                        3,
                    )
                acks = []
                while not ctrl.prefetch_sync_queue.empty():
                    acks.append(ctrl.prefetch_sync_queue.get_nowait())
                # 1 KV batch ack (0 tokens) + 1 sidecar ack ({}).
                self.assertEqual(len(acks), 2)
                self.assertEqual(acks[0].completed_tokens, 0)
                self.assertEqual(acks[1].pool_hits, {})

    def test_buffer_only_alternating_kv_and_mamba_backups_stay_in_step(self):
        """Buffer mode submits KV(+bundled INDEXER) ops and MAMBA-only ops
        separately. With BOTH MLA DCP and KDA node aggregation enabled, every
        op must join both node groups in the same order: KV ops exchange DCP
        page starts and KDA skip tickets; MAMBA-only ops exchange 0 DCP pages
        and KDA slots."""
        import hashlib
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            _keys_fingerprint,
        )

        module = "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller"
        kv_hashes = ["h0", "h1"]
        kv_fp = _keys_fingerprint(kv_hashes)
        empty_fp = _keys_fingerprint([])
        mamba_fp = int.from_bytes(
            hashlib.blake2b(b"h1", digest_size=8).digest(),
            "little",
            signed=True,
        )

        with (
            patch(f"{module}._init_op_trace"),
            patch(f"{module}._finish_op_trace"),
        ):
            for rank in (0, 1):
                with self.subTest(rank=rank):
                    ctrl = self._make_backup_ctrl(is_leader=(rank == 0))
                    ctrl.host_memory_mode = "buffer_only"
                    ctrl.kda_node_aggregate = SimpleNamespace(
                        is_leader=(rank == 1), backup_group="kda_bg"
                    )
                    ctrl.mem_pool_host = SimpleNamespace(
                        entry_map={
                            PoolName.INDEXER: SimpleNamespace(
                                host_pool=SimpleNamespace(host_buffer_read_only=False)
                            )
                        }
                    )
                    ctrl._resolve_sidecar_kv_derived_pool_transfers = (
                        lambda op: None
                    )
                    ctrl._resolve_sidecar_nonkv_derived_pool_transfers = (
                        lambda op: None
                    )
                    ctrl.storage_backend.batch_io_node_aggregated_mamba.return_value = [
                        True
                    ]
                    ctrl._page_backup_kv_with_trace = Mock(
                        side_effect=lambda op: setattr(
                            op, "completed_tokens", len(op.hash_value) * self.PAGE
                        )
                    )

                    kv_op = SimpleNamespace(
                        id="kv-1",
                        pool_transfers=[
                            PoolTransfer(
                                name=PoolName.INDEXER,
                                indices_from_pool=PoolName.KV,
                            )
                        ],
                        prefix_keys=None,
                        hash_value=list(kv_hashes),
                        host_indices=torch.arange(
                            (4 + rank * 10) * self.PAGE,
                            (6 + rank * 10) * self.PAGE,
                        ),
                        start_page=0,
                        completed_tokens=0,
                        dcp_node_page_starts=None,
                        pool_storage_result=Mock(),
                    )
                    mamba_op = SimpleNamespace(
                        id="mamba-1",
                        pool_transfers=[
                            PoolTransfer(
                                name=PoolName.MAMBA,
                                keys=["h1"],
                                host_indices=torch.tensor([4 + rank]),
                            )
                        ],
                        prefix_keys=None,
                        hash_value=[],
                        host_indices=torch.empty(0, dtype=torch.int64),
                        start_page=0,
                        completed_tokens=0,
                        dcp_node_page_starts=None,
                        pool_storage_result=Mock(),
                    )

                    calls = []

                    def fake_gather(out, tensor, group):
                        calls.append(("gather", group, tensor.tolist()))
                        out[rank].copy_(tensor)
                        peer = 1 - rank
                        if group == "dcp_bg":
                            if tensor.numel() == 3:
                                out[peer].copy_(tensor)
                            else:
                                peer_starts = [
                                    (4 + peer * 10) * self.PAGE,
                                    (5 + peer * 10) * self.PAGE,
                                ]
                                out[peer].copy_(
                                    torch.tensor(peer_starts, dtype=tensor.dtype)
                                )
                        else:
                            peer_slot = -1 if int(tensor[0]) < 0 else (4 + peer)
                            out[peer].copy_(
                                torch.tensor(
                                    [peer_slot, int(tensor[1])], dtype=tensor.dtype
                                )
                            )

                    def fake_reduce(tensor, op, group):
                        val = int(tensor.item())
                        calls.append(("min", group, val))
                        if group == "dcp_bg":
                            peer_val = 2 * self.PAGE if val > 0 else 0
                        else:
                            peer_val = 1 if mamba_active[0] else 0
                        tensor.fill_(min(val, peer_val))

                    mamba_active = [False]
                    with (
                        patch("torch.distributed.all_gather", fake_gather),
                        patch("torch.distributed.all_reduce", fake_reduce),
                        patch("torch.distributed.get_world_size", return_value=2),
                    ):
                        ctrl._page_backup_with_stable_layout(kv_op)
                        mamba_active[0] = True
                        ctrl._page_backup_with_stable_layout(mamba_op)

                    self.assertEqual(
                        [(c[0], c[1]) for c in calls],
                        [
                            # KV op: DCP header + starts, KDA skip gather + min, DCP min
                            ("gather", "dcp_bg"),
                            ("gather", "dcp_bg"),
                            ("gather", "kda_bg"),
                            ("min", "kda_bg"),
                            ("min", "dcp_bg"),
                            # MAMBA-only op: DCP 0-page header (no starts gather),
                            # KDA slot gather + min, DCP 0-token min
                            ("gather", "dcp_bg"),
                            ("gather", "kda_bg"),
                            ("min", "kda_bg"),
                            ("min", "dcp_bg"),
                        ],
                    )
                    self.assertEqual(calls[0][2], [1, 2, kv_fp])
                    self.assertEqual(calls[2][2], [-1, 0])
                    self.assertEqual(calls[5][2], [1, 0, empty_fp])
                    self.assertEqual(calls[6][2], [4 + rank, mamba_fp])
                    self.assertEqual(kv_op.completed_tokens, 2 * self.PAGE)
                    self.assertEqual(mamba_op.completed_tokens, 0)
                    if rank == 0:
                        ctrl._page_backup_kv_with_trace.assert_called_once_with(kv_op)
                        # KV op submits bundled INDEXER to batch_set_v2 (no-op in
                        # Mooncake bundle mode); MAMBA-only op skips batch_set_v2.
                        ctrl.storage_backend.batch_set_v2.assert_called_once()
                        ctrl.storage_backend.batch_io_node_aggregated_mamba.assert_not_called()
                    else:
                        ctrl._page_backup_kv_with_trace.assert_not_called()
                        ctrl.storage_backend.batch_set_v2.assert_called_once()
                        ctrl.storage_backend.batch_io_node_aggregated_mamba.assert_called_once()

    def test_buffer_only_abandoned_prefetch_fences_follower_kv_release_on_leader_io(
        self,
    ):
        """In buffer_only mode, abandoning a multi-batch KV prefetch mid-flight
        must keep the follower's untransferred KV/indexer shared memfd pages
        unreleased until the leader's in-flight batch_get_v1 exits, and
        back-to-back queued prefetches (op2 3-page + op3 0-KV-page) must run
        cleanly without cross-thread collective interleaving on prefetch_group."""
        import socket
        import torch.multiprocessing as mp

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        ctx = mp.get_context("spawn")
        results = ctx.Queue()
        mp.spawn(
            _dcp_buffer_only_cancel_gloo_worker,
            args=(port, results),
            nprocs=2,
            join=True,
        )
        by_rank = {
            row[0]: row for row in (results.get(timeout=5) for _ in range(2))
        }
        for rank in (0, 1):
            (
                _,
                ack_before_leader_done,
                abandon_released,
                final_released,
                staged_calls,
                any_aborted,
            ) = by_rank[rank]
            self.assertFalse(ack_before_leader_done)
            self.assertFalse(any_aborted)
            # Real HybridCacheController.append_host_mem_release splits KV slots
            # into 4-token pages and skips KV-derived bundled INDEXER transfers:
            # 128 pages (512 slots) on _abandon_attempt, 1 page (4 slots) after
            # leader batch 2 IO exited and op1's post-prefetch fence completed.
            self.assertEqual(abandon_released, (128, 512))
            self.assertEqual(final_released, (1, 4))
            # Back-to-back op2 (12 tokens) and op3 (0 KV tokens) completed cleanly.
            self.assertEqual(
                staged_calls,
                [
                    ("req-follow", 12, ["g0", "g1", "g2"]),
                    ("req-zero-kv", 0, []),
                ],
            )

    def test_buffer_only_mamba_short_read_and_early_retire_keep_beliefs_and_next_backup_in_step(
        self,
    ):
        """Under buffer_only + MLA DCP + KDA node aggregation + bundled indexer,
        resolving trailing Mamba keys before prefetch_buffer enqueue ensures a
        leader short read, best_effort early retirement, or head-trimmed short
        read invalidates the exact same belief key on every rank so the next
        backup stays in lockstep without SIGQUIT."""
        import socket
        import torch.multiprocessing as mp

        ctx = mp.get_context("spawn")
        for scenario in (
            "short_read",
            "early_retire",
            "head_trimmed_short_read",
        ):
            with self.subTest(scenario=scenario):
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                results = ctx.Queue()
                mp.spawn(
                    _dcp_buffer_only_mamba_short_read_gloo_worker,
                    args=(port, scenario, results),
                    nprocs=2,
                    join=True,
                )
                by_rank = {
                    row[0]: row for row in (results.get(timeout=10) for _ in range(2))
                }
                for rank in (0, 1):
                    (
                        _,
                        keys_before_io,
                        keys_after_io,
                        mamba_still_believed,
                        backup_seq,
                        backup_tokens,
                        sigquits,
                    ) = by_rank[rank]
                    self.assertEqual(keys_before_io, ["h15"])
                    self.assertEqual(keys_after_io, ["h15"])
                    self.assertFalse(mamba_still_believed)
                    self.assertEqual(backup_seq, [16, 0])
                    self.assertEqual(backup_tokens, [64, 0])
                    self.assertEqual(sigquits, 0)

    def test_buffer_only_cancel_and_deferred_flush_waits_for_completed_req_acks(
        self,
    ):
        """When two queued buffer_only prefetches are cancelled while op A is
        reading, buffer_pipeline.is_idle() and Scheduler.is_fully_idle() must
        stay False until both ops drain their final completed_req ACKs, so a
        deferred flush cannot stop storage threads mid-collective."""
        import socket
        import torch.multiprocessing as mp

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        ctx = mp.get_context("spawn")
        results = ctx.Queue()
        mp.spawn(
            _dcp_buffer_only_cancel_deferred_flush_gloo_worker,
            args=(port, results),
            nprocs=2,
            join=True,
        )
        by_rank = {row[0]: row for row in (results.get(timeout=10) for _ in range(2))}
        for rank in (0, 1):
            (
                _,
                idle_after_cancel,
                idle_during_race_window,
                idle_after_a_ack,
                idle_after_all_acks,
                io_alive,
                sync_alive,
                sigquits,
            ) = by_rank[rank]
            self.assertEqual(idle_after_cancel, (False, False))
            self.assertEqual(idle_during_race_window, (False, False))
            self.assertEqual(idle_after_a_ack, (False, False))
            self.assertEqual(idle_after_all_acks, (True, True))
            self.assertFalse(io_alive)
            self.assertFalse(sync_alive)
            self.assertEqual(sigquits, 0)

    def test_buffer_only_paused_flush_drains_completed_req_acks_in_lockstep(self):
        """While paused (in_place and retract, with and without overlap, with
        aggregation on and off), in-flight prefetch I/O must keep immediate and
        deferred flushes blocked, paused lockstep draining must consume already-
        submitted completed_req ACKs without admitting new prefetches, and both
        immediate and deferred flushes must succeed without a resume."""
        import socket
        import torch.multiprocessing as mp

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        ctx = mp.get_context("spawn")
        results = ctx.Queue()
        mp.spawn(
            _dcp_buffer_only_paused_flush_gloo_worker,
            args=(port, results),
            nprocs=2,
            join=True,
        )
        by_rank = {row[0]: row[1] for row in (results.get(timeout=30) for _ in range(2))}
        for rank in (0, 1):
            for outcome in by_rank[rank]:
                (
                    scenario,
                    idle_during_io,
                    blocked_during_io,
                    no_new_admit_during_io,
                    flush_succeeded,
                    no_new_admit_after_drain,
                    still_paused,
                    inflight_after,
                    io_alive,
                    sync_alive,
                    sigquits,
                ) = outcome
                with self.subTest(rank=rank, scenario=scenario):
                    self.assertFalse(idle_during_io)
                    self.assertTrue(blocked_during_io)
                    self.assertTrue(no_new_admit_during_io)
                    self.assertTrue(flush_succeeded)
                    self.assertTrue(no_new_admit_after_drain)
                    self.assertTrue(still_paused)
                    self.assertEqual(inflight_after, 0)
                    self.assertFalse(io_alive)
                    self.assertFalse(sync_alive)
                    self.assertEqual(sigquits, 0)

    def test_pp2_cache_paused_flush_does_not_hang(self):
        """With PP=2 (aggregation flags off), pausing in_place and sending
        /flush_cache on the next tick must not deadlock PP0 before PP1 receives
        the forwarded request; paused check_hicache_events(admit_new_prefetches
        =False) must drain L3/D2H/H2D ACKs, retire zero-hit misses while holding
        live hits until resume, and advance queued buffer_only backups so
        deferred flushes complete without resuming."""
        import socket
        import torch.multiprocessing as mp

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        ctx = mp.get_context("spawn")
        results = ctx.Queue()
        mp.spawn(
            _pp2_cache_paused_flush_gloo_worker,
            args=(port, results),
            nprocs=2,
            join=True,
        )
        by_rank = {row[0]: row for row in (results.get(timeout=30) for _ in range(2))}
        for rank in (0, 1):
            (
                _,
                empty_flush_ok,
                deferred_blocked_during_io,
                inflight_after_drain,
                deferred_flush_ok,
                d2h_drained_on_paused_tick,
                d2h_deferred_flush_ok,
                h2d_blocked_while_unready,
                h2d_drained_on_paused_tick,
                h2d_deferred_flush_ok,
                miss_retired_and_flushed,
                live_hit_preserved_while_paused,
                live_hit_admitted_on_resume,
                buf_paused_backups_flushed_once,
            ) = by_rank[rank]
            with self.subTest(rank=rank):
                self.assertTrue(empty_flush_ok)
                self.assertTrue(deferred_blocked_during_io)
                self.assertEqual(inflight_after_drain, 0)
                self.assertTrue(deferred_flush_ok)
                self.assertTrue(d2h_drained_on_paused_tick)
                self.assertTrue(d2h_deferred_flush_ok)
                self.assertTrue(h2d_blocked_while_unready)
                self.assertTrue(h2d_drained_on_paused_tick)
                self.assertTrue(h2d_deferred_flush_ok)
                self.assertTrue(miss_retired_and_flushed)
                self.assertTrue(live_hit_preserved_while_paused)
                self.assertTrue(live_hit_admitted_on_resume)
                self.assertTrue(buf_paused_backups_flushed_once)


if __name__ == "__main__":
    unittest.main()
