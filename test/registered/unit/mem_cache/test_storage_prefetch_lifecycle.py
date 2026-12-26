"""Staged L3 prefetch lifecycle through the buffer pipeline; no GPU kernels."""

import signal
import tempfile
import threading
import unittest
from array import array
from collections import defaultdict, deque
from datetime import timedelta
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers.cache_controller import HiCacheController, PrefetchAck
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.schedule_batch import split_cached_prefix_by_tier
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
from sglang.srt.multimodal.cache.prefix_identity import (
    MediaCacheSpan,
    MediaPrefixIdentity,
)
from sglang.srt.observability.metrics_collector import (
    SchedulerStats,
    StorageMetricsCollector,
    hicache_diagnostic_metrics_enabled,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks
from sglang.test.tree_slots import index_slots


def _window_hit(req):
    """The one window's ``Req.window_host_hit_lengths`` entry, read off a
    stand-in request."""
    from sglang.srt.managers.req import Req

    return max(Req.window_host_hit_lengths.fget(req).values(), default=0)


register_cpu_ci(est_time=88, suite="base-a-test-cpu")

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
    # The one window slot, by the sub-pool name its hits go by.
    cache.__dict__["_window_slot_sub_pools"] = {ComponentType.SWA: "swa"}
    cache.storage_prefetch_retries = StoragePrefetchRetries()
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
    # Backup-retry state reset() sets; read by the tick of #47626 (inert here).
    cache._host_capacity_backup_retries = {}
    cache._backup_write_specs = {}
    cache.tree_components = []
    cache.components = {}
    index_slots(cache, cache.components)
    cache.prefetch_threshold = 2
    cache._build_sidecar_transfers = Mock(return_value=[])
    cache.supports_swa = lambda: True
    cache.evict_for_alloc = Mock()
    cache.token_to_kv_pool_allocator = SimpleNamespace(
        full_available_size=Mock(return_value=100), pools_share_memory=False
    )
    cc = HybridCacheController.__new__(HybridCacheController)
    # Worker-thread state __init__ sets; read by the tick of #47617 (inert here, no workers started).
    cc.storage_stop_event = threading.Event()
    cc._storage_worker_failures = {}
    cc.prefetch_thread = cc.prefetch_io_aux_thread = None
    cc.prefetch_sync_thread = cc.backup_thread = None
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
    pipeline._further_window_components = ()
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
        bidir_prefix_len=-1,
        kv=ReqKvInfo(cache_protected_len=2),
        extra_key=None,
        cache_salt=None,
        _user_cache_salt=None,
        host_hit_length=0,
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
    cache.prefetch_storage_kv_end_by_reqid = {}
    cache.enable_storage_metrics = False
    cache.enable_diagnostic_metrics = False
    cache.storage_metrics_collector = None
    cache.storage_prefetch_retries = StoragePrefetchRetries()
    cache._storage_prefetch_wait = {}
    cache._prefetch_outcome_stats = defaultdict(int)
    # Backup-retry state reset() sets; read by the tick of #47626 (inert here).
    cache._host_capacity_backup_retries = {}
    cache._backup_write_specs = {}
    cache._storage_prefetch_hit_remaining_by_reqid = {}
    cache._record_storage_prefetch_hit = Mock()
    cache.revoke_pending_prefetch = Mock()
    cache.buffer_pipeline = SimpleNamespace(pending_hit_allocs=deque())
    cache.cache_controller = SimpleNamespace(
        dead_storage_workers=lambda: [],
        prefetch_hit_queue=Queue(),
        ack_prefetch_queue=Queue(),
        ack_backup_queue=Queue(),
        host_mem_release_queue=Queue(),
        extra_host_mem_release_queues={},
    )
    cache.ongoing_prefetch = {}
    return cache


def _terminated_query(cache, rid, hit_tokens):
    handle = CacheRequestHandle(rid, 0)
    operation = SimpleNamespace(
        request_id=rid,
        handle=handle,
        storage_hit_count=hit_tokens,
        storage_start=0,
        query_storage_kv_end=None,
        stats_requested_tokens=8,
        all_hash_values=None,
        deadline_expired=False,
        is_terminated=lambda: True,
    )
    cache.ongoing_prefetch[handle] = _OngoingPrefetch(
        0, RadixKey(array("q", range(8))), None, operation, None, {}
    )
    cache.cache_controller.prefetch_hit_queue.put(operation)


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


def _arm_tick(cache, sync_counts=False):
    """Let check_hicache_events run on the CPU fixture: the drains are
    stubbed, the deadline vote and the polls are real. With sync_counts the
    ready-count sync is real too (gloo path, empty queues), so its piggybacked
    live-prefetch digest check runs."""
    cache.pp_size = 1
    cache.enable_storage = True
    cache._bound_async_work = Mock()
    cache.flush_pending_backups = Mock()
    if sync_counts:
        cc = cache.cache_controller
        cache.tree_core.write_back_duplicate_reclaim_digest = 0
        cache._shm_count_exchange = lambda: None
        cc.ack_write_queue = []
        cc.ack_load_queue = []
        for name in (
            "prefetch_hit_queue",
            "ack_prefetch_queue",
            "ack_backup_queue",
            "host_mem_release_queue",
        ):
            setattr(cc, name, Queue())
        cc.extra_host_mem_release_queues = {}
    else:
        cache._sync_hicache_ready_counts = Mock(return_value=(0, 0, (0, 0, 0, 0), ()))
    cache.writing_check = Mock()
    cache.loading_check = Mock()
    cache._drain_storage_control_queues_impl = Mock()


def _counting_all_reduce(reduces):
    """Records each collective's agreed (post-reduce) value and op."""

    def all_reduce(tensor, op):
        torch.distributed.all_reduce(tensor, op=op)
        reduces.append((tensor.tolist(), op))

    return all_reduce


def _assert_ranks_agree(snapshot):
    snapshots = [None, None]
    torch.distributed.all_gather_object(snapshots, snapshot)
    assert snapshots[0] == snapshots[1], snapshots


def _two_rank_divergent_live_sets(rank, rendezvous):
    """The #30760 shape after a verdict: a True poll retires per rank, so a
    rank that left the admission loop early holds one more live prefetch than
    its peer. The next tick must raise on both ranks at the ready-count sync
    instead of voting on tensors of different length (a hang until the gloo
    timeout)."""
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        cache, _ = _timeout_fixture()
        _arm_tick(cache, sync_counts=True)
        reduces = []
        cache._all_reduce = _counting_all_reduce(reduces)
        other = CacheRequestHandle("r1", 0)
        cache.prefetch_from_storage(other, 0, list(range(8)))
        handles = [_REQ, other]
        min_op, max_op = torch.distributed.ReduceOp.MIN, torch.distributed.ReduceOp.MAX
        with patch("time.perf_counter", return_value=100.0):
            for handle in handles:
                assert not cache.check_prefetch_progress(handle)
        with patch("time.perf_counter", return_value=103.0):
            cache.check_hicache_events()
            assert [op for _, op in reduces] == [min_op, max_op], reduces
            assert reduces[1][0] == [1, 1], reduces
            # Rank 1 trips batch_is_full after one request; rank 0 polls both.
            for handle in handles[: 2 - rank]:
                assert cache.check_prefetch_progress(handle)
            assert len(cache.ongoing_prefetch) == rank
            try:
                cache.check_hicache_events()
            except AssertionError as error:
                outcome = "diverged" in str(error)
            else:
                outcome = "no raise"
        # Same tick, every rank: the sync raised before any vote was issued.
        _assert_ranks_agree((outcome, [op for _, op in reduces]))
        assert outcome is True
        assert [op for _, op in reduces] == [min_op, max_op, min_op]
    finally:
        torch.distributed.destroy_process_group()


class TestWaitingStorageSpan(unittest.TestCase):
    def test_media_identity_survives_prefetch_trim_and_staging(self):
        cache, pipeline, req = _staged_fixture(full_match=4)
        pipeline.staged_prefetches.clear()
        identity = MediaPrefixIdentity.from_spans(
            [MediaCacheSpan(1, 2, bytes(32)), MediaCacheSpan(6, 7, bytes([1]) * 32)]
        )
        cache.prefetch_from_storage(
            _REQ,
            0,
            list(range(2, 8)),
            matched_prefix_tokens=[0, 1],
            media_identity=identity,
        )
        info = cache.ongoing_prefetch[_REQ]
        self.assertEqual(info.prefetch_key.media_identity, identity.slice(2, 8))
        self.assertEqual(
            pipeline.prefetch_prefix_key(_REQ).media_identity, identity.slice(0, 2)
        )
        operation = info.operation
        # Use the real trim path: the retained suffix must keep prior media history.
        operation.hash_value = ["a", "b", "c"]
        operation.all_hash_values = list(operation.hash_value)
        info, hit_tokens, _ = cache._trim_buffer_prefetch_full_head(
            _REQ, info, operation, 4, 6
        )
        self.assertEqual(info.prefetch_key.media_identity, identity.slice(4, 8))
        self.assertEqual(
            pipeline.prefetch_prefix_key(_REQ).media_identity, identity.slice(0, 4)
        )
        info = info._replace(host_indices=torch.arange(4))
        staged = pipeline._build_staged_prefetch(
            _REQ,
            info,
            list(range(4)),
            hit_tokens,
            ["b", "c"],
            [],
            4,
            media_identity=identity,
        )
        self.assertEqual(staged.media_identity, identity)
        pipeline.staged_prefetches[_REQ] = staged
        self.assertTrue(pipeline.prepare_staged_prefetch(req))
        matched_key = cache.tree_core.match_full_device_prefix.call_args.args[0]
        self.assertEqual(matched_key.media_identity, identity)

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


class TestStoragePrefetchTimeout(unittest.TestCase):
    def test_polls_never_reduce_and_the_tick_votes_once(self):
        """N waiting requests polled in one pass issue no collective; the tick
        issues exactly one MAX vote packed over every live prefetch, and only
        that vote can expire a request, however late its poll."""
        cache, _ = _timeout_fixture()
        polled = [_REQ] + [CacheRequestHandle(f"r{i}", 0) for i in range(1, 4)]
        never_polled = CacheRequestHandle("parked", 0)
        for handle in polled[1:] + [never_polled]:
            cache.prefetch_from_storage(handle, 0, list(range(8)))
        _arm_tick(cache)
        reduces = []
        cache._all_reduce = lambda tensor, op: reduces.append((tensor.tolist(), op))
        max_op = torch.distributed.ReduceOp.MAX

        with patch("time.perf_counter", return_value=100.0):
            for handle in polled:
                self.assertFalse(cache.check_prefetch_progress(handle))
        self.assertEqual(reduces, [])
        with patch("time.perf_counter", return_value=100.5):
            cache.check_hicache_events()
        self.assertEqual(reduces, [([0, 0, 0, 0, 0], max_op)])

        # Budget 1.0 + 4 pages * 0.25 is long spent, yet a poll cannot cut.
        with patch("time.perf_counter", return_value=200.0):
            for handle in polled:
                self.assertFalse(cache.check_prefetch_progress(handle))
            self.assertEqual(len(reduces), 1)
            cache.check_hicache_events()
            # A wait that never started (no blocked poll) contributes 0.
            self.assertEqual(reduces[1], ([1, 1, 1, 1, 0], max_op))
            # The vote terminates (the worker and the hit drain stop spending
            # on the span); the poll retires, with the deadline reason.
            self.assertFalse(
                cache.ongoing_prefetch[never_polled].operation.is_terminated()
            )
            for handle in polled:
                self.assertTrue(cache._storage_prefetch_wait[handle].expired)
                self.assertTrue(
                    cache.ongoing_prefetch[handle].operation.is_terminated()
                )
                self.assertTrue(cache.check_prefetch_progress(handle))
        self.assertEqual(list(cache.ongoing_prefetch), [never_polled])
        self.assertEqual(cache.storage_prefetch_retries._pending, {})
        self.assertEqual(len(reduces), 2)

        # The other policies never vote, and no live prefetch means no collective.
        for policy in ("best_effort", "wait_complete"):
            cache.prefetch_stop_policy = policy
            cache.check_hicache_events()
        cache.prefetch_stop_policy = "timeout"
        cache.ongoing_prefetch.clear()
        cache.check_hicache_events()
        self.assertEqual(len(reduces), 2)

    def test_divergent_live_prefetch_sets_raise_on_every_rank_in_the_same_tick(
        self,
    ):
        """Uneven polls after a verdict leave the ranks with different live
        prefetch sets; the next tick's ready-count sync fails loud on both
        ranks before the vote could be issued with mismatched lengths."""
        with tempfile.TemporaryDirectory() as tmpdir:
            fork_ranks(
                _two_rank_divergent_live_sets, args=(f"{tmpdir}/gloo",), nprocs=2
            )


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
                cache.kda_l3_stats = None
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

    def test_next_pass_uses_fresh_joint_match(self):
        cache, pipeline, req = _staged_fixture(full_match=8)
        self.assertTrue(cache.buffer_pipeline.prepare_staged_prefetch(req))
        self.assertEqual(
            (
                req.host_hit_length,
                _window_hit(req),
            ),
            (0, 4),
        )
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
        self.assertEqual(
            (
                req.host_hit_length,
                _window_hit(req),
            ),
            (0, 0),
        )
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
                pipeline.set_prefix_ctx(req.cache_request_handle, [0, 1])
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
        self.assertEqual(
            (
                req.host_hit_length,
                _window_hit(req),
            ),
            (6, 4),
        )

        # Tree changes occur while queued, before the next preparation pass.
        cache.tree_core.match_full_device_prefix.return_value = (6, 1, 6)
        req.prefix_len = 2
        self.assertTrue(cache.buffer_pipeline.prepare_staged_prefetch(req))
        self.assertEqual(
            (
                req.host_hit_length,
                _window_hit(req),
            ),
            (2, 4),
        )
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
        _terminated_query(cache, "miss", hit_tokens=0)
        _terminated_query(cache, "short", hit_tokens=2)
        cache._drain_storage_control_queues_impl(
            n_storage_hit=2,
            n_ack_prefetch=0,
            n_backup=0,
            n_release=0,
            extra_release_counts={},
            log_metrics=False,
        )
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
        handle = CacheRequestHandle("unservable", 0)
        operation = SimpleNamespace(
            request_id="unservable",
            handle=handle,
            storage_hit_count=6,
            storage_start=0,
            query_storage_kv_end=None,
            stats_requested_tokens=8,
            is_terminated=lambda: False,
            all_hash_values=None,
            deadline_expired=False,
        )
        cache.ongoing_prefetch[handle] = _OngoingPrefetch(
            0, RadixKey(array("q", range(8))), None, operation, None, {}
        )
        cache.buffer_pipeline.try_lock_anchor = Mock(return_value=("unservable", 2))
        cache.cache_controller.prefetch_rate_limited = lambda: False
        cache.cache_controller.prefetch_hit_queue.put(operation)
        cache._storage_prefetch_hit_remaining_by_reqid[handle] = 6
        cache.storage_metrics_collector = Mock()
        cache._drain_storage_control_queues_impl(
            n_storage_hit=1,
            n_ack_prefetch=0,
            n_backup=0,
            n_release=0,
            extra_release_counts={},
            log_metrics=False,
        )
        stats = cache._prefetch_outcome_stats
        self.assertEqual(
            (stats["declined_unservable_prefix"], stats["declined_anchor_lost"]),
            (1, 0),
        )
        self.assertEqual(list(cache.buffer_pipeline.pending_hit_allocs), [])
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
        ctrl.storage_stop_event = threading.Event()
        ctrl.prefetch_completion_sync_groups = []
        pools = [PoolName.KV, PoolName.MAMBA]
        ctrl.mem_pool_host = SimpleNamespace(entry_map=dict.fromkeys(pools))
        ctrl._host_pool_schemas = []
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
            operation=None,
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
        ctrl.storage_stop_event = threading.Event()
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
        operation = SimpleNamespace(
            request_id="r",
            kv_event_metadata=None,
            is_terminated=lambda: False,
            hash_value=["h0", "h1"],
            skip_reason=None,
            pool_transfers=[mamba],
            prefix_keys=None,
            sidecar_hash_values=None,
            sidecar_hit_pages=0,
            sidecar_ts=None,
            start_page=0,
            storage_plans=None,
        )
        return ctrl, operation

    def test_leader_reads_one_object_with_every_rank_slot(self):
        ctrl, operation = self._setup()
        with _FakeNodeCollectives() as node:
            pool_hits = ctrl._read_sidecar_pool_hits(operation, 2)
        self.assertEqual(len(node.calls), 1)
        args = ctrl.storage_backend.batch_io_node_aggregated_mamba.call_args
        self.assertEqual(args.args[1], [[3, 5]])
        self.assertEqual(pool_hits, {PoolName.MAMBA: 1})

    def test_peer_skip_stops_leader_io_and_reports_no_mamba_hit(self):
        """A peer without a slot cannot receive the leader's write into its
        share, so the leader must not read the node object and the node must
        report a Mamba miss instead of restoring stale state on that rank."""
        ctrl, operation = self._setup()
        with _FakeNodeCollectives(peer_ticket=[-1, 0]) as node:
            pool_hits = ctrl._read_sidecar_pool_hits(operation, 2)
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
            pool_hits = ctrl._read_sidecar_pool_hits(operation, 2)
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
                    ctrl._read_sidecar_pool_hits(operation, 2), {PoolName.MAMBA: 0}
                )
        self.assertEqual(len(logs.records), 1)
        send_signal.assert_called_once_with(signal.SIGQUIT)

    def test_locally_skipped_rank_still_joins_the_exchange(self):
        """A rank whose KV read fell short must still run the exchange once,
        or its node peers block in the collective forever."""
        ctrl, operation = self._setup()
        with _FakeNodeCollectives() as node:
            pool_hits = ctrl._read_sidecar_pool_hits(operation, 1)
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
                ctrl._read_sidecar_pool_hits(operation, 2)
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
                ctrl._read_sidecar_pool_hits(operation, 2)
        self.assertEqual([c[2] for c in node.calls], [[-1, 0]])


class TestKDANodeAggregatedBackup(CustomTestCase):
    def _setup(self):
        """Node rank 0 = TP0: a KDA follower that also writes the MLA KV."""
        ctrl = object.__new__(HybridCacheController)
        ctrl.storage_stop_event = threading.Event()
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
            kv_event_metadata=None,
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
        ctrl.storage_stop_event = threading.Event()
        ctrl.host_memory_mode = "buffer_only"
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
            kv_event_metadata=None,
            id="kv-1",
            pool_transfers=[],
            prefix_keys=None,
            hash_value=["h0", "h1"],
            start_page=0,
            pool_storage_result=Mock(),
        )
        mamba_op = SimpleNamespace(
            kv_event_metadata=None,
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
            append_host_mem_release=lambda host_indices=None, extra_pools=None: (
                released.append((host_indices, extra_pools))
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
            pending_hit_allocs=[],
        )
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


class TestStorageKvEndBranchCheckpoint(CustomTestCase):
    def _make_cache_for_prefetch_result(self, *, page_size=64, dropped=False):
        cache = Mock()
        cache.page_size = page_size
        cache.enable_storage_metrics = False
        cache.buffer_pipeline = None
        cache.kda_l3_stats = None
        cache._heals_storage_swa_gap = False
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
        from sglang.srt.managers.req import Req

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
        req.load_back_refusals = 0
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

    def test_parked_superseded_op_does_not_revoke_retry(self):
        """A parked hit from an earlier attempt must not revoke a newer retry
        installed under the same handle."""
        cache = _hit_drain_fixture()
        cache.host_memory_mode = "buffer_only"
        handle = CacheRequestHandle("parked_after_retry", 0)
        stale_op = SimpleNamespace(
            request_id=handle.rid,
            handle=handle,
            storage_start=0,
            storage_hit_count=8,
            is_terminated=lambda: True,
        )
        new_op = SimpleNamespace(
            request_id=handle.rid,
            handle=handle,
            storage_start=0,
            storage_hit_count=0,
            is_terminated=lambda: False,
        )
        cache.buffer_pipeline = SimpleNamespace(pending_hit_allocs=deque([stale_op]))
        cache.ongoing_prefetch[handle] = _OngoingPrefetch(
            0, RadixKey(array("q", range(8))), None, new_op, None, {}
        )

        cache._drain_storage_control_queues_impl(
            n_storage_hit=0,
            n_ack_prefetch=0,
            n_backup=0,
            n_release=0,
            extra_release_counts={},
            log_metrics=False,
        )

        self.assertFalse(cache.buffer_pipeline.pending_hit_allocs)
        cache.revoke_pending_prefetch.assert_not_called()
        self.assertIs(cache.ongoing_prefetch[handle].operation, new_op)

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
        from sglang.srt.managers import req as req_module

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
                    patch.object(
                        req_module, "match_kv_cache", return_value=match_result
                    ),
                    patch.object(req_module, "mamba_checkpoint_grid", return_value=512),
                ):
                    req.init_next_round_input(tree_cache)
                self.assertEqual(req.mamba_branching_seqlen, expected)

    def test_base_prefix_cache_default_and_retract_clear_storage_kv_end(self):
        """Non-unified caches must return None by default, and retraction must
        clear any prior L3 KV-end hint."""
        self.assertIsNone(BasePrefixCache.pop_prefetch_storage_kv_end(object(), _REQ))

        from sglang.srt.managers.req import Req

        req = Req.__new__(Req)
        req.external_cache_store_start = None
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
        ctrl.mem_pool_host = SimpleNamespace(
            entry_map={PoolName.KV: object(), PoolName.MAMBA: object()}
        )
        ctrl._host_pool_schemas = []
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
                    + sorted(ctrl.mem_pool_host.entry_map).index(PoolName.KV)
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
        pipeline._swa_component = None
        pipeline._further_window_components = ()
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
        ctrl.mem_pool_host = SimpleNamespace(
            entry_map={PoolName.KV: object(), PoolName.MAMBA: object()}
        )
        ctrl._host_pool_schemas = []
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
                        "sglang.srt.managers.req.match_kv_cache",
                        return_value=match,
                    ),
                    patch(
                        "sglang.srt.managers.req.mamba_checkpoint_grid",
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


if __name__ == "__main__":
    unittest.main()
