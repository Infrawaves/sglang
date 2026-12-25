"""PP1 buffer-only query/IO ordering and staging ownership on CPU."""

import tempfile
import threading
import unittest
from collections import defaultdict
from datetime import timedelta
from queue import Queue
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.hicache_hook import (
    handle_hicache,
    handle_hicache_ratio_default,
)
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.buffer_mode.pipeline import BufferModePipeline
from sglang.srt.mem_cache.buffer_mode.prefetch_ticket import LocalPrefetchWindow
from sglang.srt.mem_cache.buffer_mode.storage_existence_cache import (
    StorageExistenceCache,
)
from sglang.srt.mem_cache.hicache_storage import (
    PoolName,
    PoolTransferResult,
    SidecarPoolSpec,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.memory_pool_host import LogicalHostPool
from sglang.srt.mem_cache.pool_host import HostPoolGroup, PoolEntry
from sglang.srt.mem_cache.storage_prefetch import StoragePrefetchRetries
from sglang.srt.mem_cache.unified_cache.components import ComponentType, MambaComponent
from sglang.srt.mem_cache.unified_cache.storage_attachment import StorageAttachment
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class _Storage:
    pages = (1, 2)
    sidecar_ok = True

    def batch_exists_v2(self, keys, pools, extra):
        return PoolTransferResult(
            kv_hit_pages=max(self.pages, default=0),
            extra_pool_hit_pages={PoolName.KV: len(keys)},
            restorable_prefix_pages=list(self.pages),
        )

    def batch_get_v1(self, keys, indices, extra):
        return [True] * len(keys)

    def batch_get_v2(self, transfers, extra_info):
        return {
            t.name: [t.name != PoolName.MAMBA or self.sidecar_ok] * len(t.keys)
            for t in transfers
        }


class _Harness:
    """Use real query, transfer, ACK and scheduler drains, one FIFO at a time."""

    def __init__(self, group=None, *, kv_size=1024):
        self.cc = cc = HybridCacheController.__new__(HybridCacheController)
        cc.page_size = cc.prefetch_threshold = 4
        cc.storage_page_group = 1
        cc.storage_backend_type = "mooncake"
        cc.storage_backend = _Storage()
        cc.page_get_func = cc._page_get_zero_copy
        cc.host_memory_mode = "buffer_only"
        cc.pp_prefetch_command_group = None
        cc.pp_prefetch_decisions = {}
        cc.prefetch_hits_sync_groups = cc.prefetch_completion_sync_groups = (
            [] if group is None else [group]
        )
        cc.prefetch_queue = Queue()
        cc.prefetch_buffer = Queue()
        cc.prefetch_hit_queue = Queue()
        cc.prefetch_sync_queue = Queue()
        cc.ack_prefetch_queue = Queue()
        cc.ack_backup_queue = Queue()
        cc.host_mem_release_queue = Queue()
        cc.prefetch_tokens_occupied = 0
        cc.prefetch_capacity_limit = 900
        cc.host_write_staged_tokens_fn = None
        cc.enable_diagnostic_metrics = False
        self.kv = LogicalHostPool(kv_size, 4)
        self.mamba = LogicalHostPool(128, 1)
        cc.mem_pool_host = HostPoolGroup(
            [
                PoolEntry(
                    PoolName.KV, self.kv, None, int, is_primary_index_anchor=True
                ),
                PoolEntry(PoolName.MAMBA, self.mamba, None, int),
            ]
        )
        cc._init_extra_host_mem_release_queues()
        self.cache = cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.tree_core = SimpleNamespace(
            page_size=4, is_eagle=False, enable_storage=True
        )
        cache.cache_controller = cc
        cache.host_memory_mode = "buffer_only"
        cache.prefetch_threshold = 4
        cache.prefetch_stop_policy = "wait_complete"
        cache.storage_prefetch_retries = StoragePrefetchRetries()
        cache.storage_existence_cache = StorageExistenceCache()
        mamba = MambaComponent.__new__(MambaComponent)
        mamba.cache = cache
        mamba._mamba_pool_host = self.mamba
        cache.components = {ComponentType.MAMBA: mamba}
        cache.tree_components = list(cache.components)
        cache._components_tuple = (mamba,)
        cache._family_slot_ids = {}
        cache.sidecar_pool_specs = [
            SidecarPoolSpec(PoolName.INDEXER, PoolName.KV),
            SidecarPoolSpec(PoolName.DRAFT, PoolName.KV),
        ]
        cache.tree_core.prefetch_anchor_info = lambda node: (None, None)
        cache.tree_core.build_hicache_transfers = (
            lambda ct, node, phase, **kwargs: mamba.build_hicache_transfers(
                None, phase, **kwargs
            )
        )
        cache.tree_core.match_full_device_prefix = lambda key: (0, 0, 0)
        cache.tree_core.match_prefix = lambda params: SimpleNamespace(
            cache_actions=[], device_prefix_len=0
        )
        cache.session = SimpleNamespace(try_match_prefix=lambda params: None)
        cache.disable = False
        cache.linker = None
        cache.enable_storage_metrics = False
        cache.enable_diagnostic_metrics = False
        cache.storage_metrics_collector = None
        cache.pp_rank, cache.pp_size = 0, 1
        cache.tp_group, cache.tp_world_size = group, 1 if group is None else 2
        cache.attn_cp_group = cache.attn_tp_group = None
        cache._storage_prefetch_wait = {}
        cache._prefetch_outcome_stats = defaultdict(int)
        cache._storage_prefetch_hit_remaining_by_reqid = {}
        cache.prefetch_loaded_tokens_by_reqid = {}
        cache.prefetch_loaded_storage_start_by_reqid = {}
        cache.prefetch_storage_kv_end_by_reqid = {}
        cache.ongoing_prefetch = {}
        cache.token_to_kv_pool_allocator = SimpleNamespace(size_full=4096)
        self.pipeline = cache.buffer_pipeline = BufferModePipeline(cache, None, 4096)
        self.pipeline.local_prefetch = cc.local_prefetch = LocalPrefetchWindow(
            cc, self.pipeline
        )

    def submit(self, rid="a", prefix=None):
        handle = CacheRequestHandle(rid, 0)
        self.cache.prefetch_from_storage(
            handle, 0, list(range(12)), matched_prefix_tokens=prefix
        )
        return self.cache.ongoing_prefetch[handle].operation

    def query(self):
        cc = self.cc
        cc.storage_stop_event = SimpleNamespace(is_set=cc.prefetch_queue.empty)
        # Stand in for the platform-specific native hash extension.
        with patch(
            "sglang.srt.mem_cache.utils.get_native_hash",
            return_value=["h1", "h2", "h3"],
        ):
            cc.prefetch_thread_func()

    def transfer(self):
        cc = self.cc
        cc.storage_stop_event = SimpleNamespace(is_set=cc.prefetch_buffer.empty)
        cc.prefetch_io_aux_func()
        cc.storage_stop_event = SimpleNamespace(is_set=cc.prefetch_sync_queue.empty)
        cc.prefetch_sync_thread_func()

    def drain(self):
        self.cache.drain_storage_control_queues()


def _rank_worker(rank, path):
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        group = torch.distributed.group.WORLD
        # Same hits on both ranks. Rank 1 can only fit the second hit (or
        # has no Mamba slot). Neither rank may dispatch a different read.
        for skew in ("kv", "mamba", "blocked"):
            h = _Harness(group)
            h.cc.enable_diagnostic_metrics = True
            held = None
            used = 888
            if rank and skew == "kv":
                used = 892
            if rank and skew == "blocked":
                used = 900
            if rank and skew == "mamba":
                held = h.mamba.alloc(h.mamba.size)
            occupied = h.kv.alloc(used)
            h.cc.prefetch_tokens_occupied = used
            h.cc.storage_backend.pages = (1, 2, 3)
            a = h.submit("large")
            h.query()
            h.cc.storage_backend.pages = (1, 2)
            b = h.submit("small")
            h.query()
            assert (a.storage_hit_count, b.storage_hit_count) == (12, 8)
            assert a.query_rank_spread == b.query_rank_spread == 0
            assert h.cc.prefetch_buffer.empty(), (skew, rank)
            h.drain()
            if skew == "kv":
                assert list(h.cc.prefetch_buffer.queue) == [a]
            else:
                assert h.cc.prefetch_buffer.empty()
            if held is not None:
                h.mamba.free(held)
            h.kv.free(occupied)
            h.cc.prefetch_tokens_occupied -= used
            h.drain()
            assert list(h.cc.prefetch_buffer.queue) == [a, b]
            h.transfer()
            h.drain()
            for op in (a, b):
                assert h.pipeline.release_staged_hold(op.handle)
            assert h.cc.prefetch_tokens_occupied == 0
            assert h.kv.available_size() == h.kv.size
            assert h.mamba.available_size() == h.mamba.size

        # Simulate a final ACK reaching the second scheduler after the
        # admission snapshot. The first rank must not admit one step early.
        h = _Harness(group)
        op = h.submit("late_ack")
        h.query()
        h.transfer()
        if rank:
            pending = [
                h.cc.ack_prefetch_queue.get_nowait()
                for _ in range(h.cc.ack_prefetch_queue.qsize())
            ]
            assert pending[-1].completed_req
            for ack in pending[:-1]:
                h.cc.ack_prefetch_queue.put(ack)
        h.cache.drain_prefetch_before_admission()
        assert not h.cache.check_prefetch_progress(op.handle)
        if rank:
            h.cc.ack_prefetch_queue.put(pending[-1])
        h.cache.drain_prefetch_before_admission()
        assert h.cache.check_prefetch_progress(op.handle)
        assert h.pipeline.release_staged_hold(op.handle)
        assert h.cc.prefetch_tokens_occupied == 0

        h = _Harness(group)
        h.cc.storage_backend.pages = (1, 3) if rank == 0 else (1, 2)
        op = h.submit()
        h.query()
        # Page two is absent on rank zero. Both ranks must bind exactly one
        # page even though the MIN of their longest prefixes would be two.
        assert op.host_indices.tolist() == [0, 1, 2, 3]
        h.cc.storage_backend.sidecar_ok = rank == 0
        h.transfer()
        h.drain()
        h.drain()
        assert not h.pipeline.staged_prefetches
        assert h.kv.available_size() == h.kv.size
        assert h.mamba.available_size() == h.mamba.size
        assert h.cc.prefetch_tokens_occupied == 0
    finally:
        torch.distributed.destroy_process_group()


class TestLocalPrefetchTicket(CustomTestCase):
    def setUp(self):
        self.h = _Harness()

    def assert_reclaimed(self):
        h = self.h
        h.cache.drain_storage_control_queues_local()
        self.assertEqual(h.cc.prefetch_tokens_occupied, 0)
        self.assertTrue(h.pipeline.is_idle())
        self.assertFalse(h.cache.ongoing_prefetch)
        for pool in (h.kv, h.mamba):
            self.assertEqual(pool.available_size(), pool.size)
            self.assertEqual(
                sorted(pool.alloc(pool.size).tolist()), list(range(pool.size))
            )

    def test_io_precedes_poll_but_only_drain_publishes_storage(self):
        h = self.h
        a, b = h.submit(), h.submit("b")
        h.query()
        self.assertEqual(h.cc.prefetch_buffer.qsize(), 2)
        self.assertEqual(a.host_indices.tolist(), list(range(8)))
        # Each query has a private reservation until its result is drained.
        self.assertEqual(b.host_indices.tolist(), list(range(12, 20)))
        self.assertIs(a.pool_transfers[1].host_indices, a.host_indices)
        h.transfer()
        self.assertIsNone(h.cache.waiting_storage_span(a.handle))
        self.assertIsNone(h.cache.get_prefetch_prefix_hint(a.handle))
        self.assertFalse(h.cache.check_prefetch_progress(a.handle))
        h.drain()
        self.assertTrue(h.cc.prefetch_buffer.empty())
        self.assertEqual(h.cc.prefetch_tokens_occupied, 16)
        self.assertEqual(h.mamba.available_size(), h.mamba.size - 2)
        for op in (a, b):
            staged = h.pipeline.staged_prefetches[op.handle]
            self.assertEqual(staged.num_tokens, 8)
            self.assertEqual(staged.aux_xfers[0].keys, ["h2"])
            self.assertEqual(h.cache.prefetch_storage_kv_end_by_reqid[op.handle], 12)
            h.pipeline.release_staged_hold(op.handle)
        self.assert_reclaimed()

    def test_eight_reads_can_finish_before_the_first_scheduler_poll(self):
        """A burst fits the ticket limit. The ninth read must wait its turn."""
        self.h = h = _Harness(kv_size=2048)
        burst = [h.submit(str(i)) for i in range(8)]
        tail = h.submit("tail")
        h.query()
        self.assertEqual(list(h.cc.prefetch_buffer.queue), burst)
        h.transfer()
        h.cache.drain_prefetch_before_admission()
        self.assertEqual(list(h.cc.prefetch_buffer.queue), [tail])
        self.assertFalse(h.cache.check_prefetch_progress(tail.handle))
        for op in burst:
            self.assertTrue(h.cache.check_prefetch_progress(op.handle))
            self.assertTrue(h.pipeline.release_staged_hold(op.handle))
        h.transfer()
        h.drain()
        self.assertTrue(h.pipeline.release_staged_hold(tail.handle))
        self.assert_reclaimed()

    def test_abort_between_worker_grant_and_poll_then_reuse_handle(self):
        h = self.h
        old = h.submit()
        h.query()
        h.cache._abandon_attempt(old.handle)
        self.assertFalse(h.pipeline.is_idle())
        new = h.submit()
        h.query()
        h.drain()
        self.assertIs(h.cache.ongoing_prefetch[new.handle].operation, new)
        self.assertEqual(h.cc.prefetch_tokens_occupied, 16)
        h.transfer()
        h.drain()
        self.assertEqual(h.cc.prefetch_tokens_occupied, 8)
        self.assertEqual(
            h.pipeline.staged_prefetches[new.handle].host_indices.data_ptr(),
            new.host_indices.data_ptr(),
        )
        h.pipeline.release_staged_hold(new.handle)
        self.assert_reclaimed()

    def test_miss_and_abort_before_query_do_not_pin_reservation(self):
        h = self.h
        h.cc.storage_backend.pages = ()
        a, b = h.submit(), h.submit("b")
        h.cache._abandon_attempt(b.handle)
        h.query()
        h.drain()
        self.assertTrue(h.cc.prefetch_buffer.empty())
        self.assertEqual(
            h.cache.prefetch_outcome_stats_snapshot()["l3_miss_tokens"], 12
        )
        self.assertIsNone(h.cache.waiting_storage_span(a.handle))
        self.assert_reclaimed()

    def test_worker_shortfall_preserves_the_hit_and_orders_fallback_io(self):
        h = self.h
        h.cc.prefetch_capacity_limit = 12
        a, b = h.submit(), h.submit("b")
        h.query()
        self.assertIsNone(b.host_indices)
        self.assertEqual(b.storage_hit_count, 8)
        self.assertIsNone(b.pool_transfers[0].host_indices)
        self.assertEqual(h.cc.prefetch_buffer.qsize(), 1)
        h.drain()
        self.assertEqual(h.cache.waiting_storage_span(b.handle), (0, 8))
        self.assertEqual(list(h.cc.prefetch_buffer.queue), [a, b])
        h.transfer()
        h.drain()
        for op in (a, b):
            self.assertTrue(h.pipeline.release_staged_hold(op.handle))
        self.assert_reclaimed()

    def test_shortfall_blocks_smaller_hit_until_scheduler_dispatch(self):
        """A newer 8-token hit used to overtake a 12-token hit under pressure."""
        h = self.h
        used = h.kv.alloc(892)
        h.cc.prefetch_tokens_occupied = 892
        h.cc.storage_backend.pages = (1, 2, 3)
        first = h.submit()
        h.query()
        h.cc.storage_backend.pages = (1, 2)
        second = h.submit("second")
        h.query()
        self.assertTrue(h.cc.prefetch_buffer.empty())
        h.drain()
        self.assertEqual(list(h.cc.prefetch_buffer.queue), [first])
        self.assertEqual(list(h.pipeline.pending_hit_allocs), [second])
        h.kv.free(used)
        h.cc.prefetch_tokens_occupied -= 892
        h.drain()
        self.assertEqual(list(h.cc.prefetch_buffer.queue), [first, second])
        h.transfer()
        h.drain()
        for op in (first, second):
            self.assertTrue(h.pipeline.release_staged_hold(op.handle))
        self.assert_reclaimed()

    def test_unresolved_anchor_blocks_an_otherwise_eligible_ticket(self):
        """An earlier anchor must be checked before a younger read can launch."""
        h = self.h
        old = h.submit("old", prefix=list(range(4)))
        new = h.submit("new")
        h.query()
        self.assertTrue(h.cc.prefetch_buffer.empty())
        # The anchor was lost. Only the second request should be dispatched.
        h.drain()
        self.assertNotIn(old.handle, h.cache.ongoing_prefetch)
        self.assertEqual(list(h.cc.prefetch_buffer.queue), [new])
        # Once resolved the next query can launch without a scheduler poll.
        last = h.submit("last")
        h.query()
        self.assertEqual(list(h.cc.prefetch_buffer.queue), [new, last])
        h.transfer()
        h.drain()
        for op in (new, last):
            self.assertTrue(h.pipeline.release_staged_hold(op.handle))
        self.assert_reclaimed()

    def test_fallback_does_not_queue_behind_a_new_query(self):
        """An anchor-checked fallback must dispatch even if the query worker stalls."""
        h = self.h
        h.cache.tree_core.match_full_device_prefix = lambda key: (4, 0, 0)
        old = h.submit("old", prefix=list(range(4)))
        h.query()
        new = h.submit("new")
        h.drain()
        self.assertEqual(list(h.cc.prefetch_buffer.queue), [old])
        h.query()
        self.assertEqual(list(h.cc.prefetch_buffer.queue), [old, new])
        h.transfer()
        h.drain()
        for op in (old, new):
            self.assertTrue(h.pipeline.release_staged_hold(op.handle))
        self.assert_reclaimed()

    def test_reserve_on_demand_and_return_miss_while_next_query_is_pending(self):
        """One miss used to hold up to eight grants until the whole wave drained."""
        h = self.h
        h.cc.storage_backend.pages = ()
        h.submit()
        self.assertEqual(h.cc.prefetch_tokens_occupied, 12)
        self.assertEqual(h.mamba.available_size(), h.mamba.size - 1)
        h.query()
        h.submit("still_querying")
        h.drain()
        self.assertEqual(h.cc.prefetch_tokens_occupied, 12)
        self.assertEqual(h.mamba.available_size(), h.mamba.size - 1)
        h.query()
        h.drain()
        self.assert_reclaimed()

    def test_disabled_path_keeps_scheduler_ownership_and_original_poll(self):
        h = self.h
        h.cc.local_prefetch = h.pipeline.local_prefetch = None
        op = h.submit()
        h.query()
        self.assertEqual(h.cc.prefetch_tokens_occupied, 0)
        self.assertTrue(h.cc.prefetch_buffer.empty())
        h.drain()
        h.transfer()
        h.cache.drain_prefetch_before_admission()
        self.assertFalse(h.cache.check_prefetch_progress(op.handle))
        h.drain()
        self.assertTrue(h.pipeline.release_staged_hold(op.handle))
        self.assert_reclaimed()

    def test_late_ack_is_visible_before_admission(self):
        h = self.h
        op = h.submit()
        h.query()
        h.drain()
        self.assertFalse(h.cache.check_prefetch_progress(op.handle))
        h.transfer()
        h.cache.drain_prefetch_before_admission()
        self.assertTrue(h.cache.check_prefetch_progress(op.handle))
        self.assertTrue(h.pipeline.release_staged_hold(op.handle))
        self.assert_reclaimed()

    def test_failed_kv_does_not_stage_its_aliases(self):
        h = self.h
        h.cache.tree_components = []
        h.cache.components = {}
        h.cc.storage_backend.batch_get_v1 = lambda keys, indices, extra: [False] * len(
            keys
        )
        op = h.submit()
        h.query()
        h.transfer()
        h.drain()
        self.assertNotIn(op.handle, h.pipeline.staged_prefetches)
        self.assert_reclaimed()

    def test_abort_after_progress_ack_holds_mamba_until_completion(self):
        h = self.h
        op = h.submit()
        h.query()
        h.transfer()
        h.cache._drain_storage_control_queues_impl(
            n_storage_hit=1,
            n_ack_prefetch=1,
            n_backup=0,
            n_release=0,
            extra_release_counts={},
            log_metrics=False,
        )
        self.assertEqual(op.completed_tokens, 8)
        h.cache._abandon_attempt(op.handle)
        h.cache.drain_storage_control_queues_local()
        self.assertEqual(h.kv.available_size(), h.kv.size)
        self.assertEqual(h.mamba.available_size(), h.mamba.size - 1)
        self.assertFalse(h.pipeline.is_idle())
        h.drain()
        self.assert_reclaimed()

    def test_nonzero_prefix_waits_for_scheduler_and_rematches(self):
        h = self.h
        h.submit(prefix=list(range(4)))
        h.query()
        self.assertTrue(h.cc.prefetch_buffer.empty())
        self.assertEqual(h.cc.prefetch_tokens_occupied, 0)
        # Device lost the four-token anchor during the query.
        h.drain()
        self.assertEqual(
            h.cache.prefetch_outcome_stats_snapshot()["declined_anchor_lost"], 1
        )
        self.assert_reclaimed()

    def test_timeout_before_adoption_defers_release_until_last_ack(self):
        h = self.h
        h.cache.prefetch_stop_policy = "timeout"
        h.cache.prefetch_timeout_base = h.cache.prefetch_timeout_per_page = 0
        op = h.submit()
        self.assertFalse(h.cache.check_prefetch_progress(op.handle))
        h.query()
        self.assertTrue(h.cache.check_prefetch_progress(op.handle))
        self.assertTrue(op.deadline_expired)
        h.drain()
        self.assertEqual(h.cc.prefetch_tokens_occupied, 8)
        self.assertEqual(h.mamba.available_size(), h.mamba.size - 1)
        h.transfer()
        h.drain()
        self.assertFalse(h.pipeline.staged_prefetches)
        self.assert_reclaimed()

    def test_detach_recovers_unpublished_grant_and_unused_suffix(self):
        h = self.h
        op = h.submit()
        h.submit("current")
        h.query()
        h.cache._abandon_attempt(op.handle)
        h.cc.storage_stop_event = threading.Event()
        h.cc.pp_prefetch_command_thread = None
        h.cc.pp_prefetch_states = {}
        h.cc.pp_prefetch_state_lock = threading.Lock()
        h.cache.ongoing_backup = {}
        ok, reason = StorageAttachment(h.cache).detach()
        self.assertTrue(ok, reason)
        self.assert_reclaimed()

    def test_query_published_between_snapshots_cannot_be_overtaken_by_ack(self):
        h = self.h
        op = h.submit()

        # Force an entire IO completion between sampling the two queue sizes.
        def publish():
            h.query()
            h.transfer()
            return 0

        with patch.object(h.cc.prefetch_hit_queue, "qsize", side_effect=publish):
            h.drain()
        self.assertIsNone(h.cache.waiting_storage_span(op.handle))
        h.drain()
        self.assertTrue(h.pipeline.release_staged_hold(op.handle))
        self.assert_reclaimed()

    def test_flag_rejects_incompatible_launches(self):
        config = dict(
            model_path="dummy",
            enable_hierarchical_cache=True,
            hicache_host_memory_mode="buffer_only",
            hicache_storage_backend="mooncake",
            disaggregation_mode="prefill",
            enable_hicache_async_prefetch=True,
        )
        for override in (
            {},
            {"pp_size": 2},
            {"hicache_host_memory_mode": "cache"},
            {"disaggregation_mode": "decode"},
            {"hicache_storage_backend": "file"},
        ):
            with self.subTest(override):
                args = ServerArgs(**(config | override))
                handle_hicache_ratio_default(args)
                if override:
                    with self.assertRaisesRegex(
                        ValueError, "--enable-hicache-async-prefetch"
                    ):
                        handle_hicache(args)
                else:
                    handle_hicache(args)

    def test_tp_consensus_on_tickets_sparse_hits_and_acks(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(
                _rank_worker, args=(f"{directory}/store",), nprocs=2, join=True
            )


if __name__ == "__main__":
    unittest.main()
