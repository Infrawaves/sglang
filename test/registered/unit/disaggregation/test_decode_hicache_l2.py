"""PD admission and ownership while UnifiedRadixCache restores a host prefix."""

import tempfile
import unittest
from array import array
from datetime import timedelta
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.decode import DecodeRequest, DecodeTransferQueue
from sglang.srt.disaggregation.decode_hicache_mixin import (
    DecodeHiCachePreallocMixin,
    DecodeHiCacheTransferMixin,
    HiCacheRestoreGatedKVReceiver,
    HiCacheRestoreResult,
)
from sglang.srt.disaggregation.utils import poll_and_all_reduce
from sglang.srt.managers.cache_controller import HiCacheAck, PrefetchAck
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.buffer_mode.pipeline import (
    BufferModePipeline,
    _StagedPrefetch,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.mem_cache.hicache_storage import PoolName, SidecarPoolSpec
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
    PPPrefetchDecision,
    PrefetchOperation,
    PrefetchSubmission,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import (
    UnifiedRadixCache,
    _StagedCheckpoint,
)
from sglang.srt.runtime_context import create_context, use_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of

# The TP case spawns two gloo workers that each re-import torch and sglang.
register_cpu_ci(est_time=30, suite="base-a-test-cpu")


class _Event:
    def __init__(self, done=True):
        self.done = done

    def query(self):
        return self.done

    def synchronize(self):
        assert self.done


class _CPUHostPool(TokenToKVPoolAllocator):
    """Host slots with the anchor-entry view the tree's backup path reads: no
    shared allocation domain, so the tree evicts host space itself."""

    anchor_entry = SimpleNamespace(
        host_pool=SimpleNamespace(shared_allocation_domain=None), host_evict_fn=None
    )
    logical_size = 1024
    entry_map = {}


class _CPUController:
    """Replace DMA submission/completion; tree allocation and locks stay real."""

    def __init__(self, allocator):
        self.allocator = allocator
        self.write_policy = "write_through"
        self.mem_pool_host = _CPUHostPool(
            size=1024, dtype=torch.float32, device="cpu", kvcache=None, need_sort=False
        )
        self.layer_done_counter = SimpleNamespace(
            producer_index=-1,
            num_counters=3,
            events=[SimpleNamespace(finish_event=_Event()) for _ in range(3)],
        )
        self.load_queue = []
        self.ack_load_queue = []
        self.ack_write_queue = []
        self.storage_backend_type = "mooncake"
        self.storage_backend = SimpleNamespace(decode_read_only=False)
        self.prefetch_tokens_occupied = 0
        self.pp_prefetch_command_group = None
        self.pp_prefetch_decisions = {}
        self.prefetch_hit_queue = Queue()
        self.prefetch_buffer = Queue()
        self.page_size = 128
        self.can_fit_prefetch_host_buffers = Mock(return_value=True)
        self.ack_prefetch_queue = Queue()
        self.ack_backup_queue = Queue()
        self.host_mem_release_queue = Queue()
        self.prefetch_rate_limited = Mock(return_value=False)
        self._finish_op_trace = Mock()
        self.start_writing = Mock()
        self.write_storage = Mock(return_value=42)
        self.d2h = []

    trim_prefetch_full_head = HybridCacheController.trim_prefetch_full_head
    terminate_prefetch = HybridCacheController.terminate_prefetch
    append_host_mem_release = HybridCacheController.append_host_mem_release
    _append_host_mem_release_pages = (
        HybridCacheController._append_host_mem_release_pages
    )

    def allocate_storage_hit(self, operation, hit_tokens, **kwargs):
        return self.mem_pool_host.alloc(hit_tokens), hit_tokens

    def extend_storage_prefix(self, prefix_keys, hashes):
        return prefix_keys + hashes if prefix_keys is not None else None

    def write(self, device_indices, node_id, extra_pools, flush=True):
        self.d2h.append(device_indices)
        self.ack_write_queue.append(HiCacheAck(_Event(), _Event(), [node_id]))
        return self.mem_pool_host.alloc(len(device_indices))

    def load(self, host_indices, node_id, extra_pools):
        indices = self.allocator.alloc(len(host_indices))
        if indices is not None:
            self.load_queue.append(node_id)
        return indices

    def start_loading(self):
        if not self.load_queue:
            return -1
        counter = self.layer_done_counter
        counter.producer_index = (counter.producer_index + 1) % counter.num_counters
        event = counter.events[counter.producer_index].finish_event
        assert event.done
        event.done = False
        self.ack_load_queue.append(HiCacheAck(_Event(), event, self.load_queue[:]))
        self.load_queue.clear()
        return counter.producer_index


def _match_state(req):
    return (
        req.prefix_len,
        req.kv.cache_protected_len,
        req.host_hit_length,
        req.last_node,
    )


class _Queue(DecodeHiCachePreallocMixin, DecodeHiCacheTransferMixin):
    def __init__(self, cache):
        self.tree_cache = cache
        self.scheduler = SimpleNamespace(enable_decode_hicache=True)


class TestDecodeHiCacheL2(CustomTestCase):
    def setUp(self):
        super().setUp()
        args = ServerArgs(model_path="dummy", disaggregation_mode="decode")
        self.enterContext(use_context(create_context(args, role="tokenizer")))
        self.allocator = TokenToKVPoolAllocator(
            size=1024, dtype=torch.float32, device="cpu", kvcache=None, need_sort=False
        )
        self.pool = ReqToTokenPool(
            size=8, max_context_len=1024, device="cpu", enable_memory_saver=False
        )
        self.cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                # _backup builds actions by hand, which the Rust core does not expose.
                tree_core_backend="python",
                req_to_token_pool=self.pool,
                token_to_kv_pool_allocator=self.allocator,
                page_size=128,
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            )
        )
        self.controller = _CPUController(self.allocator)
        self.cache.cache_controller = self.controller
        self.cache.components[
            ComponentType.FULL
        ]._full_kv_pool_host = self.controller.mem_pool_host
        self.cache.tree_core.set_hicache_enabled()
        self.cache.load_back_threshold = 10
        self.queue = _Queue(self.cache)
        storage_probe = patch.object(
            self.cache,
            "query_storage_hit_length",
            side_effect=AssertionError("L2-only cache queried L3"),
        )
        storage_probe.start()
        self.addCleanup(storage_probe.stop)
        self.tokens = array("q", range(384))

    def _insert(self, length):
        key = RadixKey(self.tokens[:length])
        slots = self.allocator.alloc(length)
        result = self.cache.insert(InsertParams(key=key, value=slots))
        self.allocator.free(slots[: result.prefix_len])
        return self.cache.match_prefix(MatchPrefixParams(key=key)).last_device_node

    def _backup(self, node):
        action = self.cache.tree_core.build_backup_kv_action(node)
        self.cache._execute_and_commit_kv_backup(action)
        self.cache.writing_check()

    def _request(self, index, length=384):
        req = Req(
            rid=str(index),
            origin_input_text="",
            origin_input_ids=self.tokens[:length],
            sampling_params=SamplingParams(max_new_tokens=8),
        )
        req.kv.req_pool_idx = index
        result = match_kv_cache(req, self.cache, req.origin_input_ids)
        req.lock = self.cache.lock(result.last_device_node)
        pm = self.queue._build_decode_prefix_match(req, result)
        self.pool.write((index, slice(0, pm.l1_prefix_len)), pm.prefix_indices)
        return DecodeRequest(
            req=req,
            kv_receiver=SimpleNamespace(poll=lambda: KVPoll.Success),
            prefix_match=pm,
        )

    def _host_prefix(self):
        l1 = self._insert(128)
        holder = self.cache.lock(l1)
        l2 = self._insert(256)
        self._backup(l2)
        self.cache.evict(EvictParams(num_tokens=128))
        self.addCleanup(self.cache.unlock, holder)
        return l1

    def _complete(self):
        for ack in self.controller.ack_load_queue:
            ack.finish_event.done = True
        self.cache.loading_check()

    def _buffer_only(self):
        self.cache.host_memory_mode = "buffer_only"
        self.cache.tree_core.set_host_memory_buffer_only()
        self.cache.write_through_threshold = 1
        self.cache.enable_storage = True
        self.cache.buffer_pipeline = BufferModePipeline(self.cache, None, 2048)
        self.cache.query_storage_hit_length.side_effect = None
        self.cache.query_storage_hit_length.return_value = 128
        return self.cache.buffer_pipeline

    def _stage(self, dr, length=128):
        req = dr.req
        start = dr.prefix_match.l1_prefix_len
        self.controller.prefetch_tokens_occupied += length
        handle = req.cache_request_handle
        self.cache.buffer_pipeline.staged_prefetches[handle] = _StagedPrefetch(
            request=handle,
            key_tokens=self.tokens[: start + length],
            extra_key=req.extra_key,
            cache_salt=req.cache_salt,
            matched_len=start,
            num_tokens=length,
            occupied_tokens=length,
            host_indices=self.controller.mem_pool_host.alloc(length),
            aux_xfers=[],
            hash_values=["page"] * (length // 128),
            operation_id=req.kv.req_pool_idx,
        )

    def test_unhashed_device_prefix_keeps_only_l1_in_pd_promise(self):
        """A suffix cannot be looked up as an independent prompt."""
        self._insert(128)
        self._buffer_only()
        dr = self._request(0)
        self.assertEqual(dr.prefix_match.decode_prefix_len, 128)
        self.assertFalse(dr.prefix_match.needs_local_restore)
        self.cache.query_storage_hit_length.assert_not_called()
        self.cache.unlock(dr.req.lock)

    def test_missing_hash_at_submission_withdraws_l3_promise(self):
        self._insert(128)
        self._buffer_only()
        self.cache.tree_core.backfill_missing_hash_values()
        dr = self._request(0)
        self.assertEqual(dr.prefix_match.decode_prefix_len, 256)
        with (
            patch.object(self.cache, "get_last_hash_value", return_value=None),
            patch.object(self.cache, "prefetch_from_storage", return_value=True),
        ):
            self.queue._start_hicache_prefetch(dr.req, dr.prefix_match)
        self.assertEqual(dr.prefix_match.decode_prefix_len, 128)
        self.assertFalse(dr.prefix_match.prefetch_registered)
        self.cache.unlock(dr.req.lock)

    def _start_l3_read(self, length):
        self.cache.enable_storage = True
        self.cache.prefetch_threshold = 128
        self.cache.query_storage_hit_length.side_effect = None
        self.cache.query_storage_hit_length.return_value = length
        dr = self._request(0)
        handle = dr.req.cache_request_handle
        op = PrefetchOperation(handle, RadixKey(self.tokens[:length]))
        self.controller.get_prefetch_submission = Mock(return_value=None)
        self.controller.submit_prefetch = Mock(return_value=PrefetchSubmission(op))
        self.queue._start_hicache_prefetch(dr.req, dr.prefix_match)
        self.assertTrue(dr.prefix_match.prefetch_registered)
        self.assertEqual(dr.prefix_match.decode_prefix_len, length)
        return dr, op

    def _publish_storage_hit(self, op):
        op.storage_hit_count = len(op.token_ids)
        op.hash_value = ["page"] * (op.storage_hit_count // self.cache.page_size)
        self.controller.prefetch_hit_queue.put(op)
        self.cache.drain_storage_control_queues()

    def _ack_storage_read(self, length):
        op = self.controller.prefetch_buffer.get_nowait()
        self.assertEqual(len(op.host_indices), length)
        self.controller.ack_prefetch_queue.put(
            PrefetchAck(op.request_id, op, completed_tokens=length, completed_req=True)
        )
        self.cache.drain_storage_control_queues()

    def _finish_decode_read(self, dr, length):
        self._ack_storage_read(length)
        self.queue._process_hicache_local_restores([dr])
        self._complete()
        self.queue._process_hicache_local_restores([dr])
        self.assertEqual(HiCacheRestoreGatedKVReceiver(dr).poll(), KVPoll.Success)
        self.queue._commit_hicache_local_restore_to_req(dr)
        self.assertEqual(dr.req.prefix_len, dr.prefix_match.decode_prefix_len)
        self.cache.unlock(dr.req.lock)
        self.assertTrue(self.cache.buffer_pipeline.is_idle())
        self.cache.sanity_check()

    def _evict_page(self):
        return self.cache.evict(EvictParams(num_tokens=128)).num_tokens_evicted

    def test_cache_prefetch_obeys_stop_policy_without_ack(self):
        """A stalled L3 read must not hold a completed PD transfer past its deadline."""
        self.cache.prefetch_timeout_base = 1.0
        self.cache.prefetch_timeout_per_page = 0.25
        for policy in ("timeout", "best_effort", "wait_complete"):
            with self.subTest(policy=policy):
                self.cache.prefetch_stop_policy = policy
                dr, op = self._start_l3_read(256)
                gate = HiCacheRestoreGatedKVReceiver(dr)
                with patch("time.perf_counter", return_value=100.0):
                    self.queue._process_hicache_local_restores([dr])
                if policy != "best_effort":
                    self.assertEqual(gate.poll(), KVPoll.Transferring)
                    with patch("time.perf_counter", return_value=102.0):
                        self.queue._process_hicache_local_restores([dr])
                if policy == "wait_complete":
                    self.assertEqual(gate.poll(), KVPoll.Transferring)
                    self.assertFalse(op.is_terminated())
                else:
                    self.assertEqual(gate.poll(), KVPoll.Failed)
                    self.assertTrue(op.is_terminated())
                    self.assertEqual(op.deadline_expired, policy == "timeout")
                self.queue._clean_hicache_prefetch_resources(dr)
                self.cache.unlock(dr.req.lock)
                self.assertFalse(self.cache.ongoing_prefetch)
                self.assertFalse(self.cache._storage_prefetch_wait)
                self.assertEqual(self.controller.prefetch_tokens_occupied, 0)

    def test_cache_prefetch_completion_closes_wait_budget(self):
        """A successful restore must not keep its admission timer until reset."""
        self.cache.prefetch_stop_policy = "timeout"
        dr, op = self._start_l3_read(128)
        self.queue._process_hicache_local_restores([dr])
        self.assertIn(op.handle, self.cache._storage_prefetch_wait)
        self._publish_storage_hit(op)
        self._ack_storage_read(128)
        self.queue._process_hicache_local_restores([dr])
        self._complete()
        self.queue._process_hicache_local_restores([dr])
        self.assertEqual(HiCacheRestoreGatedKVReceiver(dr).poll(), KVPoll.Success)
        self.queue._commit_hicache_local_restore_to_req(dr)
        self.assertNotIn(op.handle, self.cache._storage_prefetch_wait)
        self.cache.unlock(dr.req.lock)
        self.cache.sanity_check()

    def test_cache_concurrent_device_hit_cancels_prefetch_retry(self):
        """A concurrent L1 hit must not leave a retry for an admitted decode request."""
        self.cache.prefetch_stop_policy = "best_effort"
        retries = self.cache.storage_prefetch_retries
        retries.poll_miss("other")
        dr, op = self._start_l3_read(256)
        self._insert(256)

        self.queue._process_hicache_local_restores([dr])
        self.assertTrue(op.is_terminated())
        self.assertEqual(HiCacheRestoreGatedKVReceiver(dr).poll(), KVPoll.Success)
        self.queue._commit_hicache_local_restore_to_req(dr)
        self.assertEqual(dr.req.prefix_len, 256)
        self.assertEqual(set(retries._pending), {"other"})
        self.cache.unlock(dr.req.lock)
        self.cache.sanity_check()

    def test_buffer_only_device_hit_cancels_failed_query_retry(self):
        """A device hit after an L3 query error must retire the decode retry."""
        pipeline = self._buffer_only()
        self.controller.storage_backend.decode_read_only = True
        retries = self.cache.storage_prefetch_retries
        retries.poll_miss("other")
        dr, op = self._start_l3_read(256)
        # The storage worker reports a failed query as a zero-token hit.
        op.storage_hit_count = 0
        self.controller.prefetch_hit_queue.put(op)
        self.cache.drain_storage_control_queues()
        self.assertIn(dr.req.rid, retries._pending)

        self._insert(256)
        self.queue._process_hicache_local_restores([dr])
        self.assertEqual(
            HiCacheRestoreGatedKVReceiver(dr, pipeline).poll(), KVPoll.Success
        )
        self.queue._commit_hicache_local_restore_to_req(dr)
        self.assertEqual(dr.req.prefix_len, 256)
        self.assertEqual(set(retries._pending), {"other"})
        self.cache.unlock(dr.req.lock)
        self.assertTrue(pipeline.is_idle())
        self.cache.sanity_check()

    def test_buffer_only_timeout_leaves_inflight_pages_for_late_ack(self):
        """A stalled promised read fails PD without recycling active storage targets."""
        self._buffer_only()
        self.cache.prefetch_timeout_base = 1.0
        self.cache.prefetch_timeout_per_page = 0.25
        for policy in ("timeout", "best_effort"):
            with self.subTest(policy=policy):
                self.cache.prefetch_stop_policy = policy
                self._check_buffer_only_timeout()

    def _check_buffer_only_timeout(self):
        pool = self.controller.mem_pool_host
        capacity = pool.available_size()
        dr, op = self._start_l3_read(256)
        self._publish_storage_hit(op)
        self.queue.queue = SimpleNamespace(items=lambda: [dr])
        (gate,) = DecodeTransferQueue._pollers(self.queue)
        self.queue._process_hicache_local_restores([dr])
        with patch("time.monotonic", return_value=op.start_time + 1.25):
            self.assertEqual(gate.poll(), KVPoll.Transferring)
        with patch("time.monotonic", return_value=op.start_time + 2.0):
            dr.kv_receiver.poll = lambda: KVPoll.Transferring
            self.assertEqual(gate.poll(), KVPoll.Transferring)
            dr.kv_receiver.poll = lambda: KVPoll.Success
            self.assertEqual(gate.poll(), KVPoll.Failed)
        self.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.FAILED)
        self.queue._clean_hicache_prefetch_resources(dr)
        self.cache.unlock(dr.req.lock)
        self.cache.drain_storage_control_queues()
        self.assertTrue(op.is_terminated())
        self.assertEqual(pool.available_size(), capacity - 256)
        self._ack_storage_read(256)
        self.cache.drain_storage_control_queues()
        self.assertEqual(pool.available_size(), capacity)
        self.assertTrue(self.cache.buffer_pipeline.is_idle())
        self.assertFalse(self.controller.ack_load_queue)
        self.cache.sanity_check()

    def test_buffer_only_wait_complete_accepts_late_ack(self):
        """A slow L3 read must not fail a completed PD transfer under wait_complete."""
        pipeline = self._buffer_only()
        self.cache.prefetch_stop_policy = "wait_complete"
        self.cache.prefetch_timeout_base = 1.0
        self.cache.prefetch_timeout_per_page = 0.25
        dr, op = self._start_l3_read(256)
        self._publish_storage_hit(op)
        gate = HiCacheRestoreGatedKVReceiver(dr, pipeline)
        with patch("time.monotonic", return_value=op.start_time + 2.0):
            self.queue._process_hicache_local_restores([dr])
            self.assertEqual(gate.poll(), KVPoll.Transferring)
            self._finish_decode_read(dr, 256)

    def test_promised_l3_read_waits_for_ack_under_all_stop_policies(self):
        """Prefill has omitted the promised pages even when storage is slow."""
        pipeline = self._buffer_only()
        dr, op = self._start_l3_read(256)
        handle = dr.req.cache_request_handle
        gate = HiCacheRestoreGatedKVReceiver(dr, pipeline)

        for policy in ("best_effort", "wait_complete", "timeout"):
            with (
                self.subTest(policy=policy),
                patch("time.monotonic", return_value=op.start_time),
            ):
                self.cache.prefetch_stop_policy = policy
                self.queue._process_hicache_local_restores([dr])
                self.assertNotIn(handle, self.cache._storage_prefetch_wait)
                self.assertFalse(op.is_terminated())
                self.assertEqual(gate.poll(), KVPoll.Transferring)

        self._publish_storage_hit(op)
        self._finish_decode_read(dr, 256)

    def test_decode_abort_pins_h2d_destination_until_ack(self):
        """An aborted transfer can release the request before its local DMA ends."""
        pipeline = self._buffer_only()
        dr, op = self._start_l3_read(128)
        self._publish_storage_hit(op)
        self._ack_storage_read(128)
        self.queue._process_hicache_local_restores([dr])
        with patch("time.monotonic", return_value=op.start_time + 10):
            self.assertEqual(
                HiCacheRestoreGatedKVReceiver(dr, pipeline).poll(), KVPoll.Transferring
            )
        self.assertFalse(self.controller.ack_load_queue[0].finish_event.query())
        self.queue._clean_hicache_prefetch_resources(dr)
        self.cache.unlock(dr.req.lock)
        self.cache.loading_check()
        self.assertEqual(len(pipeline.ongoing_buffer_load_back), 1)
        self.assertEqual(self._evict_page(), 0)
        self._complete()
        self.assertEqual(self._evict_page(), 128)
        self.assertTrue(pipeline.is_idle())
        self.cache.sanity_check()

    def _read_with_concurrent_hit(self, length=128):
        self.controller.storage_backend.decode_read_only = True
        dr, op = self._start_l3_read(length)
        # Another request publishes the same page before the hit queue drains.
        self._insert(128)
        self._publish_storage_hit(op)
        return dr

    def test_covered_decode_prefix_survives_eviction_until_restore(self):
        self._buffer_only()
        dr = self._read_with_concurrent_hit()
        self.assertFalse(self.cache.has_ongoing_prefetch(dr.req.cache_request_handle))
        self.assertEqual(self.controller.prefetch_tokens_occupied, 0)
        self.assertEqual(self._evict_page(), 0)
        self.queue._process_hicache_local_restores([dr])
        self.assertEqual(HiCacheRestoreGatedKVReceiver(dr).poll(), KVPoll.Success)
        self.queue._commit_hicache_local_restore_to_req(dr)
        self.assertEqual(dr.req.prefix_len, 128)
        self.assertEqual(self._evict_page(), 0)
        self.cache.unlock(dr.req.lock)
        self.assertEqual(self._evict_page(), 128)
        self.assertTrue(self.cache.buffer_pipeline.is_idle())
        self.cache.sanity_check()

    def test_covered_decode_prefix_released_on_abort_before_restore(self):
        self._buffer_only()
        dr = self._read_with_concurrent_hit()
        self.queue._clean_hicache_prefetch_resources(dr)
        self.cache.unlock(dr.req.lock)
        self.assertEqual(self._evict_page(), 128)
        self.assertTrue(self.cache.buffer_pipeline.is_idle())
        self.cache.sanity_check()

    def test_decode_keeps_storage_read_when_concurrent_hit_cannot_be_pinned(self):
        pipeline = self._buffer_only()
        pipeline.anchor_lock_cap_tokens = 0
        dr = self._read_with_concurrent_hit()
        self.assertEqual(self._evict_page(), 128)
        self._finish_decode_read(dr, 128)

    def test_decode_trimmed_head_survives_host_capacity_retry(self):
        pipeline = self._buffer_only()
        held = self.controller.mem_pool_host.alloc(1024)
        dr = self._read_with_concurrent_hit(256)
        self.assertEqual(len(pipeline.pending_hit_allocs), 1)
        self.assertEqual(self._evict_page(), 0)
        self.controller.mem_pool_host.free(held)
        self.cache.drain_storage_control_queues()
        self._finish_decode_read(dr, 128)

    def test_pending_pp_ticket_does_not_require_local_registration(self):
        self._buffer_only()
        dr = self._request(0)
        self.controller.pp_prefetch_decisions[dr.req.rid] = PPPrefetchDecision.TICKETED
        self.controller.is_pp_prefetch_ready = Mock(return_value=False)
        self.queue._process_hicache_local_restores([dr])
        self.assertEqual(HiCacheRestoreGatedKVReceiver(dr).poll(), KVPoll.Transferring)
        self.cache.unlock(dr.req.lock)

    def test_buffer_only_shared_restore_waits_for_dma(self):
        self._insert(128)
        pipeline = self._buffer_only()
        self.cache.tree_core.backfill_missing_hash_values()
        requests = [self._request(i) for i in range(2)]
        for dr in requests:
            self.assertEqual(dr.prefix_match.l3_storage_hit_length, 128)
            self.assertEqual(dr.prefix_match.l2_host_hit_length, 0)
            self._stage(dr)
            self.pool.req_to_token[dr.req.kv.req_pool_idx, 256:] = 999
        admitted = [_match_state(dr.req) for dr in requests]
        self.queue._process_hicache_local_restores(requests)
        self.assertEqual(admitted, [_match_state(dr.req) for dr in requests])
        self.assertFalse(pipeline.staged_prefetches)
        self.assertEqual(len(pipeline.ongoing_buffer_load_back), 1)
        self.assertEqual(self.controller.prefetch_tokens_occupied, 128)
        self.assertFalse(pipeline.pending_write_queue)
        for dr in requests:
            self.assertEqual(
                HiCacheRestoreGatedKVReceiver(dr).poll(), KVPoll.Transferring
            )
        self._complete()
        self.queue._process_hicache_local_restores(requests)
        for dr in requests:
            self.queue._commit_hicache_local_restore_to_req(dr)
            self.assertEqual(dr.req.prefix_len, 256)
            self.assertTrue(
                (self.pool.req_to_token[dr.req.kv.req_pool_idx, 256:] == 999).all()
            )
            self.cache.unlock(dr.req.lock)
        self.assertEqual(self.controller.prefetch_tokens_occupied, 0)
        self.assertEqual(self.controller.mem_pool_host.available_size(), 1024)
        self.cache.sanity_check()

    def test_buffer_only_short_read_fails_before_publishing(self):
        pipeline = self._buffer_only()
        self.cache.query_storage_hit_length.return_value = 256
        dr = self._request(0)
        self._stage(dr)
        self.queue._process_hicache_local_restores([dr])
        self.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.FAILED)
        self.assertFalse(pipeline.staged_prefetches)
        self.assertEqual(self.controller.prefetch_tokens_occupied, 0)
        self.assertEqual(self.allocator.available_size(), 1024)
        self.cache.unlock(dr.req.lock)

    def test_buffer_only_load_retry_keeps_staging_and_request_lock(self):
        pipeline = self._buffer_only()
        dr = self._request(0)
        self._stage(dr)
        lock = dr.req.lock
        with patch.object(self.controller, "load", return_value=None):
            self.queue._process_hicache_local_restores([dr])
        self.assertIs(dr.req.lock, lock)
        self.assertTrue(pipeline.has_staged(dr.req.cache_request_handle))
        self.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.PENDING)
        self.queue._process_hicache_local_restores([dr])
        self._complete()
        self.queue._process_hicache_local_restores([dr])
        self.queue._commit_hicache_local_restore_to_req(dr)
        self.assertEqual(dr.req.prefix_len, 128)
        self.assertEqual(self.controller.prefetch_tokens_occupied, 0)
        self.cache.unlock(dr.req.lock)
        self.cache.sanity_check()

    def test_buffer_only_rematch_trims_new_device_head(self):
        pipeline = self._buffer_only()
        self.cache.query_storage_hit_length.return_value = 256
        dr = self._request(0)
        self._stage(dr, 256)
        self.controller.storage_backend.decode_read_only = True
        node = self._insert(128)
        existing = self.cache.path_device_indices(node).clone()
        self.queue._process_hicache_local_restores([dr])
        (load,) = pipeline.ongoing_buffer_load_back.values()
        self.assertEqual(len(load.device_indices), 128)
        self.assertEqual(len(load.host_indices), 256)
        self._complete()
        self.queue._process_hicache_local_restores([dr])
        self.queue._commit_hicache_local_restore_to_req(dr)
        torch.testing.assert_close(
            self.cache.prefix_device_indices(dr.req)[:128], existing
        )
        self.assertEqual(self.controller.mem_pool_host.available_size(), 1024)
        self.cache.unlock(dr.req.lock)
        self.cache.sanity_check()

    def test_buffer_only_skips_prompt_before_dma(self):
        pipeline = self._buffer_only()
        self.cache.hicache_storage_pass_prefix_keys = True
        self.cache.sidecar_pool_specs.append(
            SidecarPoolSpec(PoolName.DRAFT, PoolName.KV)
        )
        slots = self.allocator.alloc(384)
        key = RadixKey(self.tokens)
        self.cache.insert(
            InsertParams(key=key, value=slots, hicache_skip_prefix_len=256)
        )
        node = self.cache.match_prefix(MatchPrefixParams(key=key)).last_device_node
        hashes = self.cache.tree_core.get_hash_values(node)
        pipeline.flush_pending_writes()
        self.assertEqual(len(self.controller.d2h), 1)
        torch.testing.assert_close(self.controller.d2h[0], slots[256:])
        self.cache.writing_check()
        host, tokens, keys, prefix = self.controller.write_storage.call_args.args
        self.assertEqual(len(host), 128)
        self.assertEqual(list(tokens), list(self.tokens[256:]))
        self.assertEqual(keys, hashes[2:])
        self.assertEqual(prefix, hashes[:2])
        (sidecar,) = self.controller.write_storage.call_args.kwargs["extra_pools"]
        self.assertEqual(sidecar.keys, keys)
        self.assertEqual(sidecar.indices_from_pool, PoolName.KV)
        # Independent Mamba and buffered KV acks share one storage queue.
        self.cache.host_pool_group = Mock()
        slot = torch.tensor([7])
        self.cache.ongoing_backup[43] = _StagedCheckpoint(slot)
        self.controller.ack_backup_queue = Queue()
        self.controller.prefetch_hit_queue = Queue()
        self.controller.ack_prefetch_queue = Queue()
        self.controller.host_mem_release_queue = Queue()
        for op in (43, 42):
            self.controller.ack_backup_queue.put(SimpleNamespace(id=op))
        self.cache._drain_storage_control_queues_impl(0, 0, 2, 0, {}, False)
        self.cache.host_pool_group.get_pool.return_value.free.assert_called_once_with(
            slot
        )
        self.assertFalse(self.cache.ongoing_backup)
        self.assertFalse(pipeline.ongoing_backup)
        self.assertEqual(self.controller.mem_pool_host.available_size(), 1024)
        self.assertEqual(
            self.cache.match_prefix(MatchPrefixParams(key=key)).device_prefix_len, 384
        )
        self.cache.sanity_check()

    def test_buffer_only_split_before_dma(self):
        pipeline = self._buffer_only()
        req = self._request(0, length=200).req
        req.full_untruncated_fill_ids = self.tokens
        req.hicache_skip_prefix_len = len(req.origin_input_ids)
        slots = self.allocator.alloc(384)
        self.pool.write((0, slice(0, 384)), slots)
        self.cache.checkpoint_into_tree(req, up_to=384)
        pipeline.flush_pending_writes()
        self.assertEqual(len(self.controller.d2h), 1)
        # The prompt/output boundary lies in page two. Decode still owns it.
        torch.testing.assert_close(self.controller.d2h[0], slots[128:])
        self.cache.writing_check()
        pipeline.finish_storage_write_ack(42)
        self.cache.unlock(req.lock)
        self.cache.sanity_check()

    def test_buffer_only_without_delegation_writes_full_span(self):
        pipeline = self._buffer_only()
        self._insert(384)
        pipeline.flush_pending_writes()
        self.assertEqual([len(x) for x in self.controller.d2h], [384])
        self.cache.writing_check()
        pipeline.finish_storage_write_ack(42)
        self.cache.sanity_check()

    def test_buffer_only_delegation_with_resident_prompt_ancestor(self):
        self._insert(128)
        pipeline = self._buffer_only()
        req = self._request(0, length=256).req
        req.full_untruncated_fill_ids = self.tokens
        req.hicache_skip_prefix_len = 256
        slots = self.allocator.alloc(256)
        self.pool.write((0, slice(128, 384)), slots)
        self.cache.checkpoint_into_tree(req, up_to=256)
        self.assertFalse(pipeline.pending_write_queue)
        self.cache.checkpoint_into_tree(req, up_to=384)
        pipeline.flush_pending_writes()
        self.assertEqual(len(self.controller.d2h), 1)
        torch.testing.assert_close(self.controller.d2h[0], slots[128:])
        self.cache.writing_check()
        pipeline.finish_storage_write_ack(42)
        self.cache.unlock(req.lock)
        self.cache.sanity_check()

    def test_buffer_only_read_only_never_stages_a_write(self):
        pipeline = self._buffer_only()
        self.controller.storage_backend.decode_read_only = True
        self._insert(384)
        self.assertFalse(pipeline.pending_write_queue)
        self.assertFalse(self.controller.d2h)

    def test_l2_miss_and_host_hit_do_not_query_storage(self):
        dr = self._request(0)
        self.assertEqual(dr.prefix_match.decode_prefix_len, 0)
        self.cache.unlock(dr.req.lock)
        self._host_prefix()
        dr = self._request(1)
        self.assertEqual(dr.prefix_match.l1_prefix_len, 128)
        self.assertEqual(dr.prefix_match.l2_host_hit_length, 128)
        self.assertEqual(dr.prefix_match.l3_storage_hit_length, 0)
        self.cache.unlock(dr.req.lock)

    def test_concurrent_shared_prefix_and_l1_follower_wait_for_dma(self):
        self._host_prefix()
        requests = [self._request(0), self._request(1)]
        # The rematch must not overwrite the admission-time match on the request.
        admitted = [_match_state(dr.req) for dr in requests]
        self.queue._process_hicache_local_restores(requests)
        self.assertEqual(len(self.controller.ack_load_queue), 1)
        follower = self._request(2)
        self.assertFalse(follower.prefix_match.needs_local_restore)
        requests.append(follower)
        admitted.append(_match_state(follower.req))
        self.queue._process_hicache_local_restores(requests)
        for dr in requests:
            self.assertEqual(
                HiCacheRestoreGatedKVReceiver(dr).poll(), KVPoll.Transferring
            )
            self.assertEqual(dr.req.last_node, dr.prefix_match.last_device_node)
        self._complete()
        self.queue._process_hicache_local_restores(requests)
        self.assertEqual([_match_state(dr.req) for dr in requests], admitted)
        for dr in requests:
            self.assertEqual(HiCacheRestoreGatedKVReceiver(dr).poll(), KVPoll.Success)
            self.queue._commit_hicache_local_restore_to_req(dr)
            self.assertEqual(dr.req.prefix_len, 256)
            torch.testing.assert_close(
                self.pool.req_to_token[dr.req.kv.req_pool_idx, :256].long(),
                self.cache.prefix_device_indices(dr.req).long(),
            )
            self.cache.unlock(dr.req.lock)
        self.cache.sanity_check()

    def test_abort_and_failed_restore_release_only_their_own_locks(self):
        l1 = self._host_prefix()
        loader, dr = self._request(0), self._request(1)
        self.queue._process_hicache_local_restores([loader, dr])
        for pending in (dr, loader):
            self.queue._clean_hicache_prefetch_resources(pending)
            self.cache.unlock(pending.req.lock)
        # Aborted mid-DMA: the in-flight load still pins the restored node.
        self.assertEqual(
            self.cache.evict(EvictParams(num_tokens=1024)).num_tokens_evicted, 0
        )
        self._complete()
        self.assertEqual(
            self.cache.evict(EvictParams(num_tokens=1024)).num_tokens_evicted, 128
        )

        failed = self._request(2)
        held = self.allocator.alloc(self.allocator.available_size())
        with self.assertLogs(
            "sglang.srt.disaggregation.decode_hicache_mixin", level="WARNING"
        ):
            self.queue._process_hicache_local_restores([failed])
        self.assertEqual(failed.hicache_restore_status, HiCacheRestoreResult.FAILED)
        self.assertEqual(failed.req.last_node, l1)
        self.queue._clean_hicache_prefetch_resources(failed)
        self.cache.unlock(failed.req.lock)
        self.allocator.free(held)
        # The holder's lock on the L1 prefix survives the failed request's cleanup.
        self.assertEqual(
            self.cache.evict(EvictParams(num_tokens=1024)).num_tokens_evicted, 0
        )
        self.cache.sanity_check()

    def test_rematch_does_not_extend_into_the_pd_transfer_suffix(self):
        self._host_prefix()
        dr = self._request(0)
        # Another completed request inserts more of the same prompt.
        self._insert(384)
        self.queue._process_hicache_local_restores([dr])
        self.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.READY)
        self.assertEqual(len(dr.hicache_restored_kv_indices), 128)
        self.pool.req_to_token[0, 256:384] = 999
        self.queue._commit_hicache_local_restore_to_req(dr)
        self.assertTrue(torch.all(self.pool.req_to_token[0, 256:384] == 999))
        # An unlimited rematch would lock the 384-token node instead.
        self.assertEqual(len(self.cache.path_device_indices(dr.req.last_node)), 256)
        self.cache.unlock(dr.req.lock)
        self.cache.sanity_check()

    def test_completed_event_does_not_free_slot_before_ack_drain(self):
        self.controller.layer_done_counter.num_counters = 1
        self._host_prefix()
        loader = self._request(0)
        self.queue._process_hicache_local_restores([loader])
        follower = self._request(1)
        self.controller.ack_load_queue[0].finish_event.done = True
        self.assertFalse(self.cache.has_free_load_back_slot())
        self.queue._process_hicache_local_restores([loader, follower])
        self.assertEqual(loader.hicache_restore_status, HiCacheRestoreResult.READY)
        self.assertEqual(follower.hicache_load_consumer_index, -1)
        self.assertEqual(follower.hicache_restore_status, HiCacheRestoreResult.PENDING)
        self.cache.loading_check()
        self.assertTrue(self.cache.has_free_load_back_slot())
        self.queue._process_hicache_local_restores([loader, follower])
        self.assertEqual(follower.hicache_load_consumer_index, 0)
        self.assertEqual(follower.hicache_restore_status, HiCacheRestoreResult.READY)
        for dr in (loader, follower):
            self.queue._commit_hicache_local_restore_to_req(dr)
            self.cache.unlock(dr.req.lock)
        self.cache.sanity_check()

    def test_tp_restore_readiness_is_synchronized_by_transfer_poll(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(_tp_restore_worker, args=(directory + "/store",), nprocs=2)


def _tp_restore_worker(rank, store):
    dist.init_process_group(
        "gloo",
        init_method="file://" + store,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    case = TestDecodeHiCacheL2()
    try:
        case.setUp()
        case.cache.tp_group = dist.group.WORLD
        case.cache.tp_world_size = 2
        case._host_prefix()
        loader = case._request(0)
        requests = [loader]
        case.queue._process_hicache_local_restores(requests)
        case.controller.ack_load_queue[0].finish_event.done = rank == 0
        # Followers arrive while one rank has already completed its DMA.
        for index in (1, 2):
            requests.append(case._request(index))
            case.queue._process_hicache_local_restores(requests)
            case.assertEqual(len(case.controller.ack_load_queue), 1)
            case.assertEqual(
                loader.hicache_restore_status,
                (
                    HiCacheRestoreResult.READY
                    if rank == 0
                    else HiCacheRestoreResult.PENDING
                ),
            )
            polls = poll_and_all_reduce(
                [HiCacheRestoreGatedKVReceiver(dr) for dr in requests], dist.group.WORLD
            )
            case.assertTrue(all(p == KVPoll.Transferring for p in polls))
        case._complete()
        case.queue._process_hicache_local_restores(requests)
        polls = poll_and_all_reduce(
            [HiCacheRestoreGatedKVReceiver(dr) for dr in requests], dist.group.WORLD
        )
        case.assertTrue(all(p == KVPoll.Success for p in polls))
        for dr in requests:
            case.queue._commit_hicache_local_restore_to_req(dr)
            case.cache.unlock(dr.req.lock)
        case.cache.sanity_check()
    finally:
        case.doCleanups()
        dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
