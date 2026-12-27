"""State-free PD decode radix tree (SGLANG_DECODE_STATE_FREE_RADIX): the tree
keeps FULL KV only while each request keeps its own Mamba state slot. A
finished request's prefix is still cached and matched in full, its state slot
goes back to the pool instead of into the tree, and nothing ever asks the tree
for a Mamba state (no copy-on-write, no eviction for state slots)."""

import unittest
from array import array
from dataclasses import replace
from queue import Queue
from types import MethodType, SimpleNamespace
from unittest import mock

import torch

from sglang.srt.arg_groups.model_override_base import mamba_extra_buffer_of
from sglang.srt.environ import envs
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.allocation import ensure_mamba_capacity
from sglang.srt.mem_cache.common import release_kv_cache
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.kv.plan import TREE_STATE
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture, match_prefix
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="stage-b", runner_config="1-gpu-small")

# The fixture builds the hybrid pools through a no-buffer Mamba tree first,
# which needs page 1; the FULL-only tree itself is page-agnostic.
PAGE = 1


def _state_free_cache(*, is_eagle=False, tracking=False):
    """Pools of a hybrid-SSM model, tree of FULL KV only."""
    cfg = CacheConfig(
        components=(ComponentType.FULL, ComponentType.MAMBA),
        page_size=PAGE,
        mamba_cache_size=8,
        enable_mamba_extra_buffer=tracking,
    )
    hybrid, allocator, req_to_token_pool = build_fixture(cfg)
    params = replace(
        hybrid.cache_init_params,
        tree_slots=tuple(
            slot
            for slot in hybrid.cache_init_params.tree_slots
            if slot.family != TREE_STATE
        ),
        request_mamba_only=True,
        is_eagle=is_eagle,
        enable_mamba_extra_buffer=tracking,
    )
    return UnifiedRadixCache(params=params), allocator, req_to_token_pool


def _request(req_to_token_pool, allocator, tokens, rid):
    req = Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=array("q", tokens),
        sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
    )
    acquire_rows(req_to_token_pool, req_to_token_pool.state, [req])
    req.output_ids = array("q")
    kv = allocator.alloc(len(tokens))
    req_to_token_pool.write((req.kv.req_pool_idx, slice(0, len(tokens))), kv)
    req.kv.kv_committed_len = len(tokens)
    req.kv.kv_allocated_len = len(tokens)
    req.kv.cache_protected_len = 0
    req.lock = None
    req.extra_key = None
    return req


class TestDecodeStateFreeRadix(CustomTestCase):
    def test_tracking_only_for_mooncake_write_through(self):
        cfg = SimpleNamespace(
            disaggregation_mode="decode",
            disaggregation_decode_enable_radix_cache=True,
            disable_radix_cache=False,
            enable_hierarchical_cache=True,
            hicache_storage_backend="mooncake",
            hicache_write_policy="write_through",
            mamba_radix_cache_strategy="extra_buffer",
        )
        with envs.SGLANG_DECODE_STATE_FREE_RADIX.override(True):
            self.assertTrue(mamba_extra_buffer_of(cfg))
            with envs.SGLANG_DECODE_MOONCAKE_READ_ONLY.override(True):
                self.assertFalse(mamba_extra_buffer_of(cfg))
                with mock.patch.object(cfg, "disaggregation_mode", "prefill"):
                    self.assertTrue(mamba_extra_buffer_of(cfg))
            cfg.hicache_storage_backend = None
            self.assertFalse(mamba_extra_buffer_of(cfg))
            cfg.hicache_storage_backend = "mooncake"
            cfg.mamba_radix_cache_strategy = "no_buffer"
            self.assertFalse(mamba_extra_buffer_of(cfg))

    def test_read_only_skips_backup_before_locking_host_pages(self):
        cache, _, _ = _state_free_cache()
        cache.enable_storage = True
        cache.cache_controller = mock.Mock()
        cache.cache_controller.storage_backend.decode_read_only = True
        cache.tree_core = mock.Mock()
        cache.write_backup_storage(1)
        cache.tree_core.build_storage_backup_spec.assert_not_called()
        self.assertFalse(cache.ongoing_backup)

    def _writer(self):
        cache, allocator, table = _state_free_cache(tracking=True)
        cc = HybridCacheController.__new__(HybridCacheController)
        cc.pp_prefetch_command_group = None
        cc.storage_config = SimpleNamespace(is_storage_writer=True)
        cc.storage_backend_type = "mooncake"
        cc.write_policy = "write_through"
        cc.storage_backend = mock.Mock()
        cc.storage_backend.batch_set_v2.return_value = {PoolName.MAMBA: [True]}
        cc.storage_page_group = 1
        cc.kda_node_aggregate = None
        cc.mem_pool_host = mock.Mock(entry_map={})
        cc._page_backup_kv_with_trace = mock.Mock()
        cc.backup_queue = Queue()
        cc.ack_backup_queue = Queue()
        cc.prefetch_hit_queue = Queue()
        cc.ack_prefetch_queue = Queue()
        cc.host_mem_release_queue = Queue()
        cc.l2_transfer_engine = mock.Mock()
        cc._move_write_operation = lambda op: (
            op.host_indices,
            op.device_indices,
            op.pool_transfers,
        )
        cc._l2_transfers = lambda h, d, pools: pools
        cache.cache_controller = cc
        cache.host_pool_group = cc.mem_pool_host
        cache.hicache_storage_pass_prefix_keys = True
        pool = cc.mem_pool_host.get_pool.return_value
        pool.alloc.return_value = torch.tensor([5])
        return cache, allocator, table, cc, pool

    def test_staging_uses_previous_boundary_and_releases_only_on_ack(self):
        cache, allocator, table, cc, pool = self._writer()
        free = table.mamba_allocator.available_size()
        req = _request(table, allocator, list(range(12)), "stage")
        req.kv.mamba_last_track_idx = 1
        req.kv.mamba_last_track_seqlen = 16
        req.kv.mamba_prev_track_seqlen = 8
        source = req.kv.mamba_ping_pong_track_buffer[0].item()
        req.finished_reason = FINISH_LENGTH(length=0)
        cache.enable_storage = cache.tree_core.enable_storage = True
        # Inject distinct page keys: selecting the leaf's last hash would
        # incorrectly publish the checkpoint for page 8 under page 12.
        with mock.patch(
            "sglang.srt.mem_cache.utils.get_storage_hash_str",
            return_value=[f"page-{i}" for i in range(1, 13)],
        ):
            release_kv_cache(req, cache, checkpoint=True)
        cache.unlock(req.lock)
        self.assertEqual(table.mamba_allocator.available_size(), free)
        copy = cc.l2_transfer_engine.submit_device_to_host
        copy.return_value.finish_event.synchronize.assert_called_once()
        self.assertEqual(copy.call_args.args[0][0].device_indices.item(), source)
        op = cc.backup_queue.get_nowait()
        self.assertTrue(op.checkpoint_only)
        self.assertEqual(op.start_page, 7)
        self.assertEqual(op.hash_value, ["page-8"])
        self.assertEqual(len(op.prefix_keys), 7)
        self.assertEqual(op.pool_transfers[0].name, PoolName.MAMBA)
        self.assertEqual(op.pool_transfers[0].keys, op.hash_value)
        cc._page_backup_with_stable_layout(op)
        cc.storage_backend.batch_set_v2.assert_called_once()
        cc._page_backup_kv_with_trace.assert_not_called()
        pool.free.assert_not_called()
        cc.ack_backup_queue.put(op)
        cache._drain_storage_control_queues_impl(0, 0, 1, 0, {}, False)
        cache._release_storage_backup(op.id)
        pool.free.assert_called_once_with(pool.alloc.return_value)
        self.assertFalse(cache.ongoing_backup)

    def test_transfer_error_releases_slots_and_queues_skip(self):
        cache, allocator, table, cc, pool = self._writer()
        free = table.mamba_allocator.available_size()
        req = _request(table, allocator, list(range(12)), "error")
        req.finished_reason = FINISH_LENGTH(length=0)
        req.kv.mamba_last_track_seqlen = 8
        cache.enable_storage = cache.tree_core.enable_storage = True
        cc.l2_transfer_engine.submit_device_to_host.side_effect = RuntimeError("D2H")
        with (
            mock.patch(
                "sglang.srt.mem_cache.utils.get_storage_hash_str",
                return_value=[str(i) for i in range(12)],
            ),
            self.assertRaisesRegex(RuntimeError, "D2H"),
        ):
            release_kv_cache(req, cache, checkpoint=True)
        self.assertEqual(table.mamba_allocator.available_size(), free)
        op = cc.backup_queue.get_nowait()
        self.assertEqual(op.pool_transfers, [])
        cache._release_storage_backup(op.id)
        pool.free.assert_called_once_with(pool.alloc.return_value)

    def test_single_slot_overlap_at_finish(self):
        cache, allocator, table, cc, pool = self._writer()
        req = _request(table, allocator, list(range(12)), "overlap")
        req.kv.mamba_last_track_idx = 0
        req.kv.mamba_last_track_seqlen = 8
        module = "sglang.srt.mem_cache.unified_radix_cache"
        with (
            mock.patch.object(table, "mamba_ping_pong_track_buffer_size", 1),
            mock.patch(module + ".get_schedule") as schedule,
            mock.patch(module + ".get_spec") as spec,
            mock.patch(module + ".mamba_track_grid", return_value=8),
            mock.patch(module + ".max_speculative_num_draft_tokens", return_value=2),
        ):
            schedule.return_value.disable_overlap_schedule = False
            spec.return_value.speculative_algorithm = None
            guard = cache._decode_checkpoint_may_be_overwritten
            self.assertFalse(guard(req, 8))
            req.kv.kv_committed_len = 16
            self.assertTrue(guard(req, 8))
            req.kv.kv_committed_len = 12
            spec.return_value.speculative_algorithm = "DFLASH"
            self.assertFalse(guard(req, 8))
            req.kv.kv_committed_len = 14
            self.assertTrue(guard(req, 8))
            req.kv.kv_committed_len = 12
            req.grammar = mock.Mock()
            self.assertTrue(guard(req, 8))
            cache._stage_decode_checkpoint(req, 1, 12)
            op = cc.backup_queue.get_nowait()
            cache._release_storage_backup(op.id)
            pool.alloc.assert_not_called()
            cc.l2_transfer_engine.submit_device_to_host.assert_not_called()
            schedule.return_value.disable_overlap_schedule = True
            self.assertFalse(guard(req, 8))
        release_kv_cache(req, cache, checkpoint=False)

    def test_single_slot_stages_only_valid_boundary(self):
        cache, allocator, table, cc, pool = self._writer()
        req = _request(table, allocator, list(range(12)), "single")
        req.kv.mamba_last_track_idx = 0
        req.kv.mamba_prev_track_seqlen = 8
        req.kv.mamba_last_track_seqlen = 16
        module = "sglang.srt.mem_cache.unified_radix_cache"
        with (
            mock.patch.object(table, "mamba_ping_pong_track_buffer_size", 1),
            mock.patch(module + ".get_schedule") as schedule,
            mock.patch(module + ".get_spec") as spec,
            mock.patch(module + ".mamba_track_grid", return_value=8),
            mock.patch.object(cache, "get_prefix_hash_values", return_value=[]),
            mock.patch.object(
                cache.tree_core, "get_hash_values", return_value=list(range(12))
            ),
        ):
            schedule.return_value.disable_overlap_schedule = False
            spec.return_value.speculative_algorithm = None
            cache._stage_decode_checkpoint(req, 1, 12)
            op = cc.backup_queue.get_nowait()
            self.assertEqual(op.pool_transfers, [])
            cache._release_storage_backup(op.id)
            pool.alloc.assert_not_called()

            req.kv.mamba_last_track_seqlen = 8
            cache._stage_decode_checkpoint(req, 1, 12)
            op = cc.backup_queue.get_nowait()
            self.assertEqual(op.start_page, 7)
            self.assertEqual(op.hash_value, [7])
            cache._release_storage_backup(op.id)
            pool.free.assert_called_once()
        release_kv_cache(req, cache, checkpoint=False)

    def test_dynamic_host_handoff_waits_in_storage_worker(self):
        from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
        from sglang.srt.mem_cache.unified_cache.dynamic_mamba import (
            DynamicMamba,
            TrackingLease,
        )

        cache, allocator, table, cc, pool = self._writer()
        cc.io_backend = "kernel"
        cache.dynamic_mamba = tracker = DynamicMamba(
            SimpleNamespace(
                mamba_allocator=MambaSlotAllocator(9, "cpu"),
                mamba_pool=SimpleNamespace(size=9),
                device="cpu",
            )
        )
        req = _request(table, allocator, list(range(12)), "dynamic")
        req.finished_reason = FINISH_LENGTH(length=0)
        cache.enable_storage = cache.tree_core.enable_storage = True
        tracker.allocator.alloc(8)
        tracker.leases[req] = TrackingLease(tracker.allocator.alloc(1), refs=1)
        tracker._copy(cache, req, 8)
        copy = cc.l2_transfer_engine.submit_device_to_host
        event = copy.return_value.finish_event
        with mock.patch(
            "sglang.srt.mem_cache.utils.get_storage_hash_str",
            return_value=[f"page-{i}" for i in range(1, 13)],
        ):
            release_kv_cache(req, cache, checkpoint=True)
        cache.unlock(req.lock)
        self.assertFalse(tracker.host)
        op = cc.backup_queue.get_nowait()
        self.assertEqual(op.hash_value, ["page-8"])
        copy.assert_called_once()
        event.synchronize.assert_not_called()
        cc._page_backup_with_stable_layout(op)
        event.synchronize.assert_called_once()
        tracker.reap(cache, 1)
        self.assertEqual(tracker.allocator.free_slots.tolist(), [9])
        pool.free.assert_not_called()
        cache._release_storage_backup(op.id)
        pool.free.assert_called_once_with(pool.alloc.return_value)

    def test_missing_checkpoint_queues_skip_without_writing_kv(self):
        cache, allocator, table, cc, pool = self._writer()
        req = _request(table, allocator, list(range(12)), "skip")
        cache._stage_decode_checkpoint(req, None, 12)
        op = cc.backup_queue.get_nowait()
        cc._page_backup_with_stable_layout(op)
        cc.storage_backend.batch_set_v2.assert_not_called()
        cc._page_backup_kv_with_trace.assert_not_called()
        cache._release_storage_backup(op.id)
        pool.alloc.assert_not_called()
        pool.free.assert_not_called()
        release_kv_cache(req, cache, checkpoint=False)

    def test_eagle_preserves_hybrid_prefill_token_keys(self):
        cache, _, _ = _state_free_cache(is_eagle=True)
        self.assertFalse(cache.tree_core.is_eagle)

    def test_tree_holds_no_mamba_component(self):
        cache, _, _ = _state_free_cache()
        self.assertFalse(cache.is_mamba_enabled)
        self.assertNotIn(ComponentType.MAMBA, cache.components)
        # The cache still owns the requests' state slots.
        self.assertTrue(cache.supports_mamba())
        self.assertTrue(cache.supports_full_kv_only_match())
        self.assertEqual(cache.mamba_evictable_size(), 0)
        self.assertEqual(cache.mamba_protected_size(), 0)

    def test_finished_request_is_cached_and_frees_its_slot(self):
        cache, allocator, req_to_token_pool = _state_free_cache()
        mamba_free = req_to_token_pool.mamba_allocator.available_size()
        tokens = list(range(1, 13))
        req = _request(req_to_token_pool, allocator, tokens, "finished")
        self.assertEqual(
            req_to_token_pool.mamba_allocator.available_size(), mamba_free - 1
        )
        req.finished_reason = FINISH_LENGTH(length=0)
        release_kv_cache(req, cache, checkpoint=True)
        cache.unlock(req.lock)
        self.assertFalse(req.kv.holds_mamba)
        self.assertEqual(req_to_token_pool.mamba_allocator.available_size(), mamba_free)
        # Every page of the prompt is cached; no checkpoint caps the insert.
        self.assertEqual(match_prefix(cache, tokens).device_prefix_len, len(tokens))
        cache.sanity_check()

    def test_request_released_before_kv_frees_its_slot(self):
        cache, _, req_to_token_pool = _state_free_cache()
        mamba_free = req_to_token_pool.mamba_allocator.available_size()
        req = Req(
            rid="early",
            origin_input_text="",
            origin_input_ids=array("q", [1, 2, 3]),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        # the decode pool hands out a state slot before any KV
        req.kv.mamba_pool_idx = req_to_token_pool.mamba_allocator.alloc(1)[0]
        self.assertFalse(req.kv.holds_kv)
        release_kv_cache(req, cache, checkpoint=False)
        self.assertEqual(req_to_token_pool.mamba_allocator.available_size(), mamba_free)

    def test_decode_admission_matches_full_prefix_without_state(self):
        from sglang.srt.disaggregation.decode import DecodePreallocQueue

        cache, allocator, req_to_token_pool = _state_free_cache()
        shared = list(range(1, 9))
        first = _request(req_to_token_pool, allocator, shared + [900, 901], "a")
        first.finished_reason = FINISH_LENGTH(length=0)
        release_kv_cache(first, cache, checkpoint=True)
        cache.unlock(first.lock)

        second = Req(
            rid="b",
            origin_input_text="",
            origin_input_ids=array("q", shared + [700, 701, 702]),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        acquire_rows(req_to_token_pool, req_to_token_pool.state, [second])
        queue = SimpleNamespace(
            tree_cache=cache,
            scheduler=SimpleNamespace(enable_decode_hicache=False),
            _uses_swa_tail_prealloc=lambda: False,
        )
        queue._build_decode_prefix_match = MethodType(
            DecodePreallocQueue._build_decode_prefix_match, queue
        )
        match = DecodePreallocQueue._match_prefix_and_lock(queue, second)
        self.assertEqual(match.decode_prefix_len, len(shared))
        cache.unlock(second.lock)
        cache.sanity_check()

    def test_state_shortfall_never_evicts_the_tree(self):
        cache, _, req_to_token_pool = _state_free_cache()
        allocator = req_to_token_pool.mamba_allocator
        held = allocator.alloc(allocator.available_size())
        req = Req(
            rid="short",
            origin_input_text="",
            origin_input_ids=array("q", [1]),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        with mock.patch.object(
            cache, "evict_for_alloc", side_effect=AssertionError("evicted")
        ):
            self.assertFalse(
                ensure_mamba_capacity(
                    req_to_token_pool, req_to_token_pool.state, [req], cache
                )
            )
        allocator.free(held)


if __name__ == "__main__":
    unittest.main()
