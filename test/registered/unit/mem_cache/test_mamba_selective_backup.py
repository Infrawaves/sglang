"""Sparse Mamba writes keep KV coverage and restore only complete checkpoints."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import (
    InsertParams,
    InsertResult,
)
from sglang.srt.mem_cache.buffer_mode.pipeline import BufferModePipeline
from sglang.srt.mem_cache.buffer_mode.storage_existence_cache import (
    StorageExistenceCache,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import (
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.cache_action import BackupKV
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components.full import FullComponent
from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
    BufferBackupSnapshot,
)
from sglang.srt.mem_cache.unified_radix_cache import (
    UnifiedRadixCache,
    _OngoingWriteThrough,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.tree_slots import index_slots, slot_of, tree_slots_of

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def snapshot(node=7, hashes=None):
    hashes = hashes or ["h1", "h2"]
    return BufferBackupSnapshot(
        node_id=node,
        parent_node_id=0,
        parent_is_root=True,
        parent_last_hash=None,
        hash_values=hashes,
        key=RadixKey(array("q", range(2 * len(hashes)))),
        prefix_keys=None,
    )


def pipeline(selective):
    cache = MagicMock()
    cache.page_size = 2
    cache.enable_storage = True
    cache.components = {}
    cache.sidecar_pool_specs = []
    cache.storage_existence_cache = StorageExistenceCache()
    cache.token_to_kv_pool_allocator.size_full = 128
    cache.tree_core.snapshot_buffer_backup.return_value = snapshot()
    cache.tree_core.buffer_backup_pool_keys.return_value = {
        ComponentType.MAMBA: {PoolName.MAMBA: ["h2"]}
    }
    cache.tree_core.collect_path_info.return_value = ((SimpleNamespace(path_end=4),),)
    with envs.SGLANG_HICACHE_MAMBA_REQUEST_END_ONLY.override(selective):
        result = BufferModePipeline(cache, swa_component=None, write_backlog_cap=128)
    result._backup_oversize = lambda *args: False
    return result, cache


def real_tree_core(backend):
    params = CacheInitParams(
        disable=False,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        page_size=1,
        tree_slots=tree_slots_of((ComponentType.FULL,)),
    )
    if backend == "rust":
        from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore

        return RustUnifiedTreeCore(params)
    cache = SimpleNamespace(enable_session_radix_cache=False)
    return UnifiedTreeCore(
        params,
        {
            ComponentType.FULL: FullComponent(
                cache, params, slot_of(params, ComponentType.FULL)
            )
        },
    )


def pump_insert(core, key):
    step = core.begin_insert(
        InsertParams(key=key, value=torch.arange(len(key), dtype=torch.int64))
    )
    while step.result is None:
        step = core.resume_insert()
    core.end_insert()
    return step.result


def insert(p, is_request_end, length=4, node=7):
    p.begin_insert_walk(is_request_end=is_request_end, key_len=length)
    p.enqueue_backup_intent(node)
    p.end_insert_walk()


class TestMambaSelectiveBackup(unittest.TestCase):
    def test_default_off_preserves_intermediate_and_endpoint(self):
        for source in (False, True, None):
            p, _ = pipeline(False)
            insert(p, source)
            self.assertEqual(
                [i.pool for i in p.pending_write_queue], [PoolName.KV, PoolName.MAMBA]
            )

    def test_intermediate_skip_does_not_publish_state_and_endpoint_can_follow(self):
        p, cache = pipeline(True)
        insert(p, False)
        self.assertEqual([i.pool for i in p.pending_write_queue], [PoolName.KV])
        self.assertFalse(
            cache.storage_existence_cache.pool(PoolName.MAMBA).covered(["h2"])
        )
        insert(p, True)
        self.assertEqual(
            [i.pool for i in p.pending_write_queue], [PoolName.KV, PoolName.MAMBA]
        )
        insert(p, True)
        self.assertEqual(len(p.pending_write_queue), 2)  # queued-state dedupe

    def test_endpoint_retry_respects_write_policy(self):
        for write_back, threshold, hits, prior_kv, declined, expected in (
            (False, 2, 1, False, False, []),
            (False, 2, 2, False, False, [PoolName.KV, PoolName.MAMBA]),
            (False, 1, 1, True, False, [PoolName.KV, PoolName.MAMBA]),
            (True, 2, 2, False, False, []),
            (False, 2, 2, False, True, []),
        ):
            with self.subTest(
                write_back=write_back, threshold=threshold, hits=hits, declined=declined
            ):
                p, cache = pipeline(True)
                if prior_kv:
                    insert(p, False)
                cache.disable = False
                cache.buffer_pipeline = p
                cache.is_write_back = write_back
                cache.write_through_threshold = threshold
                cache.tree_core.node_hit_count.return_value = hits
                cache.tree_core.has_ongoing_insert.return_value = False
                cache.tree_core.begin_insert.return_value = SimpleNamespace(
                    actions=[],
                    result=InsertResult(
                        prefix_len=4,
                        last_device_node=7,
                        rotation_tail_declined=declined,
                    ),
                )
                cache.tree_core.end_insert.return_value = []
                params = InsertParams(
                    key=RadixKey(array("q", range(4))),
                    is_request_end=True,
                )
                UnifiedRadixCache.insert(cache, params)
                self.assertEqual([i.pool for i in p.pending_write_queue], expected)
                self.assertIsNone(p._insert_is_request_end)

    def test_endpoint_retry_reads_hit_count_from_each_tree_core_backend(self):
        # The retry runs on the tree core the server selected; the Rust core has
        # no Python node objects, so the hit count must come through the interface.
        for backend in ("python", "rust"):
            for threshold, expected in ((2, [7]), (3, [])):
                with self.subTest(backend=backend, threshold=threshold):
                    core = real_tree_core(backend)
                    key = RadixKey(array("q", range(4)))
                    first = pump_insert(core, key)
                    second = pump_insert(core, key)
                    self.assertEqual(first.last_device_node, second.last_device_node)
                    self.assertEqual(core.node_hit_count(second.last_device_node), 2)

                    p, cache = pipeline(True)
                    cache.tree_core = core
                    cache.is_write_back = False
                    cache.write_through_threshold = threshold
                    retried = []
                    p.enqueue_backup_intent = retried.append
                    p.begin_insert_walk(is_request_end=True, key_len=4)
                    p.on_insert_complete(
                        InsertResult(
                            prefix_len=4, last_device_node=second.last_device_node
                        )
                    )
                    p.end_insert_walk()
                    self.assertEqual(
                        retried, [second.last_device_node] if expected else []
                    )

    def test_ancestor_is_not_promoted_to_request_end(self):
        p, _ = pipeline(True)
        insert(p, True, length=8)
        self.assertEqual([i.pool for i in p.pending_write_queue], [PoolName.KV])

    def test_unknown_manual_source_remains_eligible(self):
        p, _ = pipeline(True)
        insert(p, None)
        self.assertIn(PoolName.MAMBA, [i.pool for i in p.pending_write_queue])

    def test_split_keeps_original_state_key_only(self):
        p, cache = pipeline(True)
        insert(p, True)
        p._validate_backup_intent = lambda intent: None
        pieces = [snapshot(6, ["h1"]), snapshot(7, ["h2"])]
        p._split_pieces = lambda original: pieces
        cache.tree_core.buffer_backup_pool_keys.side_effect = lambda node, hashes: {
            ComponentType.MAMBA: {PoolName.MAMBA: hashes[-1:]}
        }
        p._refresh_pending_backup_intents()
        states = [i for i in p.pending_write_queue if i.pool == PoolName.MAMBA]
        self.assertEqual(
            [(i.snapshot.node_id, i.keys) for i in states],
            [(7, ["h2"])],
        )
        self.assertEqual(
            len([i for i in p.pending_write_queue if i.pool == PoolName.KV]), 2
        )

    def test_request_provenance_including_prefill_completion(self):
        class Captured(Exception):
            pass

        for finished, mode, length, expected in (
            (False, "prefill", 2, False),
            (False, "prefill", 4, True),
            (False, "null", 4, False),
            (True, "null", 4, True),
        ):
            with self.subTest(finished=finished, mode=mode, length=length):
                cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
                cache.disable = False
                cache.tree_core = SimpleNamespace(is_eagle=False, page_size=2)
                cache._components_tuple = ()
                cache.components = {}
                cache.linker = None
                cache.req_to_token_pool = SimpleNamespace(
                    req_to_token=torch.arange(4).reshape(1, 4)
                )
                req = SimpleNamespace(
                    finished=lambda: finished,
                    full_untruncated_fill_ids=array("q", range(4)),
                    origin_input_ids=array("q", range(4)),
                    priority=0,
                    session_id=None,
                    kv_rotation_base=None,
                    extra_key=None,
                    cache_salt=None,
                    kv=SimpleNamespace(
                        req_pool_idx=0, cache_protected_len=0, cache_inserted_len=0
                    ),
                )

                def capture(params):
                    self.assertEqual(params.is_request_end, expected)
                    raise Captured

                cache.insert = capture
                with patch(
                    "sglang.srt.mem_cache.unified_radix_cache.get_disagg",
                    return_value=SimpleNamespace(disaggregation_mode=mode),
                ):
                    with self.assertRaises(Captured):
                        cache._checkpoint_into_tree(req, up_to=length)


def make_cache_mode_stub(selective: bool):
    cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
    cache.disable = False
    cache.buffer_pipeline = None
    cache.cache_controller = MagicMock()
    cache.tree_core = MagicMock()
    cache.is_write_back = False
    cache.write_through_threshold = 1
    cache._mamba_request_end_only = selective
    cache._insert_is_request_end = None
    cache._insert_key_len = 0
    cache.ongoing_write_through = {}
    cache._deferred_mamba_endpoint_retries = {}
    cache.kda_l3_stats = None
    cache.sidecar_pool_specs = []
    cache.tree_core.has_ongoing_insert.return_value = False
    cache.tree_core.is_root.return_value = False
    cache.tree_core.is_backuped.return_value = True
    cache.tree_core.node_hit_count.return_value = 1
    cache.tree_core.rotation_phase_of.return_value = None
    cache.tree_core.mark_write_through_pending.side_effect = (
        lambda node_ids, ack_id: list(node_ids)
    )
    cache.tree_core.collect_path_info.side_effect = lambda ids: tuple(
        (SimpleNamespace(path_end=4),) for _ in ids
    )
    cache.tree_core.get_component_device_value.return_value = torch.arange(
        4, dtype=torch.int64
    )
    cache.inc_lock_ref = MagicMock(
        return_value=SimpleNamespace(to_dec_params=lambda: "lock")
    )
    cache._execute_kv_backup = MagicMock(
        side_effect=lambda nid, dev, comp, side: torch.empty(
            dev.numel(), dtype=torch.int64
        )
    )
    cache.flush_pending_backups = MagicMock()
    return cache


class TestCacheModeMambaSelectiveBackup(unittest.TestCase):
    def test_default_off_keeps_mamba_for_all_sources(self):
        for source in (False, True, None):
            cache = make_cache_mode_stub(False)
            cache._insert_is_request_end = source
            cache._insert_key_len = 4
            mamba_xfer = PoolTransfer(
                name=PoolName.MAMBA, device_indices=torch.tensor([0])
            )
            cache.tree_core.build_backup_spec.return_value = (
                torch.arange(4, dtype=torch.int64),
                {ComponentType.MAMBA: [mamba_xfer]},
            )
            cache._execute_and_commit_kv_backup(BackupKV(node_ids=[7]))
            committed = cache.tree_core.commit_backup.call_args[0][2]
            self.assertIn(ComponentType.MAMBA, committed)

    def test_intermediate_skips_mamba_while_keeping_kv_and_swa(self):
        cache = make_cache_mode_stub(True)
        cache._insert_is_request_end = False
        cache._insert_key_len = 4
        mamba_xfer = PoolTransfer(
            name=PoolName.MAMBA, device_indices=torch.tensor([0])
        )
        swa_xfer = PoolTransfer(
            name=PoolName.SWA, device_indices=torch.arange(4, dtype=torch.int64)
        )
        cache.tree_core.build_backup_spec.return_value = (
            torch.arange(4, dtype=torch.int64),
            {ComponentType.MAMBA: [mamba_xfer], ComponentType.SWA: [swa_xfer]},
        )
        cache._execute_and_commit_kv_backup(BackupKV(node_ids=[7]))
        _, dev, comp_passed, _ = cache._execute_kv_backup.call_args[0]
        self.assertEqual(dev.numel(), 4)
        self.assertNotIn(ComponentType.MAMBA, comp_passed)
        self.assertIn(ComponentType.SWA, comp_passed)
        committed = cache.tree_core.commit_backup.call_args[0][2]
        self.assertNotIn(ComponentType.MAMBA, committed)
        self.assertIn(ComponentType.SWA, committed)

    def test_endpoint_keeps_leaf_mamba_but_skips_ancestor_mamba(self):
        cache = make_cache_mode_stub(True)
        cache._insert_is_request_end = True
        cache._insert_key_len = 8
        path_ends = {5: 4, 7: 8}
        cache.tree_core.collect_path_info.side_effect = lambda ids: tuple(
            (SimpleNamespace(path_end=path_ends[nid]),) for nid in ids
        )
        cache.tree_core.build_backup_spec.side_effect = lambda nid: (
            torch.arange(4, dtype=torch.int64),
            {
                ComponentType.MAMBA: [
                    PoolTransfer(name=PoolName.MAMBA, device_indices=torch.tensor([nid]))
                ]
            },
        )
        cache._execute_and_commit_kv_backup(BackupKV(node_ids=[5, 7]))
        calls = cache.tree_core.commit_backup.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0][0], 5)
        self.assertNotIn(ComponentType.MAMBA, calls[0][0][2])
        self.assertEqual(calls[1][0][0], 7)
        self.assertIn(ComponentType.MAMBA, calls[1][0][2])

    def test_manual_and_write_back_sources_keep_mamba(self):
        cache = make_cache_mode_stub(True)
        # Outside an insert walk (_insert_is_request_end is None), Mamba stays eligible.
        mamba_xfer = PoolTransfer(
            name=PoolName.MAMBA, device_indices=torch.tensor([0])
        )
        cache.tree_core.build_backup_spec.return_value = (
            torch.arange(4, dtype=torch.int64),
            {ComponentType.MAMBA: [mamba_xfer]},
        )
        cache._execute_and_commit_kv_backup(BackupKV(node_ids=[7]), write_back=True)
        committed = cache.tree_core.commit_backup.call_args[0][2]
        self.assertIn(ComponentType.MAMBA, committed)

    def test_endpoint_retry_promotes_formerly_intermediate_node_respecting_policy(self):
        for write_back, threshold, hits, declined, should_backup in (
            (False, 1, 1, False, True),
            (False, 2, 1, False, False),
            (False, 2, 2, False, True),
            (True, 1, 2, False, False),
            (False, 1, 2, True, False),
        ):
            with self.subTest(
                write_back=write_back,
                threshold=threshold,
                hits=hits,
                declined=declined,
            ):
                cache = make_cache_mode_stub(True)
                cache.is_write_back = write_back
                cache.write_through_threshold = threshold
                cache.tree_core.node_hit_count.return_value = hits
                cache.tree_core.begin_insert.return_value = SimpleNamespace(
                    actions=[],
                    result=InsertResult(
                        prefix_len=4,
                        last_device_node=7,
                        rotation_tail_declined=declined,
                    ),
                )
                cache.tree_core.end_insert.return_value = []
                mamba_xfer = PoolTransfer(
                    name=PoolName.MAMBA, device_indices=torch.tensor([0])
                )
                cache.tree_core.build_backup_spec.return_value = (
                    torch.empty(0, dtype=torch.int64),
                    {ComponentType.MAMBA: [mamba_xfer]},
                )
                cache.insert(
                    InsertParams(
                        key=RadixKey(array("q", range(4))),
                        is_request_end=True,
                    )
                )
                if should_backup:
                    cache.tree_core.commit_backup.assert_called_once()
                    _, host_idx, committed = cache.tree_core.commit_backup.call_args[0]
                    self.assertEqual(host_idx.numel(), 0)
                    self.assertIn(ComponentType.MAMBA, committed)
                else:
                    cache.tree_core.commit_backup.assert_not_called()
                self.assertIsNone(cache._insert_is_request_end)
                self.assertEqual(cache._insert_key_len, 0)

    def test_endpoint_retry_defers_while_kv_write_through_pending_and_drains(self):
        cache = make_cache_mode_stub(True)
        # Simulate an in-flight KV-only write-through covering node 7 (even via split).
        cache.ongoing_write_through[99] = _OngoingWriteThrough(99, "lock", [5, 7])
        mamba_xfer = PoolTransfer(
            name=PoolName.MAMBA, device_indices=torch.tensor([0])
        )
        cache.tree_core.build_backup_spec.return_value = (
            torch.empty(0, dtype=torch.int64),
            {ComponentType.MAMBA: [mamba_xfer]},
        )
        cache.tree_core.begin_insert.return_value = SimpleNamespace(
            actions=[],
            result=InsertResult(prefix_len=4, last_device_node=7),
        )
        cache.tree_core.end_insert.return_value = []

        cache.insert(
            InsertParams(
                key=RadixKey(array("q", range(4))),
                is_request_end=True,
            )
        )
        # Must defer rather than overwriting ongoing_write_through.
        cache.tree_core.commit_backup.assert_not_called()
        self.assertEqual(cache._deferred_mamba_endpoint_retries, {7: 4})

        # While still pending, draining is a no-op.
        cache._drain_deferred_mamba_endpoint_retries()
        cache.tree_core.commit_backup.assert_not_called()
        self.assertEqual(cache._deferred_mamba_endpoint_retries, {7: 4})

        # Once the KV-only write-through completes, draining submits Mamba-only D2H.
        cache.ongoing_write_through.pop(99)
        cache._drain_deferred_mamba_endpoint_retries()
        self.assertEqual(cache._deferred_mamba_endpoint_retries, {})
        cache.tree_core.commit_backup.assert_called_once()
        _, host_idx, committed = cache.tree_core.commit_backup.call_args[0]
        self.assertEqual(host_idx.numel(), 0)
        self.assertIn(ComponentType.MAMBA, committed)
        cache.flush_pending_backups.assert_called_once()

    def test_deferred_retry_ignores_deleted_or_reused_node(self):
        cache = make_cache_mode_stub(True)
        cache._deferred_mamba_endpoint_retries = {7: 4, 8: 8}

        def path_info(ids):
            nid = ids[0]
            if nid == 7:
                raise KeyError(nid)  # deleted
            return ((SimpleNamespace(path_end=12),),)  # reused at different depth

        cache.tree_core.collect_path_info.side_effect = path_info
        cache._drain_deferred_mamba_endpoint_retries()
        self.assertEqual(cache._deferred_mamba_endpoint_retries, {})
        cache.tree_core.commit_backup.assert_not_called()
        cache.flush_pending_backups.assert_not_called()

    def test_kda_l3_stats_refreshes_class_on_endpoint_promotion(self):
        cache = make_cache_mode_stub(True)
        cache.tree_core.is_eagle = False
        cache.page_size = 2
        cache.enable_session_radix_cache = False
        cache.components = {}
        cache._components_tuple = ()
        cache.linker = None
        cache._mamba_host_only_checkpoint = lambda: False
        cache.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.arange(4, dtype=torch.int64).reshape(1, 4),
            write=MagicMock(),
        )
        cache.path_device_indices = MagicMock(
            return_value=torch.arange(4, dtype=torch.int64)
        )
        cache.unlock = MagicMock()
        cache.lock = MagicMock(return_value="new-lock")
        cache.slot_id = MagicMock(return_value=None)
        cache.kda_l3_stats = MagicMock()

        def fake_insert(params):
            params.mamba_value = torch.tensor([0])
            return InsertResult(
                prefix_len=4,
                last_device_node=7,
                mamba_exist=True,
            )

        cache.insert = fake_insert
        req = SimpleNamespace(
            rid="req-promote",
            finished=lambda: True,
            full_untruncated_fill_ids=array("q", range(4)),
            origin_input_ids=array("q", range(4)),
            priority=0,
            session_id=None,
            kv_rotation_base=None,
            extra_key=None,
            cache_salt=None,
            mamba_branching_seqlen=None,
            lock=None,
            last_node=None,
            kv=SimpleNamespace(
                req_pool_idx=0,
                cache_protected_len=0,
                cache_inserted_len=0,
                record_insert=lambda n: None,
                protect_prefix=lambda n: None,
            ),
        )
        cache._checkpoint_into_tree(req, up_to=4)
        cache.kda_l3_stats.on_insert.assert_called_once_with(
            7,
            rid="req-promote",
            position=4,
            prompt_len=4,
            is_request_end=True,
            branching_seqlen=None,
        )

    def test_allocate_host_transfers_empty_kv_skips_anchor_alloc(self):
        controller = HybridCacheController.__new__(HybridCacheController)
        controller._uses_shared_host_domain = lambda extra_pools: False
        controller.mem_pool_host = MagicMock()
        mamba_xfer = PoolTransfer(
            name=PoolName.MAMBA,
            device_indices=torch.tensor([3], dtype=torch.int64),
        )
        resolved_mamba = PoolTransfer(
            name=PoolName.MAMBA,
            device_indices=torch.tensor([3], dtype=torch.int64),
            host_indices=torch.tensor([9], dtype=torch.int64),
        )
        controller.mem_pool_host.resolve_host_transfers.return_value = [resolved_mamba]

        empty_dev = torch.empty((0,), dtype=torch.int64)
        allocation = controller.allocate_host_transfers(
            empty_dev, [mamba_xfer], start_owner=0
        )
        self.assertIsNotNone(allocation)
        host_indices, pool_transfers = allocation
        self.assertEqual(host_indices.numel(), 0)
        self.assertEqual(pool_transfers, [resolved_mamba])
        controller.mem_pool_host.alloc.assert_not_called()

        # Rollback when side-pool allocation fails must not free empty anchor slots.
        controller.mem_pool_host.resolve_host_transfers.return_value = None
        self.assertIsNone(
            controller.allocate_host_transfers(empty_dev, [mamba_xfer], start_owner=0)
        )
        controller.mem_pool_host.free.assert_not_called()

    def test_real_tree_core_intermediate_then_endpoint_promotion(self):
        allocator = MagicMock()
        allocator.device = torch.device("cpu")
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=SimpleNamespace(holds_state_slots=True),
            token_to_kv_pool_allocator=allocator,
            page_size=2,
            enable_mamba_extra_buffer=True,
            tree_slots=tree_slots_of(
                (ComponentType.FULL, ComponentType.MAMBA), checkpoint_interval=2
            ),
        )
        with get_context().override_server_args(
            model_path="dummy",
            page_size=2,
            enable_hierarchical_cache=True,
            hicache_write_policy="write_through",
            _mamba_cache_chunk_size=2,
            mamba_max_states_per_path=-1,
        ):
            cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
            cache.disable = False
            cache.enable_session_radix_cache = False
            cache.req_to_token_pool = params.req_to_token_pool
            cache.token_to_kv_pool_allocator = allocator
            cache.kv_storage = MagicMock(return_value=MagicMock())
            cache.host_memory_mode = "cache"
            cache.buffer_pipeline = None
            cache.linker = None
            cache.insert_session_id = None
            cache._mamba_request_end_only = True
            cache._insert_is_request_end = None
            cache._insert_key_len = 0
            cache.ongoing_write_through = {}
            cache._deferred_mamba_endpoint_retries = {}
            cache.sidecar_pool_specs = []
            cache.kda_l3_stats = None
            cache.cache_controller = MagicMock()
            cache.components = {
                ComponentType.FULL: FullComponent(
                    cache, params, slot_of(params, ComponentType.FULL)
                ),
                ComponentType.MAMBA: MambaComponent(
                    cache, params, slot_of(params, ComponentType.MAMBA)
                ),
            }
            cache._components_tuple = tuple(cache.components.values())
            cache.tree_components = tuple(cache.components.keys())
            index_slots(cache, cache.components)
            core = UnifiedTreeCore(params, cache.components)
            cache.tree_core = core
            for comp in cache.components.values():
                comp.tree_core = core
            core.set_hicache_enabled()
            cache.is_write_back = False
            cache.enable_storage = False
            cache.write_through_threshold = 1

            mamba_host_pool = MagicMock()
            mamba_host_pool.available_size.return_value = 8
            cache.components[ComponentType.MAMBA]._mamba_pool_host = mamba_host_pool
            cache.host_pool_group = MagicMock()
            cache.host_pool_group.get_pool.return_value = mamba_host_pool

            backups: list[tuple[int, int, list[PoolName]]] = []
            next_host_kv = 100
            next_host_mamba = 50

            def fake_exec_kv_backup(node_id, dev, comp_xfers, sidecar_xfers):
                nonlocal next_host_kv, next_host_mamba
                pools = [t.name for xfers in comp_xfers.values() for t in xfers]
                backups.append((node_id, dev.numel(), pools))
                for xfers in comp_xfers.values():
                    for xfer in xfers:
                        if xfer.name == PoolName.MAMBA:
                            xfer.host_indices = torch.tensor(
                                [next_host_mamba], dtype=torch.int64
                            )
                            next_host_mamba += 1
                if dev.numel() == 0:
                    return torch.empty((0,), dtype=torch.int64)
                out = torch.arange(
                    next_host_kv, next_host_kv + dev.numel(), dtype=torch.int64
                )
                next_host_kv += dev.numel()
                return out

            cache._execute_kv_backup = fake_exec_kv_backup
            cache._build_backup_sidecar = lambda dev, comp: []

            key = RadixKey(array("q", [1, 2, 3, 4]))
            # 1) Intermediate chunk insert: Full KV backs up, Mamba is skipped.
            res1 = cache.insert(
                InsertParams(
                    key=key,
                    value=torch.arange(4, dtype=torch.int64),
                    mamba_value=torch.tensor([7], dtype=torch.int64),
                    is_request_end=False,
                )
            )
            node_id = res1.last_device_node
            core.node_by_id(node_id).hash_value = ["h1", "h2"]
            self.assertTrue(core.is_backuped(node_id))
            self.assertEqual(backups, [(node_id, 4, [])])
            spec_after_intermediate = core.build_storage_backup_spec(node_id, False)
            self.assertIsNotNone(spec_after_intermediate)
            self.assertNotIn(ComponentType.MAMBA, spec_after_intermediate.comp_xfers)

            # Finish KV-only write-through D2H ACK.
            cache._finish_write_through_ack(node_id)
            self.assertEqual(cache.ongoing_write_through, {})

            # 2) Later request ends on the same prefix: promotes Mamba-only backup
            #    while preserving existing Full KV host backup.
            res2 = cache.insert(
                InsertParams(
                    key=key,
                    value=torch.arange(4, dtype=torch.int64),
                    mamba_value=torch.tensor([7], dtype=torch.int64),
                    is_request_end=True,
                )
            )
            self.assertEqual(res2.last_device_node, node_id)
            self.assertEqual(
                backups, [(node_id, 4, []), (node_id, 0, [PoolName.MAMBA])]
            )
            spec_after_endpoint = core.build_storage_backup_spec(node_id, False)
            self.assertIsNotNone(spec_after_endpoint)
            self.assertEqual(
                spec_after_endpoint.host_value.tolist(), [100, 101, 102, 103]
            )
            self.assertIn(ComponentType.MAMBA, spec_after_endpoint.comp_xfers)
            self.assertEqual(
                spec_after_endpoint.comp_xfers[ComponentType.MAMBA][0]
                .host_indices.tolist(),
                [50],
            )
            self.assertEqual(
                spec_after_endpoint.comp_xfers[ComponentType.MAMBA][0].keys,
                ["h2"],
            )
            cache._finish_write_through_ack(node_id)

            # 3) Repeated endpoint insert on already-promoted node is a no-op.
            cache.insert(
                InsertParams(
                    key=key,
                    value=torch.arange(4, dtype=torch.int64),
                    mamba_value=torch.tensor([7], dtype=torch.int64),
                    is_request_end=True,
                )
            )
            self.assertEqual(len(backups), 2)


if __name__ == "__main__":
    unittest.main()
