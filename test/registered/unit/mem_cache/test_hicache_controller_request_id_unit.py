"""Unit tests for hybrid-controller request context propagation.

The trace context logic is intentionally scoped to ``HybridCacheController``;
the generic ``HiCacheController`` remains unchanged. These tests verify that
all storage RPCs issued by the hybrid controller carry request/caller metadata
in ``HiCacheStorageExtraInfo.extra_info``.
"""

import threading
import unittest
from types import SimpleNamespace
from unittest import mock
from unittest.mock import MagicMock

import sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller as hybrid_cc_module
from sglang.srt.managers.cache_controller import PrefetchAck
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageExtraInfo,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _hybrid_ctrl(page_size=2):
    ctrl = HybridCacheController.__new__(HybridCacheController)
    ctrl.page_size = page_size
    ctrl.storage_stop_event = threading.Event()
    ctrl._host_pool_schemas = []
    ctrl.mem_pool_host = SimpleNamespace(entry_map={PoolName.KV: object()})
    ctrl.storage_backend = MagicMock()
    return ctrl


class TestHybridCacheControllerRequestId(CustomTestCase):
    def test_grouped_read_preserves_plan_and_absolute_start(self):
        ctrl = _hybrid_ctrl()
        ctrl.page_get_func = MagicMock(return_value=3)
        plans = {PoolName.KV: object()}
        extra = HiCacheStorageExtraInfo(
            prefix_keys=["prefix"], start_page=5, storage_plans=plans
        )
        op = SimpleNamespace(
            kv_event_metadata=None, request_id="grouped", trace_ctx=object()
        )
        with mock.patch.object(
            hybrid_cc_module, "get_thread_caller_info", return_value=None
        ):
            count = ctrl._page_transfer_kv_batch(
                op, ["a", "b", "c"], list(range(6)), extra, []
            )
        forwarded = ctrl.page_get_func.call_args.args[3]
        self.assertEqual(count, 3)
        self.assertEqual(forwarded.start_page, 5)
        self.assertIs(forwarded.storage_plans, plans)
        self.assertEqual(forwarded.prefix_keys, ["prefix"])
        self.assertEqual(forwarded.extra_info, {"request_id": "grouped"})
        self.assertIsNone(extra.extra_info)

    def test_grouped_backup_batches_end_at_absolute_group_edges(self):
        ctrl = _hybrid_ctrl()
        ctrl.storage_page_group = 4
        ctrl.page_set_func = MagicMock(return_value=True)
        op = SimpleNamespace(
            kv_event_metadata=None,
            prefix_keys=["prefix"],
            start_page=3,
            hash_value=[str(i) for i in range(10)],
            host_indices=list(range(20)),
            completed_tokens=0,
            trace_ctx=object(),
        )
        with mock.patch.object(hybrid_cc_module, "STORAGE_BATCH_SIZE", 8):
            ctrl._page_backup_kv_with_trace(op)
        calls = ctrl.page_set_func.call_args_list
        self.assertEqual([c.args[2].start_page for c in calls], [3, 8])
        self.assertEqual(
            [c.args[0] for c in calls], [op.hash_value[:5], op.hash_value[5:]]
        )
        self.assertEqual(
            [c.args[1] for c in calls], [list(range(10)), list(range(10, 20))]
        )
        self.assertEqual(calls[1].args[2].prefix_keys, ["prefix"] + op.hash_value[:5])
        self.assertEqual(op.completed_tokens, 20)

    def test_grouped_hit_sync_intersects_endpoints_and_partial_allocation(self):
        ctrl = _hybrid_ctrl()
        ctrl.storage_page_group = 4
        ctrl.enable_diagnostic_metrics = False
        ctrl.prefetch_hits_sync_groups = []
        op = hybrid_cc_module.PrefetchOperation(
            CacheRequestHandle("grouped", 0), list(range(16)), pool_transfers=[]
        )
        op.all_hash_values = [str(i) for i in range(8)]
        op.pool_storage_result = PoolTransferResult(8, {}, [4, 8])
        op.prefetch_kv_page_offset = 0

        def reduce_remote_endpoints(packed, *args):
            # The other rank can restore 4 and 6 pages; scalar MIN would pick 6.
            packed[8] = 0

        ctrl._all_reduce = reduce_remote_endpoints
        self.assertEqual(ctrl._sync_prefetch_hit_query(op, 16), 8)
        self.assertEqual(op.agreed_restorable_pages, [4])
        self.assertEqual(ctrl._floor_to_restorable(op, 6), 0)
        self.assertEqual(ctrl._floor_to_restorable(op, 12), 8)
        op.prefetch_kv_page_offset = 1
        self.assertEqual(ctrl._floor_to_restorable(op, 8), 6)

    def test_thread_trace_info_registers_storage_config_ranks(self):
        """Hybrid storage threads read rank placement from storage_config."""
        ctrl = _hybrid_ctrl()
        ctrl.storage_config = SimpleNamespace(tp_rank=2, dp_rank=1, pp_rank=3)
        with mock.patch.object(hybrid_cc_module, "trace_set_thread_info") as set_info:
            ctrl._register_thread_trace_info("Prefetch")

        set_info.assert_called_once_with("Prefetch", 2, 1, 3)

    def test_thread_trace_info_defaults_missing_config_ranks_to_none(self):
        ctrl = _hybrid_ctrl()
        ctrl.storage_config = SimpleNamespace()
        with mock.patch.object(hybrid_cc_module, "trace_set_thread_info") as set_info:
            ctrl._register_thread_trace_info("Backup")

        set_info.assert_called_once_with("Backup", None, None, None)

    def test_storage_hit_query_no_pools_uses_batch_exists_with_request_id(self):
        ctrl = _hybrid_ctrl()
        ctrl.storage_backend.batch_exists.return_value = 2

        op = SimpleNamespace(
            kv_event_metadata=None,
            token_ids=[1, 2, 3],
            last_hash=None,
            start_page=0,
            prefix_keys=["p0"],
            request_id="r-1",
            pool_transfers=None,
            pool_storage_result=MagicMock(),
            assume_stored=False,
        )
        with (
            mock.patch.object(
                hybrid_cc_module, "get_thread_caller_info", return_value=None
            ),
            mock.patch.object(
                hybrid_cc_module,
                "get_storage_hash_str",
                return_value=["h0", "h1", "h2"],
            ),
        ):
            hash_value, count = ctrl._storage_hit_query(op)
            extra = ctrl.storage_backend.batch_exists.call_args[0][1]

        self.assertEqual(extra.prefix_keys, ["p0"])
        self.assertEqual(extra.extra_info, {"request_id": "r-1"})
        op.pool_storage_result.update_kv_hit_pages.assert_called_once_with(2)
        self.assertEqual(hash_value, ["h0", "h1"])
        self.assertEqual(count, 2 * ctrl.page_size)

    def test_storage_hit_query_with_pools_uses_batch_exists_v2_with_request_id(self):
        ctrl = _hybrid_ctrl()
        ctrl.storage_backend.batch_exists_v2.return_value = PoolTransferResult(
            kv_hit_pages=2, extra_pool_hit_pages={}
        )

        transfers = [PoolTransfer(name=PoolName.SWA, indices_from_pool=None)]
        op = SimpleNamespace(
            kv_event_metadata=None,
            token_ids=[1, 2, 3],
            last_hash=None,
            start_page=0,
            prefix_keys=["p0"],
            request_id="r-1",
            pool_transfers=transfers,
            pool_storage_result=MagicMock(),
            assume_stored=False,
        )
        with (
            mock.patch.object(
                hybrid_cc_module, "get_thread_caller_info", return_value=None
            ),
            mock.patch.object(
                hybrid_cc_module,
                "get_storage_hash_str",
                return_value=["h0", "h1", "h2"],
            ),
        ):
            ctrl._storage_hit_query(op)

        args = ctrl.storage_backend.batch_exists_v2.call_args[0]
        self.assertEqual(args[0], ["h0", "h1", "h2"])
        self.assertEqual(args[1], transfers)
        self.assertEqual(args[2].prefix_keys, ["p0"])
        self.assertEqual(args[2].extra_info, {"request_id": "r-1"})

    def test_storage_hit_query_injects_caller_attribution(self):
        ctrl = _hybrid_ctrl()
        ctrl.storage_backend.batch_exists.return_value = 2
        op = SimpleNamespace(
            kv_event_metadata=None,
            token_ids=[1, 2],
            last_hash=None,
            start_page=0,
            prefix_keys=None,
            request_id="r-1",
            pool_transfers=None,
            pool_storage_result=MagicMock(),
            assume_stored=False,
        )
        with (
            mock.patch.object(
                hybrid_cc_module,
                "get_thread_caller_info",
                return_value=("sglang-tp1", "Prefetch"),
            ),
            mock.patch.object(
                hybrid_cc_module, "get_storage_hash_str", return_value=["h0", "h1"]
            ),
        ):
            ctrl._storage_hit_query(op)

        extra = ctrl.storage_backend.batch_exists.call_args[0][1]
        self.assertEqual(
            extra.extra_info,
            {
                "caller_id": "sglang-tp1",
                "caller_role": "Prefetch",
                "request_id": "r-1",
            },
        )

    def test_storage_hit_query_forwards_exported_trace_fields(self):
        ctrl = _hybrid_ctrl()
        ctrl.storage_backend.batch_exists.return_value = 2
        op = SimpleNamespace(
            kv_event_metadata=None,
            token_ids=[1, 2],
            last_hash=None,
            start_page=0,
            prefix_keys=None,
            request_id="r-1",
            pool_transfers=None,
            pool_storage_result=MagicMock(),
            assume_stored=False,
            trace_ctx=object(),
            trace_id="0" * 31 + "1",
            span_id="0" * 15 + "2",
        )
        with (
            mock.patch.object(
                hybrid_cc_module,
                "get_thread_caller_info",
                return_value=("sglang-tp1", "Prefetch"),
            ),
            mock.patch.object(
                hybrid_cc_module, "get_storage_hash_str", return_value=["h0", "h1"]
            ),
        ):
            ctrl._storage_hit_query(op)

        extra = ctrl.storage_backend.batch_exists.call_args[0][1]
        self.assertEqual(
            extra.extra_info,
            {
                "caller_id": "sglang-tp1",
                "caller_role": "Prefetch",
                "request_id": "r-1",
                "trace_id": "0" * 31 + "1",
                "span_id": "0" * 15 + "2",
            },
        )

    def test_page_transfer_kv_batch_forwards_request_id_to_kv_and_sidecar(self):
        ctrl = _hybrid_ctrl(page_size=2)
        ctrl.page_get_func = MagicMock(return_value=3)
        ctrl.storage_backend.batch_get_v2.return_value = {"indexer": [True, True, True]}

        transfers = [PoolTransfer(name=PoolName.INDEXER, indices_from_pool=PoolName.KV)]
        op = SimpleNamespace(
            kv_event_metadata=None,
            request_id="r-1",
            trace_ctx=object(),
        )
        ctrl._page_transfer_kv_batch(
            op,
            batch_hashes=["h0", "h1", "h2"],
            batch_host_indices=list(range(6)),
            extra_info=HiCacheStorageExtraInfo(prefix_keys=["p0"]),
            kv_derived_transfers=transfers,
        )

        page_get_extra = ctrl.page_get_func.call_args[0][3]
        self.assertEqual(page_get_extra.prefix_keys, ["p0"])
        self.assertEqual(page_get_extra.extra_info, {"request_id": "r-1"})
        sidecar_extra = ctrl.storage_backend.batch_get_v2.call_args.kwargs["extra_info"]
        self.assertEqual(sidecar_extra.extra_info, {"request_id": "r-1"})

    def test_page_transfer_sidecar_injects_request_id_into_batch_get_v2(self):
        ctrl = _hybrid_ctrl()
        ctrl._sync_trailing_keys = MagicMock()
        ctrl._resolve_sidecar_nonkv_derived_pool_transfers = MagicMock()
        ctrl.storage_backend.batch_get_v2.return_value = {"swa": [True, True]}
        ctrl.prefetch_sync_queue = MagicMock()

        op = SimpleNamespace(
            kv_event_metadata=None,
            pool_transfers=[PoolTransfer(name=PoolName.SWA, indices_from_pool=None)],
            is_terminated=lambda: False,
            hash_value=["h0", "h1"],
            request_id="r-1",
            prefix_keys=None,
            sidecar_hash_values=None,
            sidecar_hit_pages=0,
            skip_reason=None,
            start_page=0,
            storage_plans=None,
        )
        with mock.patch.object(
            hybrid_cc_module, "get_thread_caller_info", return_value=None
        ):
            ctrl._page_transfer_sidecar(op, kv_completed_pages=2)

        sidecar_extra = ctrl.storage_backend.batch_get_v2.call_args.kwargs["extra_info"]
        self.assertEqual(sidecar_extra.extra_info, {"request_id": "r-1"})
        self.assertIsNone(sidecar_extra.prefix_keys)
        ctrl._sync_trailing_keys.assert_called_once()
        ctrl._resolve_sidecar_nonkv_derived_pool_transfers.assert_called_once_with(op)
        ack = ctrl.prefetch_sync_queue.put.call_args[0][0]
        self.assertIsInstance(ack, PrefetchAck)
        self.assertEqual(ack.rid, "r-1")
        self.assertEqual(ack.pool_hits, {"swa": 2})

    def test_page_backup_carries_caller_attribution_not_request_id(self):
        ctrl = _hybrid_ctrl(page_size=2)
        captured = {}

        def fake_set(batch_hashes, batch_host_indices, extra_info):
            captured["extra"] = extra_info
            return True

        ctrl.page_set_func = fake_set
        op = SimpleNamespace(
            kv_event_metadata=None,
            prefix_keys=None,
            hash_value=["h0", "h1", "h2"],
            host_indices=list(range(6)),
            completed_tokens=0,
            start_page=0,
            id=7,
            trace_ctx=object(),
        )
        with mock.patch.object(
            hybrid_cc_module,
            "get_thread_caller_info",
            return_value=("sglang-tp0", "Backup"),
        ):
            ctrl._page_backup_kv_with_trace(op)

        self.assertEqual(
            captured["extra"].extra_info,
            {"caller_id": "sglang-tp0", "caller_role": "Backup"},
        )
        self.assertNotIn("request_id", captured["extra"].extra_info or {})
        self.assertEqual(op.completed_tokens, 6)

    def test_page_backup_forwards_trace_fields_when_exported(self):
        ctrl = _hybrid_ctrl(page_size=2)
        captured = {}

        def fake_set(batch_hashes, batch_host_indices, extra_info):
            captured["extra"] = extra_info
            return True

        ctrl.page_set_func = fake_set
        op = SimpleNamespace(
            kv_event_metadata=None,
            prefix_keys=None,
            hash_value=["h0", "h1", "h2"],
            host_indices=list(range(6)),
            completed_tokens=0,
            start_page=0,
            trace_ctx=object(),
            trace_id="0" * 31 + "1",
            span_id="0" * 15 + "2",
        )
        with mock.patch.object(
            hybrid_cc_module,
            "get_thread_caller_info",
            return_value=("sglang-tp0", "Backup"),
        ):
            ctrl._page_backup_kv_with_trace(op)

        self.assertEqual(
            captured["extra"].extra_info,
            {
                "caller_id": "sglang-tp0",
                "caller_role": "Backup",
                "trace_id": "0" * 31 + "1",
                "span_id": "0" * 15 + "2",
            },
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
