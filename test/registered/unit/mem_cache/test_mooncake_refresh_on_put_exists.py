"""Write-side SSD refresh routing with fake Mooncake bindings and CPU metadata."""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
    MooncakeStore,
    MooncakeStoreConfig,
    _ObjectLayout,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class FakeStore:
    def __init__(self, states=None):
        self.states = states or {}
        self.queries = []
        self.puts = []
        self.put_configs = []
        self.reads = []

    def setup(self, *args, **kwargs):
        return 0

    def batch_is_exist(self, keys):
        self.queries.append(("exists", list(keys)))
        return [self.states.get(key, 1) for key in keys]

    def batch_probe_key(self, keys, policy):
        self.queries.append((policy, list(keys)))
        return [self.states.get(key, 1) for key in keys]

    def batch_put_from(self, keys, ptrs, sizes, *args):
        self.puts.append((list(keys), list(ptrs), list(sizes)))
        self.states.update(dict.fromkeys(keys, 1))
        return [0] * len(keys)

    def batch_put_from_multi_buffers(self, keys, ptrs, sizes, config):
        self.put_configs.append(config)
        return self.batch_put_from(keys, ptrs, sizes)

    def batch_get_into_multi_buffers(self, keys, ptrs, sizes):
        self.reads.append((list(keys), list(ptrs), list(sizes)))
        return [sum(parts) for parts in sizes]


def make_store(enabled=True, states=None):
    store = MooncakeStore.__new__(MooncakeStore)
    store.store = FakeStore(states)
    store.refresh_disk_on_put_exists = enabled
    store._refresh_disk_unsupported_warned = False
    store._refresh_disk_warning_lock = threading.Lock()
    store.config_prefix = None
    store._use_group_semantics = False
    store._supports_session_ids = False
    store._replicate_config_cls = SimpleNamespace
    store.enable_storage_metrics = False
    store.enable_diagnostic_metrics = False
    store.is_mla_backend = True
    store.mla_suffix = ""
    store.should_split_heads = False
    store.unified_suffixes = None
    store.draft_node_merge = None
    store.kda_node_aggregate = None
    store.mem_pool_host = SimpleNamespace(kv_buffer=object(), page_size=1)
    store.registered_pools = {PoolName.KV: store.mem_pool_host}

    def layout(keys, *_):
        return _ObjectLayout(
            keys=list(keys),
            objects_per_page=1,
            buffer_ptrs=[100 + i for i in range(len(keys))],
            buffer_sizes=[8] * len(keys),
        )

    # Physical buffer layout is unrelated to query routing; no device/tensor
    # allocation is needed. Keep the real write selection and put methods.
    store._object_layout = layout
    store._page_layout = layout
    store._batch_preprocess = lambda keys, _: (
        layout(keys).keys,
        layout(keys).buffer_ptrs,
        layout(keys).buffer_sizes,
    )
    store._build_pool_buffer_meta = lambda **kw: (
        [100 + i for i in range(len(kw["key_strs"]))],
        [8] * len(kw["key_strs"]),
    )
    return store


def make_node_store(enabled=True, *, leader=True):
    store = make_store(enabled)
    store.config_prefix = "model"
    store.storage_config = SimpleNamespace(tp_size=4)
    store.kda_node_aggregate = SimpleNamespace(
        is_leader=leader, node_index=1, num_nodes=2
    )
    store.registered_pools[PoolName.MAMBA] = SimpleNamespace(
        get_node_page_buffer_meta=lambda slots: (
            [100 + slot for slot in slots],
            [8, 12],
        )
    )
    # Use the actual node-object key builder and follower skip predicate.
    del store._object_layout
    return store


def write(store, path, keys):
    ptrs = [100 + i for i in range(len(keys))]
    sizes = [8] * len(keys)
    if path == "v2":
        transfer = PoolTransfer(
            name=PoolName.KV, keys=keys, host_indices=range(len(keys))
        )
        return store._batch_io_v2([transfer], is_set=True)[PoolName.KV]
    if path == "grouped":
        layout = _ObjectLayout(
            keys=keys, objects_per_page=1, buffer_ptrs=ptrs, buffer_sizes=sizes
        )
        return store._put_missing_objects(layout, keys, pool=str(PoolName.KV))
    if path == "v1":
        return store.batch_set_v1(keys, range(len(keys)))
    if path == "set":
        return [
            store.set(key, target_location=ptr, target_sizes=size)
            for key, ptr, size in zip(keys, ptrs, sizes)
        ]
    if path == "batch_set":
        return store.batch_set(keys, target_locations=ptrs, target_sizes=sizes)
    if path == "node":
        transfer = PoolTransfer(name=PoolName.MAMBA, keys=keys)
        slots = [[i, i + 1] for i in range(len(keys))]
        return store.batch_io_node_aggregated_mamba(transfer, slots, is_set=True)
    raise AssertionError(path)


class TestMooncakeRefreshOnPutExists(CustomTestCase):
    WRITE_PATHS = ("v2", "grouped", "v1", "set", "batch_set")

    def test_config_defaults_off_and_accepts_opt_in(self):
        config = MooncakeStoreConfig(
            local_hostname="localhost",
            metadata_server="P2PHANDSHAKE",
            global_segment_size=0,
            protocol="tcp",
            device_name="",
            master_server_address="localhost:50051",
            master_metrics_port=9003,
            check_server=False,
            standalone_storage=False,
            client_server_address="",
        )
        for extra, enabled in (
            (None, False),
            ({}, False),
            ({"refresh_disk_on_put_exists": False}, False),
            ({"refresh_disk_on_put_exists": True}, True),
        ):
            with self.subTest(extra=extra):
                storage_config = HiCacheStorageConfig(
                    tp_rank=0,
                    tp_size=1,
                    pp_rank=0,
                    pp_size=1,
                    attn_cp_rank=0,
                    attn_cp_size=1,
                    is_mla_model=True,
                    enable_storage_metrics=False,
                    is_page_first_layout=True,
                    model_name=None,
                    extra_config=extra,
                )
                with (
                    patch.object(
                        MooncakeStore, "_import_mooncake_store", return_value=FakeStore
                    ),
                    patch.object(
                        MooncakeStore,
                        "_import_mooncake_group_semantics",
                        return_value=(None, False),
                    ),
                    patch.object(MooncakeStore, "_load_config", return_value=config),
                    patch.object(MooncakeStore, "warmup"),
                ):
                    store = MooncakeStore(storage_config)
                self.assertEqual(store.refresh_disk_on_put_exists, enabled)
                self.assertFalse(store._refresh_disk_unsupported_warned)

    def test_all_five_writers_refresh_only_when_enabled(self):
        keys = ["hit", "missing", "error"]
        for enabled in (False, True):
            for path in self.WRITE_PATHS:
                with self.subTest(enabled=enabled, path=path):
                    store = make_store(enabled, {"hit": 1, "missing": 0, "error": -901})
                    result = write(store, path, keys)
                    expected = [0, 0, 0] if path == "grouped" else [True] * 3
                    self.assertEqual(result, True if path == "batch_set" else expected)
                    self.assertEqual(
                        [key for _, query in store.store.queries for key in query], keys
                    )
                    self.assertEqual(
                        {policy for policy, _ in store.store.queries},
                        {"RefreshDisk" if enabled else "exists"},
                    )
                    self.assertEqual(
                        [key for batch, _, _ in store.store.puts for key in batch],
                        ["missing", "error"],
                    )
                    self.assertEqual(
                        [ptr for _, ptrs, _ in store.store.puts for ptr in ptrs],
                        [101, 102],
                    )

    def test_four_read_queries_keep_plain_exists(self):
        for path in ("pools", "grouped", "exists", "batch_exists"):
            with self.subTest(path=path):
                store = make_store()
                keys = ["a", "b"]
                if path == "pools":
                    transfer = PoolTransfer(name=PoolName.KV, keys=keys)
                    self.assertEqual(
                        store._pools_page_exists(keys, [transfer], 2), [[True, True]]
                    )
                elif path == "grouped":
                    store.storage_page_group = 2
                    plan = store._grouped_exists(keys, PoolName.KV, 0, None)
                    self.assertEqual(plan.chain(0, 2)[1], 2)
                elif path == "exists":
                    self.assertTrue(store.exists("a"))
                else:
                    self.assertEqual(store.batch_exists(keys), 2)
                self.assertTrue(store.store.queries)
                self.assertEqual(
                    {policy for policy, _ in store.store.queries}, {"exists"}
                )

    def test_v2_read_does_not_probe(self):
        store = make_store()
        store._get_batch_zero_copy_impl = lambda keys, ptrs, sizes, **kw: sizes
        transfer = PoolTransfer(name=PoolName.KV, keys=["a"], host_indices=range(1))
        self.assertEqual(
            store._batch_io_v2([transfer], is_set=False), {PoolName.KV: [True]}
        )
        self.assertEqual(store.store.queries, [])

    def test_node_aggregated_writer_refreshes_and_preserves_missing_buffers(self):
        pages = ["hit", "missing", "error"]
        keys = [f"model_{page}_kdanode1of2_tp4_v1" for page in pages]
        slots = [[3, 7], [5, 2], [1, 6]]
        transfer = PoolTransfer(name=PoolName.MAMBA, keys=pages)
        extra = HiCacheStorageExtraInfo(extra_info={"session_id": "session"})
        for enabled in (False, True):
            for grouped in (False, True):
                with self.subTest(enabled=enabled, grouped=grouped):
                    store = make_node_store(enabled)
                    store._use_group_semantics = grouped
                    store._supports_session_ids = True
                    store.store.states = dict(zip(keys, [1, 0, -901]))
                    result = store.batch_io_node_aggregated_mamba(
                        transfer, slots, is_set=True, extra_info=extra
                    )
                    self.assertEqual(result, [True] * 3)
                    self.assertEqual(
                        store.store.queries,
                        [("RefreshDisk" if enabled else "exists", keys)],
                    )
                    self.assertEqual(
                        store.store.puts,
                        [(keys[1:], [[105, 102], [101, 106]], [[8, 12], [8, 12]])],
                    )
                    config = store.store.put_configs[0]
                    self.assertEqual(config.session_ids, ["session"] * 2)
                    self.assertEqual(
                        getattr(config, "group_ids", None),
                        ["sglang-hicache:model_missing", "sglang-hicache:model_error"]
                        if grouped
                        else None,
                    )
                    # Once all objects exist, refresh again but do not put them.
                    self.assertEqual(
                        store.batch_io_node_aggregated_mamba(
                            transfer, slots, is_set=True
                        ),
                        [True] * 3,
                    )
                    self.assertEqual(store.store.queries[1], store.store.queries[0])
                    self.assertEqual(len(store.store.puts), 1)
                    self.assertEqual(store.store.reads, [])

    def test_node_aggregated_read_does_not_probe(self):
        store = make_node_store()
        transfer = PoolTransfer(name=PoolName.MAMBA, keys=["page"])
        self.assertEqual(
            store.batch_io_node_aggregated_mamba(transfer, [[3, 7]], is_set=False),
            [True],
        )
        self.assertEqual(store.store.queries, [])
        self.assertEqual(store.store.puts, [])
        self.assertEqual(
            store.store.reads,
            [(["model_page_kdanode1of2_tp4_v1"], [[103, 107]], [[8, 12]])],
        )

    def test_node_aggregated_follower_never_queries_or_writes(self):
        store = make_node_store(leader=False)
        transfer = PoolTransfer(name=PoolName.MAMBA, keys=["page"])
        self.assertTrue(store._object_layout(transfer.keys, transfer).skip_io)
        self.assertEqual(store._pools_page_exists(["page"], [transfer], 1), [[True]])
        # The controller skips follower IO. Direct access is leader-only and
        # must fail before touching buffers or querying/refreshing the store.
        for is_set in (False, True):
            with self.subTest(is_set=is_set):
                with self.assertRaises(AssertionError):
                    store.batch_io_node_aggregated_mamba(
                        transfer, [[3, 7]], is_set=is_set
                    )
        self.assertEqual(store.store.queries, [])
        self.assertEqual(store.store.puts, [])
        self.assertEqual(store.store.reads, [])

    def test_empty_query_does_not_call_store_or_change_flag(self):
        for enabled in (False, True):
            store = make_store(enabled)
            self.assertEqual(store._batch_exist_for_write([]), [])
            self.assertEqual(store.store.queries, [])
            self.assertEqual(store.refresh_disk_on_put_exists, enabled)

    def test_mixed_results_and_duplicate_indices_are_preserved(self):
        store = make_store(states={"hit": 1, "missing": 0, "error": -901})
        keys = ["hit", "missing", "error", "hit"]
        self.assertEqual(store._batch_exist_for_write(keys), [1, 0, -901, 1])
        self.assertEqual(store.store.queries, [("RefreshDisk", keys)])

    def test_transient_errors_do_not_disable_refresh(self):
        store = make_store(states={"a": -901, "b": -900})
        self.assertEqual(store._batch_exist_for_write(["a", "b"]), [-901, -900])
        store.store.states.update(a=1, b=0)
        self.assertEqual(store._batch_exist_for_write(["a", "b"]), [1, 0])
        self.assertTrue(store.refresh_disk_on_put_exists)
        self.assertEqual(
            [policy for policy, _ in store.store.queries], ["RefreshDisk"] * 2
        )

    def test_old_bindings_fall_back_for_all_six_write_routes(self):
        pages = ["hit", "missing"]
        for unsupported in ("missing_method", "unknown_policy"):
            for path in (*self.WRITE_PATHS, "node"):
                with self.subTest(unsupported=unsupported, path=path):
                    store = make_node_store() if path == "node" else make_store()
                    keys = (
                        [f"model_{page}_kdanode1of2_tp4_v1" for page in pages]
                        if path == "node"
                        else pages
                    )
                    peer = store.store
                    peer.states = dict(zip(keys, [1, 0]))
                    if unsupported == "missing_method":
                        store.store = SimpleNamespace(
                            batch_is_exist=peer.batch_is_exist,
                            batch_put_from=peer.batch_put_from,
                            batch_put_from_multi_buffers=peer.batch_put_from_multi_buffers,
                        )
                    with (
                        patch.object(
                            peer,
                            "batch_probe_key",
                            side_effect=ValueError(
                                "Unknown batch_probe_key policy: RefreshDisk"
                            ),
                        ) as probe,
                        patch(
                            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store.logger.warning"
                        ) as warning,
                    ):
                        expected = [0, 0] if path == "grouped" else [True, True]
                        for _ in range(2):
                            self.assertEqual(
                                write(store, path, pages),
                                True if path == "batch_set" else expected,
                            )
                        warning.assert_called_once()
                        self.assertIn("RefreshDisk", warning.call_args.args[0])
                        self.assertEqual(
                            probe.call_count,
                            (4 if path == "set" else 2)
                            if unsupported == "unknown_policy"
                            else 0,
                        )
                    self.assertEqual(
                        [policy for policy, _ in peer.queries],
                        ["exists"] * (4 if path == "set" else 2),
                    )
                    self.assertEqual(
                        [key for batch, _, _ in peer.puts for key in batch], [keys[1]]
                    )
                    self.assertTrue(store.refresh_disk_on_put_exists)

    def test_unsupported_warning_is_once_per_adapter(self):
        with (
            patch.object(
                FakeStore,
                "batch_probe_key",
                side_effect=ValueError("Unknown batch_probe_key policy: RefreshDisk"),
            ),
            patch(
                "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store.logger.warning"
            ) as warning,
        ):
            for _ in range(2):
                store = make_store()
                self.assertEqual(store._batch_exist_for_write(["a"]), [1])
                self.assertEqual(store._batch_exist_for_write(["a"]), [1])
            self.assertEqual(warning.call_count, 2)

    def test_unrelated_probe_exceptions_do_not_fall_back(self):
        for error in (
            ValueError("invalid probe input"),
            AttributeError("probe implementation failed"),
            RuntimeError("probe transport failed"),
        ):
            with self.subTest(error=error):
                store = make_store()
                with patch.object(store.store, "batch_probe_key", side_effect=error):
                    with self.assertRaisesRegex(type(error), str(error)):
                        store._batch_exist_for_write(["a"])
                self.assertEqual(store.store.queries, [])
                self.assertFalse(store._refresh_disk_unsupported_warned)

    def test_fallback_existence_query_exceptions_propagate(self):
        for unsupported in ("missing_method", "unknown_policy"):
            with self.subTest(unsupported=unsupported):
                store = make_store()
                if unsupported == "missing_method":
                    store.store = SimpleNamespace(
                        batch_is_exist=Mock(
                            side_effect=RuntimeError("plain exists failed")
                        )
                    )
                with (
                    patch.object(
                        FakeStore,
                        "batch_probe_key",
                        side_effect=ValueError(
                            "Unknown batch_probe_key policy: RefreshDisk"
                        ),
                    ),
                    patch.object(
                        FakeStore,
                        "batch_is_exist",
                        side_effect=RuntimeError("plain exists failed"),
                    ),
                    patch(
                        "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store.logger.warning"
                    ) as warning,
                ):
                    with self.assertRaisesRegex(RuntimeError, "plain exists failed"):
                        store._batch_exist_for_write(["a"])
                    warning.assert_called_once()

    def test_unsupported_warning_skips_lock_after_first_warning(self):
        """Repeated unsupported fallbacks must avoid lock acquisition once warned."""
        store = make_store()
        enters = 0

        class CountingLock:
            def __enter__(self):
                nonlocal enters
                enters += 1

            def __exit__(self, exc_type, exc, tb):
                return False

        store._refresh_disk_warning_lock = CountingLock()
        with (
            patch.object(
                store.store,
                "batch_probe_key",
                side_effect=ValueError("Unknown batch_probe_key policy: RefreshDisk"),
            ),
            patch(
                "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store.logger.warning"
            ) as warning,
        ):
            self.assertEqual(store._batch_exist_for_write(["a"]), [1])
            self.assertEqual(store._batch_exist_for_write(["a"]), [1])
            self.assertEqual(store._batch_exist_for_write(["a"]), [1])
        warning.assert_called_once()
        self.assertEqual(enters, 1)

    def test_batch_set_returns_false_when_probe_error_and_put_fails(self):
        """A negative existence code whose follow-up put fails must not count as success."""
        store = make_store(states={"hit": 1, "error": -600})
        with patch.object(store.store, "batch_put_from", return_value=[-1]) as put:
            ok = store.batch_set(
                ["hit", "error"],
                target_locations=[100, 101],
                target_sizes=[8, 8],
            )
        self.assertFalse(ok)
        put.assert_called_once_with(["error"], [101], [8])


if __name__ == "__main__":
    unittest.main()
