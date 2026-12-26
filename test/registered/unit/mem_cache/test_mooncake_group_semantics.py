import types
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.hicache_key_scheme import plan_unified_kv
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class ReplicateConfigWithGroupIds:
    def __init__(self):
        self.group_ids = None


class ReplicateConfigWithoutGroupIds:
    __slots__ = ()


class ReplicateConfigWithSessionIds:
    def __init__(self):
        self.group_ids = None
        self.session_ids = None


class ReplicateConfigWithClassGroupIdsAndRequiredInit:
    group_ids = None

    def __init__(self, required):
        self.group_ids = required


def _fake_mooncake_modules(fake_store_cls, replicate_config_cls):
    mooncake = types.ModuleType("mooncake")
    mooncake_store = types.ModuleType("mooncake.store")
    mooncake_store.MooncakeDistributedStore = fake_store_cls
    mooncake_store.ReplicateConfig = replicate_config_cls
    return {
        "mooncake": mooncake,
        "mooncake.store": mooncake_store,
    }


def _fake_pool_host_mla_module():
    pool_host_mla = types.ModuleType("sglang.srt.mem_cache.pool_host.mla")

    class MLATokenToKVPoolHost:
        pass

    pool_host_mla.MLATokenToKVPoolHost = MLATokenToKVPoolHost
    return pool_host_mla


def _fake_pool_host_module():
    pool_host = types.ModuleType("sglang.srt.mem_cache.pool_host")

    class HostKVCache:
        pass

    class HostTensorAllocator:
        pass

    pool_host.HostKVCache = HostKVCache
    pool_host.HostTensorAllocator = HostTensorAllocator
    return pool_host


def _fake_host_pool_modules():
    return {
        "sglang.srt.mem_cache.pool_host": _fake_pool_host_module(),
        "sglang.srt.mem_cache.pool_host.mla": _fake_pool_host_mla_module(),
    }


def _fake_store_class():
    class FakeMooncakeDistributedStore:
        instances = []

        def __init__(self):
            self.setup_calls = []
            self.batch_put_calls = []
            self.batch_exist_calls = []
            self.existing_keys = set()
            self.objects = {}
            type(self).instances.append(self)

        def setup(self, *args, **kwargs):
            self.setup_calls.append((args, kwargs))
            return 0

        def register_buffer(self, *args, **kwargs):
            return 0

        def put(self, key, value, *args):
            self.objects[key] = value
            return 0

        def is_exist(self, key):
            return 1 if key in self.objects or key in self.existing_keys else 0

        def get(self, key):
            return self.objects.get(key)

        def batch_is_exist(self, keys):
            self.batch_exist_calls.append(list(keys))
            return [1 if key in self.existing_keys else 0 for key in keys]

        def batch_put_from(self, keys, ptrs, sizes, *args):
            self.batch_put_calls.append(
                {
                    "method": "batch_put_from",
                    "keys": list(keys),
                    "ptrs": list(ptrs),
                    "sizes": list(sizes),
                    "args": args,
                }
            )
            self.existing_keys.update(keys)
            return [0] * len(keys)

        def batch_put_from_multi_buffers(self, keys, ptrs, sizes, *args):
            self.batch_put_calls.append(
                {
                    "method": "batch_put_from_multi_buffers",
                    "keys": list(keys),
                    "ptrs": list(ptrs),
                    "sizes": list(sizes),
                    "args": args,
                }
            )
            self.existing_keys.update(keys)
            return [0] * len(keys)

    return FakeMooncakeDistributedStore


class FakeHostKVCache:
    def __init__(self, objects_per_page, logical_page_size=1):
        self.objects_per_page = objects_per_page
        self.kv_buffer = torch.empty((1024,), dtype=torch.uint8)
        self.layout = "page_first"
        self.page_size = 1
        self.logical_page_size = logical_page_size

    def get_ksize_per_token(self):
        return 1

    def get_page_buffer_meta(self, indices):
        page_count = len(indices) // self.logical_page_size
        ptrs = []
        sizes = []
        for page_idx in range(page_count):
            for object_idx in range(self.objects_per_page):
                ptrs.append(1000 + page_idx * 100 + object_idx)
                sizes.append(8)
        return ptrs, sizes

    def get_split_heads_page_buffer_meta(self, indices, split_factor):
        page_count = len(indices) // self.logical_page_size
        ptrs = []
        sizes = []
        for page_idx in range(page_count):
            for object_idx in range(2 * split_factor):
                ptrs.append(2000 + page_idx * 100 + object_idx)
                sizes.append(8)
        return ptrs, sizes


class FakeIndexerPool:
    page_size = 1

    def __init__(self):
        self.buffer = torch.empty((128,), dtype=torch.uint8)

    def get_hybrid_pool_buffer(self):
        return [self.buffer]

    def get_page_buffer_meta(self, indices):
        return [3000 + i for i in range(len(indices))], [8] * len(indices)


class FakeMultiBufferPool:
    page_size = 1

    def __init__(self):
        self.buffers = [
            torch.empty((128,), dtype=torch.uint8),
            torch.empty((128,), dtype=torch.uint8),
        ]

    def get_hybrid_pool_buffer(self):
        return self.buffers

    def get_page_buffer_meta(self, indices):
        ptrs = []
        sizes = []
        for i in range(len(indices)):
            ptrs.extend([4000 + i * 10, 4001 + i * 10])
            sizes.extend([8, 16])
        return ptrs, sizes


def _make_config(
    *,
    enable_group_semantics=True,
    extra_backend_tag=None,
    model_name=None,
    is_mla_model=False,
    should_split_heads=False,
    tp_rank=0,
    tp_size=1,
    tp_lcm_size=None,
):
    extra_config = {
        "master_server_address": "127.0.0.1:50051",
        "check_server": False,
        "global_segment_size": 1024 * 1024,
        "enable_group_semantics": enable_group_semantics,
    }
    if extra_backend_tag is not None:
        extra_config["extra_backend_tag"] = extra_backend_tag

    return HiCacheStorageConfig(
        tp_rank=tp_rank,
        tp_size=tp_size,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=is_mla_model,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name=model_name,
        tp_lcm_size=tp_lcm_size,
        should_split_heads=should_split_heads,
        extra_config=extra_config,
    )


def _make_store(
    *,
    enable_group_semantics=True,
    replicate_config_cls=ReplicateConfigWithGroupIds,
    extra_backend_tag=None,
    model_name=None,
    is_mla_model=False,
    should_split_heads=False,
    tp_rank=0,
    tp_size=1,
    tp_lcm_size=None,
    storage_config=None,
    mla_host_read_only=None,
):
    fake_store_cls = _fake_store_class()
    cfg = storage_config or _make_config(
        enable_group_semantics=enable_group_semantics,
        extra_backend_tag=extra_backend_tag,
        model_name=model_name,
        is_mla_model=is_mla_model,
        should_split_heads=should_split_heads,
        tp_rank=tp_rank,
        tp_size=tp_size,
        tp_lcm_size=tp_lcm_size,
    )

    with patch.dict(
        "sys.modules",
        {
            **_fake_mooncake_modules(fake_store_cls, replicate_config_cls),
            **_fake_host_pool_modules(),
        },
    ):
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
            MLATokenToKVPoolHost,
            MooncakeStore,
        )

        store = MooncakeStore(cfg)
        if mla_host_read_only is not None:
            # Use the class bound by this store's module before its mock imports expire.
            host = MLATokenToKVPoolHost.__new__(MLATokenToKVPoolHost)
            host.host_buffer_read_only = mla_host_read_only
            store.mem_pool_host = host

    return store, fake_store_cls.instances[-1]


class TestMooncakeGroupSemantics(CustomTestCase):
    def test_c128_query_restores_only_complete_block_boundaries(self):
        for pages, endpoints, expected in (
            (0, (), []),
            (15, (), []),
            (16, (16,), [16]),
            (32, (16, 32), [16, 32]),
            (35, (16, 32), [16, 32]),
            # Regression: the 6016-token reproduction must restore 4096 tokens.
            (47, (16, 32), [16, 32]),
            (48, (16, 32, 48), [16, 32, 48]),
            (48, (16, 48), [16]),
            (48, (32, 48), []),
        ):
            with self.subTest(pages=pages, endpoints=endpoints):
                store, fake = _make_store(extra_backend_tag="tag", is_mla_model=True)
                # DSV4 uses a logical anchor with no physical FULL KV object.
                store.mem_pool_host = types.SimpleNamespace(kv_buffer=None)
                store.register_mem_host_pool_v2(
                    FakeIndexerPool(), PoolName.DEEPSEEK_V4_C128
                )
                fake.existing_keys.update(
                    f"tag_H{i}__deepseek_v4_c128" for i in endpoints
                )
                transfer = PoolTransfer(
                    name=PoolName.DEEPSEEK_V4_C128,
                    keys=["__placeholder__"] * (pages // 16),
                    hit_policy=PoolHitPolicy.BLOCK_GROUPS,
                    block_pages=16,
                    group_pages=1,
                )
                result = store.batch_exists_v2(
                    [f"H{i}" for i in range(1, pages + 1)], [transfer]
                )
                boundary = expected[-1] if expected else 0
                self.assertEqual(result.kv_hit_pages, boundary)
                self.assertEqual(result.restorable_prefix_pages, expected)
                self.assertEqual(
                    result.extra_pool_hit_pages.get(PoolName.DEEPSEEK_V4_C128, 0),
                    boundary,
                )

    def test_c128_query_intersects_other_pool_restore_boundaries(self):
        for trailing_endpoints, expected in (
            ((16, 24, 32), [16]),
            ((24,), []),
        ):
            for reverse in (False, True):
                with self.subTest(endpoints=trailing_endpoints, reverse=reverse):
                    store, fake = _make_store(
                        extra_backend_tag="tag", is_mla_model=True
                    )
                    store.mem_pool_host = types.SimpleNamespace(kv_buffer=None)
                    for name in (
                        PoolName.DEEPSEEK_V4_C128,
                        PoolName.DEEPSEEK_V4_C4,
                        PoolName.SWA,
                    ):
                        store.register_mem_host_pool_v2(FakeIndexerPool(), name)
                    fake.existing_keys.update(
                        f"tag_H{i}__deepseek_v4_c128" for i in (16, 32)
                    )
                    # C4 supports the first 30 pages; SWA has sparse endpoints.
                    fake.existing_keys.update(
                        f"tag_H{i}__deepseek_v4_c4" for i in range(1, 31)
                    )
                    fake.existing_keys.update(
                        f"tag_H{i}__swa" for i in trailing_endpoints
                    )
                    transfers = [
                        PoolTransfer(
                            name=PoolName.DEEPSEEK_V4_C128,
                            keys=["__placeholder__"] * 2,
                            hit_policy=PoolHitPolicy.BLOCK_GROUPS,
                            block_pages=16,
                            group_pages=1,
                        ),
                        PoolTransfer(name=PoolName.DEEPSEEK_V4_C4),
                        PoolTransfer(
                            name=PoolName.SWA,
                            keys=["__placeholder__"],
                            hit_policy=PoolHitPolicy.TRAILING_PAGES,
                        ),
                    ]
                    result = store.batch_exists_v2(
                        [f"H{i}" for i in range(1, 48)],
                        list(reversed(transfers)) if reverse else transfers,
                    )
                    self.assertEqual(result.restorable_prefix_pages, expected)
                    self.assertEqual(
                        result.kv_hit_pages, expected[-1] if expected else 0
                    )

    def test_kv_shard_unified_keys_keep_heads_and_drop_cp_ownership(self):
        keys = {}
        for rank in range(4):
            plan = plan_unified_kv(
                model_id="model",
                dtype="bfloat16",
                page_size=1,
                rank_replicated=False,
                local_kv_heads=1,
                attn_tp_rank=rank % 2,
                attn_tp_size=2,
                attn_cp_size=2,
                start_layer=0,
                end_layer=2,
                is_final_stage=True,
                head_group=1,
                layer_partition=1,
            )
            cfg = replace(
                _make_config(model_name="model", tp_size=4, tp_rank=rank),
                attn_cp_rank=rank // 2,
                attn_cp_size=2,
                is_page_first_layout=False,
                kv_sharded_store=True,
                unified_suffixes=plan.suffixes,
                unified_chunk_spans=[(0, 4), (4, 4)],
            )
            store, fake = _make_store(storage_config=cfg)
            store.register_mem_pool_host(FakeHostKVCache(1))
            self.assertEqual(store.batch_set_v1(["page"], torch.arange(1)), [True])
            keys[rank] = fake.batch_put_calls[-1]["keys"]
            expected_keys = [f"model_page_{suffix}" for suffix in plan.suffixes]
            self.assertEqual(keys[rank], expected_keys)
            self.assertEqual(store.local_rank, rank)
            self.assertEqual(fake.setup_calls[0][0][2], 1024 * 1024 // 4)
        self.assertEqual(keys[0], keys[2])
        self.assertEqual(keys[1], keys[3])
        self.assertTrue(set(keys[0]).isdisjoint(keys[1]))

    def test_dcp_shard_keys_and_replicas(self):
        base = replace(
            _make_config(is_mla_model=True, tp_size=4),
            dcp_size=2,
            logical_page_size=128,
        )
        keys = []
        for rank in range(4):
            cfg = replace(base, tp_rank=rank, dcp_rank=rank % 2)
            store, fake = _make_store(storage_config=cfg)
            store.register_mem_pool_host(FakeHostKVCache(1, 128))
            self.assertEqual(store.batch_set_v1(["page"], torch.arange(128)), [True])
            keys.append(fake.batch_put_calls[-1]["keys"][0])
        self.assertEqual(keys[:2], keys[2:])
        self.assertNotEqual(keys[0], keys[1])
        self.assertTrue(keys[0].endswith("_page_dcp0_cp0_k"))
        variants = (
            base,
            replace(base, tp_size=2),
            replace(base, dcp_size=4),
            replace(base, logical_page_size=256),
            replace(base, pp_size=2),
            replace(base, attn_cp_size=2),
        )
        prefixes = [
            _make_store(storage_config=cfg)[0].config_prefix for cfg in variants
        ]
        self.assertEqual(len(set(prefixes)), len(variants))

    def test_dcp_logical_batches_groups_and_pp_isolation(self):
        base = replace(
            _make_config(is_mla_model=True, tp_size=4),
            dcp_size=2,
            logical_page_size=128,
            pp_size=2,
        )
        groups = []
        for shard in (0, 1):
            for stage in (0, 1):
                cfg = replace(base, tp_rank=shard, dcp_rank=shard, pp_rank=stage)
                store, fake = _make_store(storage_config=cfg)
                store.register_mem_pool_host(FakeHostKVCache(1, 128))
                pages = ["page_0_hash", "page_1_hash"]
                self.assertEqual(
                    store.batch_set_v1(pages, torch.arange(256)), [True, True]
                )
                call = fake.batch_put_calls[-1]
                self.assertEqual(
                    call["keys"],
                    [
                        f"{store.config_prefix}_{page}_dcp{shard}_cp0_{stage}_k"
                        for page in pages
                    ],
                )
                self.assertEqual(len(call["ptrs"]), 2)
                groups.append(call["args"][0].group_ids)
                self.assertEqual(store.batch_exists(pages), 2)
                fake.existing_keys = {
                    key.replace(f"_cp0_{stage}_k", f"_cp0_{1 - stage}_k")
                    for key in call["keys"]
                }
                self.assertEqual(store.batch_exists(pages), 0)
                # Each PP stage queries its own keys; the controller reduces
                # local hit counts across stages to find the usable prefix.
                other_store, other_fake = _make_store(
                    storage_config=replace(cfg, pp_rank=1 - stage)
                )
                other_fake.existing_keys = fake.existing_keys
                self.assertEqual(other_store.batch_exists(pages), 2)
        self.assertTrue(all(group == groups[0] for group in groups))
        self.assertEqual(len(set(groups[0])), 2)

    def test_grouped_reads_require_every_component_to_fill_its_buffers(self):
        store, backend = _make_store(is_mla_model=False)
        store.storage_page_group = 2
        store.register_mem_pool_host(FakeHostKVCache(objects_per_page=2))
        pages = [f"page{i}" for i in range(6)]
        store.batch_set_v1(pages, torch.arange(6))

        # The first segment includes an eight-byte scratch page per component.
        extra = HiCacheStorageExtraInfo(start_page=1)
        extra.storage_plans = store.batch_exists_v2(
            pages[1:], extra_info=extra
        ).storage_plans
        for byte_counts, expected in (
            ([16, 16, 16, 16, 16, 16], [True] * 5),
            ([8, 16, 16, 16, 16, 16], [False] * 5),
            ([16, 16, 16, 8, 16, 16], [True, False, False, False, False]),
        ):
            with self.subTest(byte_counts=byte_counts):
                backend.batch_get_into_multi_buffers = lambda *_: byte_counts
                self.assertEqual(
                    store.batch_get_v1(pages[1:], torch.arange(5), extra), expected
                )

    def test_only_mla_data_owners_register_with_mooncake(self):
        """A mapped follower must not register the leader's MLA storage."""
        for read_only in (True, False):
            with self.subTest(read_only=read_only):
                store, backend = _make_store(
                    is_mla_model=True, mla_host_read_only=read_only
                )
                host = store.mem_pool_host
                host.kv_buffer = torch.empty(8, dtype=torch.uint8)
                host.layout = "page_first"
                host.allocator = None
                host.page_size = 1
                host.get_ksize_per_token = lambda: 1
                registrations = []

                def register(ptr, size):
                    registrations.append((ptr, size))
                    return 0

                with patch.object(backend, "register_buffer", side_effect=register):
                    store.register_mem_pool_host(host)
                self.assertEqual(
                    registrations,
                    []
                    if read_only
                    else [(host.kv_buffer.data_ptr(), host.kv_buffer.nbytes)],
                )

    def test_mla_exists_before_registration_and_on_leader(self):
        """Ordinary MLA queries work before registration; leader misses remain real misses."""
        for host_read_only in (None, False):
            with self.subTest(host_read_only=host_read_only):
                store, backend = _make_store(
                    is_mla_model=True, mla_host_read_only=host_read_only
                )
                keys = ["page0", "page1"]
                backend.existing_keys.add(f"page0_{store.mla_suffix}_k")
                self.assertEqual(store.batch_exists(keys), 1)
                backend.existing_keys.clear()
                self.assertEqual(store.batch_exists(keys), 0)

    def test_follower_exists_skips_only_mla_and_preserves_mamba_stop_points(self):
        """Follower MLA is assumed present; rank-sharded state still limits restore."""
        for dummy in (False, True):
            with self.subTest(dummy=dummy):
                store, backend = _make_store(
                    is_mla_model=True, tp_rank=1, tp_size=2, mla_host_read_only=True
                )
                store.mem_pool_host.kv_buffer = None if dummy else torch.empty(1)
                temporal, conv = torch.empty(1), torch.empty(1)
                mamba_pool = SimpleNamespace(
                    temporal_buffer=temporal,
                    conv_buffer=[conv],
                    temporal_state_elem_size=1,
                    get_hybrid_pool_buffer=lambda: [temporal, conv],
                    node_aggregate=None,
                )
                registrations = []

                def register(ptr, size):
                    registrations.append((ptr, size))
                    return 0

                with patch.object(backend, "register_buffer", side_effect=register):
                    store.register_mem_host_pool_v2(mamba_pool, PoolName.MAMBA)
                self.assertEqual(
                    registrations,
                    [
                        (temporal.data_ptr(), temporal.nbytes),
                        (conv.data_ptr(), conv.nbytes),
                    ],
                )
                keys = ["page0", "page1", "page2"]
                backend.existing_keys.update(
                    [
                        "page0_1_temporal",
                        "page0_1_conv_0",
                        "page2_1_temporal",
                        "page2_1_conv_0",
                    ]
                )
                # No MLA keys exist: follower hits come from skipping MLA queries.
                self.assertEqual(store.batch_exists(keys), 3)
                transfer = PoolTransfer(
                    name=PoolName.MAMBA,
                    keys=["page2"],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
                result = store.batch_exists_v2(keys, [transfer])
                self.assertEqual(result.kv_hit_pages, 3)
                self.assertEqual(result.restorable_prefix_pages, [1, 3])
                backend.existing_keys.clear()
                self.assertEqual(
                    store.batch_exists_v2(keys, [transfer]).kv_hit_pages, 0
                )

    def test_mamba_state_is_not_queried_past_the_kv_hit(self):
        """Restore points beyond the KV hit are never used, so querying their
        Mamba state only adds Master load. Here KV ends after page0."""
        store, backend = _make_store(is_mla_model=True, mla_host_read_only=False)
        store.mem_pool_host.kv_buffer = torch.empty(1)
        temporal, conv = torch.empty(1), torch.empty(1)
        mamba_pool = SimpleNamespace(
            temporal_buffer=temporal,
            conv_buffer=[conv],
            temporal_state_elem_size=1,
            get_hybrid_pool_buffer=lambda: [temporal, conv],
            node_aggregate=None,
        )
        with patch.object(backend, "register_buffer", return_value=0):
            store.register_mem_host_pool_v2(mamba_pool, PoolName.MAMBA)
        backend.existing_keys.update(["page0__k", "page0_0_temporal", "page0_0_conv_0"])
        queried = []
        original = backend.batch_is_exist
        backend.batch_is_exist = lambda keys: (queried.extend(keys), original(keys))[1]
        transfer = PoolTransfer(
            name=PoolName.MAMBA,
            keys=["page2"],
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        result = store.batch_exists_v2(["page0", "page1", "page2"], [transfer])
        self.assertEqual(result.restorable_prefix_pages, [1])
        mamba_queries = [k for k in queried if "temporal" in k or "conv" in k]
        self.assertEqual(mamba_queries, ["page0_0_temporal", "page0_0_conv_0"])

    def _aggregated_leader_store(self):
        """A node leader (node 1 of 2, two ranks) with its Mamba pool registered."""
        store, backend = _make_store(
            is_mla_model=True, tp_size=2, mla_host_read_only=False
        )
        from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost

        # Two ranks; temporal slot = 2 layers * 3 elems * 2 B, conv slot = 2 * 5 * 1 B.
        temporal = torch.empty((4, 2, 1, 3), dtype=torch.bfloat16)
        conv = torch.empty((4, 2, 1, 5), dtype=torch.int8)
        peer_bases = {
            temporal.data_ptr(): [10_000, 20_000],
            conv.data_ptr(): [30_000, 40_000],
        }
        full_buffers = [torch.empty(8), torch.empty(8)]
        ctx = SimpleNamespace(
            is_leader=True,
            node_index=1,
            num_nodes=2,
            allocator=SimpleNamespace(
                full_buffers=lambda: full_buffers,
                peer_base_ptrs=lambda t: peer_bases[t.data_ptr()],
            ),
        )
        pool = SimpleNamespace(
            layout="page_first",
            num_mamba_layers=2,
            temporal_buffer=temporal,
            temporal_state_elem_size=3,
            temporal_dtype=temporal.dtype,
            conv_buffer=[conv],
            conv_state_elem_sizes=[5],
            conv_dtype=conv.dtype,
            node_aggregate=ctx,
        )
        pool.get_node_page_buffer_meta = lambda slots: (
            MambaPoolHost.get_node_page_buffer_meta(pool, slots)
        )
        registrations = []

        def register(ptr, size):
            registrations.append(ptr)
            return 0

        with patch.object(backend, "register_buffer", side_effect=register):
            store.register_mem_host_pool_v2(pool, PoolName.MAMBA)
        self.assertEqual(registrations, [buf.data_ptr() for buf in full_buffers])
        return store, backend

    def test_node_aggregated_leader_writes_one_object_spanning_node_ranks(self):
        """The leader writes each KDA checkpoint as one object whose buffers are
        every node rank's slot in node-rank order, temporal then conv per rank;
        followers read their shares back from these offsets."""
        store, backend = self._aggregated_leader_store()

        transfer = PoolTransfer(name=PoolName.MAMBA, keys=["page7"])
        result = store.batch_io_node_aggregated_mamba(transfer, [[3, 1]], is_set=True)
        self.assertEqual(result, [True])
        call = backend.batch_put_calls[0]
        self.assertEqual(call["method"], "batch_put_from_multi_buffers")
        self.assertEqual(call["keys"], ["page7_kdanode1of2_tp2_v1"])
        self.assertEqual(
            call["ptrs"], [[10_000 + 3 * 12, 30_000 + 3 * 10, 20_000 + 12, 40_000 + 10]]
        )
        self.assertEqual(call["sizes"], [[12, 10, 12, 10]])
        self.assertEqual(call["args"][0].group_ids, ["sglang-hicache:page7"])

    def test_node_aggregated_leader_read_requires_the_whole_object(self):
        """A short read leaves part of the node's shares untouched, so the
        checkpoint counts as restored only when every byte arrived."""
        store, backend = self._aggregated_leader_store()
        transfer = PoolTransfer(name=PoolName.MAMBA, keys=["page7"])
        for read_bytes, expected in ((44, [True]), (43, [False]), (-1, [False])):
            backend.batch_get_into_multi_buffers = lambda keys, ptrs, sizes: (
                [read_bytes] * len(keys)
            )
            result = store.batch_io_node_aggregated_mamba(
                transfer, [[3, 1]], is_set=False
            )
            self.assertEqual(result, expected)

    def test_node_aggregated_follower_skips_mamba_queries_keeps_kv_limit(self):
        """Only the leader queries node objects; a follower must not add Master
        load, yet its own KV hit still bounds the restorable set."""
        store, backend = _make_store(
            is_mla_model=True, tp_rank=1, tp_size=2, mla_host_read_only=False
        )
        store.mem_pool_host.kv_buffer = torch.empty(1)
        pool = SimpleNamespace(
            node_aggregate=SimpleNamespace(is_leader=False, node_index=0, num_nodes=1)
        )
        with patch.object(backend, "register_buffer", side_effect=AssertionError):
            store.register_mem_host_pool_v2(pool, PoolName.MAMBA)
        backend.existing_keys.update(["page0__k", "page1__k"])
        queried = []
        original = backend.batch_is_exist
        backend.batch_is_exist = lambda keys: (queried.extend(keys), original(keys))[1]
        transfer = PoolTransfer(
            name=PoolName.MAMBA,
            keys=["page2"],
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        result = store.batch_exists_v2(["page0", "page1", "page2"], [transfer])
        self.assertEqual(result.kv_hit_pages, 2)
        self.assertEqual(result.restorable_prefix_pages, [1, 2])
        self.assertEqual([k for k in queried if not k.endswith("__k")], [])

    def test_group_id_detection_uses_class_attribute_without_instantiating(self):
        fake_store_cls = _fake_store_class()
        with patch.dict(
            "sys.modules",
            {
                **_fake_mooncake_modules(
                    fake_store_cls,
                    ReplicateConfigWithClassGroupIdsAndRequiredInit,
                ),
                **_fake_host_pool_modules(),
            },
        ):
            from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
                MooncakeBaseStore,
            )

            replicate_config_cls, supports_group_ids = (
                MooncakeBaseStore()._import_mooncake_group_semantics()
            )

        self.assertIs(
            replicate_config_cls, ReplicateConfigWithClassGroupIdsAndRequiredInit
        )
        self.assertTrue(supports_group_ids)

    def test_flag_off_uses_three_arg_batch_put(self):
        store, fake_store = _make_store(enable_group_semantics=False)
        store.register_mem_pool_host(FakeHostKVCache(objects_per_page=2))

        result = store.batch_set_v1(["page0"], torch.tensor([0]))

        self.assertEqual(result, [True])
        self.assertEqual(len(fake_store.batch_put_calls), 1)
        self.assertEqual(
            fake_store.batch_put_calls[0]["keys"], ["page0_0_k", "page0_0_v"]
        )
        self.assertEqual(fake_store.batch_put_calls[0]["args"], ())

    def test_mha_group_ids_use_tagged_logical_page_key(self):
        store, fake_store = _make_store(extra_backend_tag="tag")
        store.register_mem_pool_host(FakeHostKVCache(objects_per_page=2))

        result = store.batch_set_v1(["page0", "page1"], torch.tensor([0, 1]))

        self.assertEqual(result, [True, True])
        call = fake_store.batch_put_calls[0]
        self.assertEqual(
            call["keys"],
            [
                "tag_page0_0_k",
                "tag_page0_0_v",
                "tag_page1_0_k",
                "tag_page1_0_v",
            ],
        )
        self.assertEqual(len(call["args"]), 1)
        self.assertEqual(
            call["args"][0].group_ids,
            [
                "sglang-hicache:tag_page0",
                "sglang-hicache:tag_page0",
                "sglang-hicache:tag_page1",
                "sglang-hicache:tag_page1",
            ],
        )

    def test_old_mooncake_falls_back_to_three_arg_batch_put(self):
        store, fake_store = _make_store(
            enable_group_semantics=True,
            replicate_config_cls=ReplicateConfigWithoutGroupIds,
        )
        store.register_mem_pool_host(FakeHostKVCache(objects_per_page=2))

        result = store.batch_set_v1(["page0"], torch.tensor([0]))

        self.assertEqual(result, [True])
        self.assertEqual(fake_store.batch_put_calls[0]["args"], ())

    def test_mla_group_ids(self):
        store, fake_store = _make_store(is_mla_model=True)
        store.register_mem_pool_host(FakeHostKVCache(objects_per_page=1))

        result = store.batch_set_v1(["page0"], torch.tensor([0]))

        self.assertEqual(result, [True])
        call = fake_store.batch_put_calls[0]
        self.assertEqual(call["keys"], ["page0__k"])
        self.assertEqual(call["args"][0].group_ids, ["sglang-hicache:page0"])

    def test_split_heads_group_ids(self):
        store, fake_store = _make_store(
            should_split_heads=True,
            tp_rank=1,
            tp_size=2,
            tp_lcm_size=4,
        )
        store.register_mem_pool_host(FakeHostKVCache(objects_per_page=4))

        result = store.batch_set_v1(["page0"], torch.tensor([0]))

        self.assertEqual(result, [True])
        call = fake_store.batch_put_calls[0]
        self.assertEqual(
            call["keys"],
            ["page0_2_k", "page0_2_v", "page0_3_k", "page0_3_v"],
        )
        self.assertEqual(
            call["args"][0].group_ids,
            ["sglang-hicache:page0"] * 4,
        )

    def test_existing_filter_keeps_group_ids_aligned_with_missing_keys(self):
        store, fake_store = _make_store()
        store.register_mem_pool_host(FakeHostKVCache(objects_per_page=2))
        fake_store.existing_keys.update({"page0_0_k", "page1_0_v"})

        result = store.batch_set_v1(["page0", "page1"], torch.tensor([0, 1]))

        self.assertEqual(result, [True, True])
        call = fake_store.batch_put_calls[0]
        self.assertEqual(call["keys"], ["page0_0_v", "page1_0_k"])
        self.assertEqual(
            call["args"][0].group_ids,
            ["sglang-hicache:page0", "sglang-hicache:page1"],
        )

    def test_v2_put_attributes_keys_to_the_writing_session(self):
        store, fake_store = _make_store(
            enable_group_semantics=False,
            replicate_config_cls=ReplicateConfigWithSessionIds,
            is_mla_model=True,
        )
        store.register_mem_host_pool_v2(FakeMultiBufferPool(), PoolName.DEEPSEEK_V4_C4)

        result = store.batch_set_v2(
            [
                PoolTransfer(
                    name=PoolName.DEEPSEEK_V4_C4,
                    keys=["page0", "page1"],
                    host_indices=torch.tensor([0, 1]),
                )
            ],
            HiCacheStorageExtraInfo(extra_info={"session_id": "session-a"}),
        )

        self.assertEqual(result[PoolName.DEEPSEEK_V4_C4], [True, True])
        config = fake_store.batch_put_calls[0]["args"][0]
        self.assertEqual(config.session_ids, ["session-a", "session-a"])

    def test_v2_mixed_hits_build_metadata_only_for_missing_pages(self):
        """Pages already in the store must not have buffer metadata built for them."""

        class RecordingIndexerPool(FakeIndexerPool):
            def __init__(self):
                super().__init__()
                self.meta_calls = []

            def get_page_buffer_meta(self, indices):
                self.meta_calls.append(indices.tolist())
                return [3000 + int(i) for i in indices], [8] * len(indices)

        class RecordingMultiBufferPool(FakeMultiBufferPool):
            def __init__(self):
                super().__init__()
                self.meta_calls = []

            def get_page_buffer_meta(self, indices):
                self.meta_calls.append(indices.tolist())
                ptrs, sizes = [], []
                for i in indices:
                    ptrs.extend([4000 + int(i) * 10, 4001 + int(i) * 10])
                    sizes.extend([8, 16])
                return ptrs, sizes

        store, fake_store = _make_store(extra_backend_tag="tag", is_mla_model=True)
        indexer_pool = RecordingIndexerPool()
        c4_pool = RecordingMultiBufferPool()
        store.register_mem_host_pool_v2(indexer_pool, PoolName.INDEXER)
        store.register_mem_host_pool_v2(c4_pool, PoolName.DEEPSEEK_V4_C4)
        fake_store.existing_keys.update(
            {"tag_page1__indexer", "tag_page1__deepseek_v4_c4"}
        )
        keys = ["page0", "page1", "page2"]
        host_indices = torch.tensor([5, 6, 7])

        results = store.batch_set_v2(
            [
                PoolTransfer(
                    name=PoolName.INDEXER, keys=keys, host_indices=host_indices
                ),
                PoolTransfer(
                    name=PoolName.DEEPSEEK_V4_C4, keys=keys, host_indices=host_indices
                ),
            ]
        )

        self.assertEqual(results[PoolName.INDEXER], [True, True, True])
        self.assertEqual(results[PoolName.DEEPSEEK_V4_C4], [True, True, True])
        # Only the missing pages' host slots are materialized.
        self.assertEqual(indexer_pool.meta_calls, [[5, 7]])
        self.assertEqual(c4_pool.meta_calls, [[5, 7]])
        self.assertEqual(len(fake_store.batch_put_calls), 1)
        call = fake_store.batch_put_calls[0]
        self.assertEqual(
            call["keys"],
            [
                "tag_page0__indexer",
                "tag_page2__indexer",
                "tag_page0__deepseek_v4_c4",
                "tag_page2__deepseek_v4_c4",
            ],
        )
        self.assertEqual(call["ptrs"], [[3005], [3007], [4050, 4051], [4070, 4071]])
        self.assertEqual(call["sizes"], [[8], [8], [8, 16], [8, 16]])
        self.assertEqual(
            call["args"][0].group_ids,
            [
                "sglang-hicache:tag_page0",
                "sglang-hicache:tag_page2",
                "sglang-hicache:tag_page0",
                "sglang-hicache:tag_page2",
            ],
        )

    def test_v2_partly_stored_multi_object_page_puts_only_missing_objects(self):
        """A page with some objects stored must put the rest with their own pointers."""

        class RecordingKVDraftPool:
            page_size = 1

            def __init__(self):
                self.kv_buffer = torch.empty((128,), dtype=torch.uint8)
                self.meta_calls = []

            def get_page_buffer_meta(self, indices):
                self.meta_calls.append(indices.tolist())
                ptrs, sizes = [], []
                for i in indices:
                    ptrs.extend([5000 + int(i) * 10, 5001 + int(i) * 10])
                    sizes.extend([8, 8])
                return ptrs, sizes

        store, fake_store = _make_store(extra_backend_tag="tag")
        draft_pool = RecordingKVDraftPool()
        store.register_mem_host_pool_v2(draft_pool, PoolName.DRAFT)
        fake_store.existing_keys.update(
            {"tag_page0_0_draft_k", "tag_page1_0_draft_k", "tag_page1_0_draft_v"}
        )

        results = store.batch_set_v2(
            [
                PoolTransfer(
                    name=PoolName.DRAFT,
                    keys=["page0", "page1", "page2"],
                    host_indices=torch.tensor([5, 6, 7]),
                )
            ]
        )

        self.assertEqual(results[PoolName.DRAFT], [True, True, True])
        self.assertEqual(draft_pool.meta_calls, [[5, 7]])
        self.assertEqual(len(fake_store.batch_put_calls), 1)
        call = fake_store.batch_put_calls[0]
        self.assertEqual(
            call["keys"],
            ["tag_page0_0_draft_v", "tag_page2_0_draft_k", "tag_page2_0_draft_v"],
        )
        self.assertEqual(call["ptrs"], [5051, 5070, 5071])
        self.assertEqual(
            call["args"][0].group_ids,
            [
                "sglang-hicache:tag_page0",
                "sglang-hicache:tag_page2",
                "sglang-hicache:tag_page2",
            ],
        )

    def test_model_names_isolate_the_same_logical_key(self):
        store_a, fake_store_a = _make_store(
            enable_group_semantics=False, model_name="org/model-a"
        )
        store_b, fake_store_b = _make_store(
            enable_group_semantics=False, model_name="org/model-b"
        )
        store_a.register_mem_pool_host(FakeHostKVCache(objects_per_page=2))
        store_b.register_mem_pool_host(FakeHostKVCache(objects_per_page=2))

        self.assertEqual(store_a.batch_set_v1(["page0"], torch.tensor([0])), [True])
        self.assertEqual(store_b.batch_set_v1(["page0"], torch.tensor([0])), [True])

        keys_a = fake_store_a.batch_put_calls[0]["keys"]
        keys_b = fake_store_b.batch_put_calls[0]["keys"]
        self.assertEqual(keys_a, ["org-model-a_page0_0_k", "org-model-a_page0_0_v"])
        self.assertEqual(keys_b, ["org-model-b_page0_0_k", "org-model-b_page0_0_v"])
        self.assertTrue(set(keys_a).isdisjoint(keys_b))


class TestMooncakeReadFailureMetrics(CustomTestCase):
    def _store_with_reads(self, results):
        store, fake_store = _make_store(is_mla_model=True)
        store.enable_storage_metrics = True
        store.enable_diagnostic_metrics = True
        fake_store.batch_get_into = lambda keys, ptrs, sizes: results
        indexer_pool = FakeIndexerPool()
        store.register_mem_host_pool_v2(indexer_pool, PoolName.INDEXER)
        return store

    def _read(self, store, pages=2):
        return store.batch_get_v2(
            [
                PoolTransfer(
                    name=PoolName.INDEXER,
                    keys=[f"page{i}" for i in range(pages)],
                    host_indices=torch.arange(pages),
                )
            ]
        )

    def test_failures_are_counted_per_pool_value_and_raw_code(self):
        """Each failed key is counted under the pool's value ("indexer", not the
        enum repr) and the raw return value: 0 bytes read and an error code stay
        distinct, and a fully successful batch records nothing."""
        store = self._store_with_reads([0, -704])
        result = self._read(store)

        self.assertEqual(result[PoolName.INDEXER], [False, False])
        self.assertEqual(
            store.get_stats().read_failed_keys,
            {("indexer", 0): 1, ("indexer", -704): 1},
        )

        store = self._store_with_reads([8, 8])
        self.assertEqual(self._read(store)[PoolName.INDEXER], [True, True])
        self.assertEqual(store.get_stats().read_failed_keys, {})

    def test_short_sidecar_object_is_a_miss(self):
        store = self._store_with_reads([4, 8])
        self.assertEqual(self._read(store)[PoolName.INDEXER], [False, True])

    def test_get_stats_drains_so_counts_are_not_exported_twice(self):
        store = self._store_with_reads([-800, 8])
        self._read(store)
        self.assertEqual(store.get_stats().read_failed_keys, {("indexer", -800): 1})
        self.assertEqual(store.get_stats().read_failed_keys, {})

    def test_flag_off_counts_nothing(self):
        store = self._store_with_reads([-704, 8])
        store.enable_diagnostic_metrics = False
        self.assertEqual(self._read(store)[PoolName.INDEXER], [False, True])
        self.assertEqual(store.get_stats().read_failed_keys, {})


class TestMooncakeObjectMetrics(CustomTestCase):
    def test_put_counts_only_written_objects_and_their_pages(self):
        """The per-page object KPI divides put objects by put pages, so objects
        already in the store must count in neither; exists sees every object."""
        store, fake_store = _make_store(enable_group_semantics=False)
        store.enable_storage_metrics = True
        store.register_mem_pool_host(FakeHostKVCache(objects_per_page=2))
        # page0 is half stored, page1 fully stored.
        fake_store.existing_keys.update({"page0_0_k", "page1_0_k", "page1_0_v"})

        store.batch_set_v1(["page0", "page1"], torch.tensor([0, 1]))

        self.assertEqual(
            store.get_stats().storage_io,
            {("kv", "exists"): [4, 2, 0], ("kv", "put"): [1, 1, 8]},
        )
        self.assertEqual(store.get_stats().storage_io, {})


if __name__ == "__main__":
    unittest.main(verbosity=3)
