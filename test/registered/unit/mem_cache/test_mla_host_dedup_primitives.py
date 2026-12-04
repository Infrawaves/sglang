import math
import mmap
import unittest
import weakref
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, MLATokenToKVPool
from sglang.srt.mem_cache.mla_host_dedup import (
    MLAHostDedupBroadcaster,
    MLAHostDedupContext,
    maybe_create_mla_host_dedup_context,
)
from sglang.srt.mem_cache.pool_host.common import (
    ALLOC_MEMORY_FUNCS,
    HostTensorAllocator,
    alloc_with_host_register,
)
from sglang.srt.mem_cache.pool_host.dsa import (
    DSAIndexerPoolHost,
)
from sglang.srt.mem_cache.pool_host.mla import MLAHostAllocation, MLATokenToKVPoolHost
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


def _device_pool_stub(*, layer_num: int, **fields) -> SimpleNamespace:
    return SimpleNamespace(
        layer_num=layer_num,
        layer_shard_enabled=False,
        **fields,
    )


class _FakeStream:
    pass


class TestMLAHostDedupPrimitives(unittest.TestCase):
    def test_zero_row_indexer_skips_only_its_own_broadcast(self):
        broadcaster = MLAHostDedupBroadcaster.__new__(MLAHostDedupBroadcaster)
        broadcaster.device_pool = SimpleNamespace(
            kv_buffer=[torch.zeros((4, 3)), torch.zeros((4, 3))],
            kv_cache_dim=3,
        )
        broadcaster.kv_staging = torch.empty(12)
        broadcaster.idx_bufs = [torch.empty((0, 8)), torch.zeros((2, 8))]
        broadcaster.idx_staging = torch.empty(16)
        broadcaster.idx_elem = 8
        indices, pages = torch.arange(4), torch.arange(2)
        with mock.patch.object(broadcaster, "_bcast_layer") as broadcast:
            broadcaster.broadcast_loaded_layer(0, (indices, pages))
            self.assertEqual(broadcast.call_count, 1)
            self.assertIs(
                broadcast.call_args.args[0], broadcaster.device_pool.kv_buffer
            )
            broadcast.reset_mock()
            broadcaster.broadcast_loaded_layer(1, (indices, pages))
            self.assertEqual(broadcast.call_count, 2)
            self.assertIs(
                broadcast.call_args_list[0].args[0], broadcaster.device_pool.kv_buffer
            )
            self.assertIs(broadcast.call_args_list[1].args[0], broadcaster.idx_bufs)
            self.assertIs(broadcast.call_args_list[1].args[2], pages)

    def test_disabled_flag_is_a_noop(self):
        with mock.patch(
            "sglang.srt.mem_cache.mla_host_dedup.mla_host_dedup_eligible"
        ) as eligible:
            context = maybe_create_mla_host_dedup_context(
                object(), object(), None, None, None, enabled=False
            )

        self.assertIsNone(context)
        eligible.assert_not_called()

    def test_dummy_host_pools_keep_allocator_metadata_only(self):
        mla_device_pool = _device_pool_stub(
            layer_num=2,
            store_dtype=torch.float16,
            kv_lora_rank=4,
            qk_rope_head_dim=2,
            size=8,
            start_layer=0,
            end_layer=2,
        )
        with mock.patch.object(
            HostTensorAllocator,
            "allocate",
            side_effect=AssertionError("ordinary dummy must not allocate"),
        ):
            mla_host = MLATokenToKVPoolHost(
                MLAHostAllocation(
                    dtype=mla_device_pool.store_dtype,
                    kv_lora_rank=mla_device_pool.kv_lora_rank,
                    qk_rope_head_dim=mla_device_pool.qk_rope_head_dim,
                    kv_cache_dim=(
                        mla_device_pool.kv_lora_rank + mla_device_pool.qk_rope_head_dim
                    ),
                    size_per_token=(
                        mla_device_pool.kv_lora_rank + mla_device_pool.qk_rope_head_dim
                    )
                    * mla_device_pool.store_dtype.itemsize
                    * (mla_device_pool.layer_num),
                ),
                host_to_device_ratio=2,
                host_size=0,
                page_size=2,
                layout="page_first",
                pin_memory=False,
                device_capacity_tokens=mla_device_pool.size,
                start_layer=mla_device_pool.start_layer,
                end_layer=mla_device_pool.end_layer,
                target_layer_num=mla_device_pool.layer_num,
            )

        self.assertTrue(mla_host._is_dummy)
        self.assertIsNone(mla_host.kv_buffer)
        self.assertIsNone(mla_host.data_ptrs)
        self.assertEqual(mla_host.get_contiguous_buf_infos(), ([], [], []))
        slots = mla_host.alloc(2)
        self.assertEqual(slots.tolist(), [0, 1])
        with self.assertRaisesRegex(AssertionError, "load on a dummy"):
            mla_host.load_to_device_per_layer(
                mla_device_pool, slots, slots, layer_id=0, io_backend="kernel"
            )

        dsa_device_pool = _device_pool_stub(
            layer_num=2,
            store_dtype=torch.float16,
            size=8,
            start_layer=0,
            end_layer=2,
            index_head_dim=128,
            quant_block_size=128,
            page_size=2,
            index_page_size=2,
            skip_topk_layers=[False] * 2,
            index_kpool=1,
            model_layer_ids=(0, 1),
            kv_buffer=[object()] * 2,
            index_key_cache=SimpleNamespace(buffer=[object()] * 2),
        )
        dsa_device_pool.get_device_pool_infos = lambda: (
            DSATokenToKVPool.get_device_pool_infos(dsa_device_pool)
        )
        dsa_device_pool._should_allocate_index_layer = lambda layer: (
            DSATokenToKVPool._should_allocate_index_layer(dsa_device_pool, layer)
        )
        from sglang.srt.mem_cache.device_pool_info import (
            IndexKeyBufferInfo,
            IndexKeyLayout,
        )

        info = IndexKeyBufferInfo(
            page_size=2,
            compress_ratio=1,
            key_layout=IndexKeyLayout.PAGED_FP8_KEYS_WITH_SCALES,
            buffers=tuple(torch.empty((4, 264), dtype=torch.uint8) for _ in range(2)),
        )
        indexer_host = DSAIndexerPoolHost(
            info,
            layer_mapping={0: 0, 1: 1},
            target_device_layer_num=2,
            num_host_pages=mla_host.page_num,
            transfer_page_size=mla_host.page_size,
            layout=mla_host.layout,
            buffer_device="cpu",
            dtype=dsa_device_pool.store_dtype,
            pin_memory=False,
            is_dummy=True,
        )

        self.assertTrue(indexer_host._is_dummy)
        self.assertIsNone(indexer_host.index_k_with_scale_buffer)
        self.assertIsNone(indexer_host.index_k_device_ptrs)
        self.assertEqual(indexer_host.size, mla_host.size)
        with self.assertRaisesRegex(AssertionError, "load on a dummy"):
            indexer_host.load_to_device_per_layer(
                dsa_device_pool, slots, slots, layer_id=0, io_backend="kernel"
            )

    def test_dummy_and_physical_hosts_share_capacity_geometry(self):
        """Dedup peers must allocate identical IDs despite different host payloads."""
        for dcp_size in (1, 2):
            for host_size in (0, 0.000002):
                with self.subTest(dcp_size=dcp_size, host_size=host_size):
                    pool = MLATokenToKVPool(
                        size=8,
                        page_size=2,
                        layer_num=2,
                        dtype=torch.float16,
                        kv_lora_rank=4,
                        qk_rope_head_dim=2,
                        start_layer=7,
                        end_layer=9,
                        device="cpu",
                        enable_memory_saver=False,
                    )
                    pool.host_capacity_tokens = 16
                    kwargs = dict(
                        host_to_device_ratio=2,
                        host_size=host_size,
                        page_size=4,
                        layout="page_first",
                        pin_memory=False,
                        dcp_size=dcp_size,
                    )
                    with (
                        mock.patch(
                            "sglang.srt.mem_cache.pool_host.base.host_memory_budget_bytes",
                            return_value=1 << 30,
                        ),
                        mock.patch(
                            "sglang.srt.mem_cache.pool_host.common.alloc_mmap",
                            side_effect=lambda dims, dtype=torch.float16: torch.zeros(
                                dims, dtype=dtype, device="cpu"
                            ),
                        ),
                    ):
                        host = MLATokenToKVPoolHost(
                        pool.get_device_pool_infos()[0].buffer_info,
                        device_capacity_tokens=(
                            pool.size
                            if pool.host_capacity_tokens is None
                            else pool.host_capacity_tokens
                        ),
                        start_layer=pool.start_layer,
                        end_layer=pool.end_layer,
                        target_layer_num=(
                            (pool.layer_num + pool.layer_shard_size - 1)
                            // pool.layer_shard_size
                            if pool.layer_shard_enabled
                            else pool.layer_num
                        ),
                            layer_shard_enabled=pool.layer_shard_enabled,
                            **kwargs,
                        )
                    dummy = MLATokenToKVPoolHost(
                        MLAHostAllocation(
                            dtype=pool.store_dtype,
                            kv_lora_rank=pool.kv_lora_rank,
                            qk_rope_head_dim=pool.qk_rope_head_dim,
                            kv_cache_dim=(pool.kv_lora_rank + pool.qk_rope_head_dim),
                            size_per_token=(pool.kv_lora_rank + pool.qk_rope_head_dim)
                            * pool.store_dtype.itemsize
                            * (pool.layer_num),
                        ),
                        device_capacity_tokens=pool.host_capacity_tokens,
                        start_layer=pool.start_layer,
                        end_layer=pool.end_layer,
                        target_layer_num=pool.layer_num,
                        **kwargs,
                    )
                    self.addCleanup(host.destroy)
                    self.addCleanup(dummy.destroy)
                    self.assertEqual(
                        (host.size, host.page_num, host.page_size, host.size_per_token),
                        (
                            dummy.size,
                            dummy.page_num,
                            dummy.page_size,
                            dummy.size_per_token,
                        ),
                    )
                    self.assertIsNone(dummy.kv_buffer)
                    count = host.logical_size // 4 * 4
                    self.assertEqual(
                        host.alloc(count).tolist(), dummy.alloc(count).tolist()
                    )

    def test_layer_broadcast_reuses_full_staging_capacity(self):
        broadcaster = MLAHostDedupBroadcaster.__new__(MLAHostDedupBroadcaster)
        broadcaster.is_src = True
        broadcaster.src_global_rank = 0
        broadcaster.group = object()

        layer_buffers = [
            torch.arange(24, dtype=torch.float32).reshape(6, 1, 4),
            torch.arange(24, 48, dtype=torch.float32).reshape(6, 1, 4),
        ]
        target = torch.tensor([0, 2, 5], dtype=torch.int64)
        staging = torch.empty(2 * 3 * 4, dtype=torch.float32)

        with mock.patch.object(torch.distributed, "broadcast") as broadcast:
            broadcaster._bcast_layer(layer_buffers, staging, target, 4, layer_id=1)

        broadcast.assert_called_once()
        expected = layer_buffers[1].index_select(0, target)
        torch.testing.assert_close(
            staging[: expected.numel()].view_as(expected), expected
        )

        broadcaster.is_src = False
        received = [torch.zeros_like(layer) for layer in layer_buffers]
        with mock.patch.object(torch.distributed, "broadcast"):
            broadcaster._bcast_layer(received, staging, target, 4, layer_id=1)
        torch.testing.assert_close(received[1].index_select(0, target), expected)

    def test_chunk_tokens_uses_environment(self):
        device_pool = _device_pool_stub(
            layer_num=2,
            device=torch.device("cpu"),
            kv_cache_dim=4,
            kv_buffer=[torch.empty(3, 1, 4), torch.empty(3, 1, 4)],
        )

        with (
            envs.SGLANG_MLA_DEDUP_CHUNK_TOKENS.override(7),
            mock.patch(
                "sglang.srt.mem_cache.mla_host_dedup.mla_dedup_rank_and_size",
                return_value=(0, 2),
            ),
        ):
            broadcaster = MLAHostDedupBroadcaster(
                device_pool, group=object(), src_global_rank=0
            )

        self.assertEqual(broadcaster.chunk_tokens, 7)
        self.assertEqual(broadcaster.kv_staging.numel(), 2 * 7 * 4)

    def test_chunk_tokens_must_be_positive(self):
        device_pool = _device_pool_stub(
            layer_num=2,
            device=torch.device("cpu"),
            kv_cache_dim=4,
            kv_buffer=[torch.empty(3, 1, 4), torch.empty(3, 1, 4)],
        )

        with (
            envs.SGLANG_MLA_DEDUP_CHUNK_TOKENS.override(0),
            mock.patch(
                "sglang.srt.mem_cache.mla_host_dedup.mla_dedup_rank_and_size",
                return_value=(0, 2),
            ),
            self.assertRaisesRegex(ValueError, "must be positive"),
        ):
            MLAHostDedupBroadcaster(device_pool, group=object(), src_global_rank=0)

    def test_build_eagerly_warms_dedicated_nccl_group(self):
        tp_group = object()
        dedicated_group = object()
        device_pool = _device_pool_stub(
            layer_num=2,
            device=torch.device("cpu"),
            kv_cache_dim=4,
            kv_buffer=[torch.empty(3, 1, 4)],
        )

        with (
            mock.patch(
                "sglang.srt.mem_cache.mla_host_dedup.is_dp_attention_enabled",
                return_value=False,
            ),
            mock.patch(
                "sglang.srt.mem_cache.mla_host_dedup.mla_dedup_rank_and_size",
                return_value=(0, 2),
            ),
            mock.patch.object(
                torch.distributed,
                "get_process_group_ranks",
                return_value=[4, 5],
            ),
            mock.patch(
                "sglang.srt.distributed.parallel_state.create_custom_parallel_group",
                return_value=dedicated_group,
            ) as create_group,
            mock.patch.object(torch.distributed, "broadcast") as broadcast,
            mock.patch.object(torch.cuda, "synchronize") as synchronize,
        ):
            broadcaster = MLAHostDedupBroadcaster.build(
                device_pool, tp_group, attn_tp_group=None
            )

        create_group.assert_called_once_with(group_ranks=[4, 5], backend="nccl")
        broadcast.assert_called_once()
        self.assertEqual(broadcast.call_args.args[0].numel(), 1)
        self.assertIs(broadcast.call_args.kwargs["group"], dedicated_group)
        self.assertEqual(broadcast.call_args.kwargs["src"], 4)
        synchronize.assert_called_once_with(device_pool.device)
        self.assertIs(broadcaster.group, dedicated_group)

    def test_indexer_pages_preserve_logical_order(self):
        broadcaster = MLAHostDedupBroadcaster.__new__(MLAHostDedupBroadcaster)
        broadcaster.device = torch.device("cpu")
        broadcaster.device_pool = SimpleNamespace(page_size=4)
        broadcaster.idx_bufs = [object()]

        device_indices = torch.tensor([8, 9, 10, 11, 0, 1, 2, 3])
        prepared_indices, page_indices = broadcaster.prepare_broadcast(
            device_indices, _FakeStream()
        )

        self.assertIs(prepared_indices, device_indices)
        torch.testing.assert_close(page_indices, torch.tensor([2, 0]))

    def test_indexer_rejects_partial_pages(self):
        broadcaster = MLAHostDedupBroadcaster.__new__(MLAHostDedupBroadcaster)
        broadcaster.device = torch.device("cpu")
        broadcaster.device_pool = SimpleNamespace(page_size=4)
        broadcaster.idx_bufs = [object()]

        with self.assertRaisesRegex(ValueError, "page-aligned device indices"):
            broadcaster.prepare_broadcast(torch.arange(7), _FakeStream())

    def test_context_destroys_all_owned_process_groups(self):
        broadcaster = mock.Mock()
        hit_group = object()
        completion_group = object()
        context = MLAHostDedupContext(
            broadcaster=broadcaster,
            prefetch_hits_sync_groups=[hit_group],
            prefetch_completion_sync_groups=[completion_group],
        )

        with mock.patch.object(torch.distributed, "destroy_process_group") as destroy:
            context.destroy()

        broadcaster.destroy.assert_called_once()
        self.assertEqual(
            destroy.call_args_list,
            [mock.call(hit_group), mock.call(completion_group)],
        )
        self.assertIsNone(context.prefetch_hits_sync_groups)
        self.assertIsNone(context.prefetch_completion_sync_groups)


class _MappingAllocator(HostTensorAllocator):
    def __init__(self):
        super().__init__()
        self.byte_counts = []
        self.mappings = []

    def allocate(self, dims, dtype, device):
        size = math.prod(dims) * dtype.itemsize
        mm = mmap.mmap(-1, size)
        self.byte_counts.append(size)
        self.mappings.append(weakref.ref(mm))
        return torch.frombuffer(mm, dtype=dtype).reshape(dims)


class TestSharedMLAHostInitialization(CustomTestCase):
    def _device_pool(self):
        return MLATokenToKVPool(
            size=8,
            page_size=2,
            layer_num=2,
            dtype=torch.float16,
            kv_lora_rank=4,
            qk_rope_head_dim=2,
            start_layer=0,
            end_layer=2,
            device="cpu",
            enable_memory_saver=False,
        )

    def test_dummy_initializes_the_same_bytes_without_retaining_or_pinning(self):
        """A broadcast follower must populate its share without becoming a data owner."""
        module = "sglang.srt.mem_cache.pool_host"
        for layout, host_size in (
            ("layer_first", 0),
            ("page_first", 0),
            # 1 kB fixed size: dummy and real also agree on the host_size > 0 branch.
            ("page_first_direct", 0.000001),
        ):
            real_allocator, dummy_allocator = (
                _MappingAllocator(),
                _MappingAllocator(),
            )
            with (
                self.subTest(layout=layout, host_size=host_size),
                mock.patch.dict(ALLOC_MEMORY_FUNCS, {"cpu": alloc_with_host_register}),
                mock.patch(f"{module}.common._cuda_host_register") as pin,
                mock.patch(
                    f"{module}.base.sync_fixed_hicache_size",
                    side_effect=lambda size, _: size,
                ),
                mock.patch(
                    f"{module}.base.host_memory_budget_bytes",
                    return_value=1 << 30,
                ),
            ):
                real = MLATokenToKVPoolHost(
                    self._device_pool().get_device_pool_infos()[0].buffer_info,
                    2,
                    host_size,
                    2,
                    layout,
                    device_capacity_tokens=8,
                    start_layer=0,
                    end_layer=2,
                    target_layer_num=2,
                    host_allocator=real_allocator,
                    host_buffer_read_only=True,
                )
                self.assertEqual(pin.call_count, 1)
                pin.reset_mock()
                pool = self._device_pool()
                dummy = MLATokenToKVPoolHost(
                    MLAHostAllocation(
                        dtype=pool.store_dtype,
                        kv_lora_rank=pool.kv_lora_rank,
                        qk_rope_head_dim=pool.qk_rope_head_dim,
                        kv_cache_dim=(pool.kv_lora_rank + pool.qk_rope_head_dim),
                        size_per_token=(pool.kv_lora_rank + pool.qk_rope_head_dim)
                        * pool.store_dtype.itemsize
                        * pool.layer_num,
                    ),
                    2,
                    host_size,
                    2,
                    layout,
                    device_capacity_tokens=8,
                    start_layer=0,
                    end_layer=2,
                    target_layer_num=2,
                    host_allocator=dummy_allocator,
                    host_buffer_read_only=True,
                )
                pin.assert_not_called()
            with self.subTest(layout=layout, host_size=host_size):
                self.assertEqual(real.size, dummy.size)
                self.assertEqual(
                    real_allocator.byte_counts, dummy_allocator.byte_counts
                )
                self.assertIsNone(dummy.kv_buffer)
                self.assertIsNone(dummy.data_refs)
                self.assertIsNone(dummy.data_ptrs)
                self.assertEqual(dummy.get_contiguous_buf_infos(), ([], [], []))
                self.assertIsNone(dummy_allocator.mappings[0]())
                self.assertIsNotNone(real_allocator.mappings[0]())
                self.assertEqual(dummy.alloc(2).tolist(), [0, 1])


if __name__ == "__main__":
    unittest.main()
