"""Small CPU fixtures for HiCache tests without a server or storage workers."""

import threading
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers import cache_controller
from sglang.srt.mem_cache import l2_transfer
from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.device_pool_info import (
    IndexKeyBufferInfo,
    IndexKeyLayout,
    MambaStateBufferInfo,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, MLATokenToKVPool
from sglang.srt.mem_cache.pool_host.base import host_memory_budget_scope
from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context
from sglang.test.tree_slots import tree_slots_of


def _allocator(page_size):
    pool = MHATokenToKVPool(
        size=max(128, 2 * page_size),
        page_size=page_size,
        dtype=torch.float16,
        head_num=1,
        head_dim=8,
        layer_num=1,
        device="cpu",
        enable_memory_saver=False,
        enable_alt_stream=False,
    )
    return PagedTokenToKVPoolAllocator(
        size=pool.size,
        page_size=page_size,
        dtype=pool.dtype,
        device="cpu",
        kvcache=pool,
        need_sort=False,
    )


def make_cache(page_size):
    return UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=_allocator(page_size),
            page_size=page_size,
            tree_slots=tree_slots_of((ComponentType.FULL,)),
            tree_core_backend="python",
        )
    )


def make_controller(controller_cls, *, page_size=64, host=None, **kwargs):
    if host is None:
        host = SimpleNamespace(
            anchor_entry=SimpleNamespace(host_pool=None), entry_map={}
        )
    # Only the stream/event factories need a device backend. Leave the real
    # layer counter, queues and L2 engine in place, without attaching L3.
    with (
        get_context().override_server_args(hicache_storage_page_size=None),
        patch.object(cache_controller, "device_module", torch.cpu),
        patch.object(l2_transfer, "device_module", torch.cpu),
    ):
        return controller_cls(
            token_to_kv_pool_allocator=_allocator(page_size),
            mem_pool_host=host,
            page_size=page_size,
            tp_group=None,
            load_cache_event=threading.Event(),
            **kwargs,
        )


def cpu_host_memory():
    """Replace Linux mmap prefaulting with unpinned CPU tensor allocation."""
    return patch(
        "sglang.srt.mem_cache.pool_host.common.alloc_mmap",
        new=lambda dims, dtype: torch.empty(dims, dtype=dtype),
    )


@host_memory_budget_scope(1 << 20)
def make_mla_host(
    *,
    page_size=2,
    pages=4,
    width=8,
    layout="page_first",
    dcp_size=1,
    dcp_rank=0,
    read_only=False,
):
    device = MLATokenToKVPool(
        size=page_size * pages,
        page_size=page_size,
        dtype=torch.uint8,
        kv_lora_rank=width - 1,
        qk_rope_head_dim=1,
        layer_num=2,
        device="cpu",
        enable_memory_saver=False,
    )
    with cpu_host_memory():
        return MLATokenToKVPoolHost(
            device.get_device_pool_infos()[0].buffer_info,
            host_to_device_ratio=1,
            host_size=0,
            page_size=page_size * dcp_size,
            layout=layout,
            pin_memory=False,
            device_capacity_tokens=device.size,
            start_layer=device.start_layer,
            end_layer=device.end_layer,
            target_layer_num=device.layer_num,
            host_token_capacity=pages * page_size,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
            host_buffer_read_only=read_only,
        )


@host_memory_budget_scope(1 << 20)
def make_mamba_host(*, temporal=None, conv=None, layout="page_first"):
    if temporal is None:
        temporal = torch.zeros((1, 8, 3))
        conv = [torch.zeros((1, 8, 2))]
    with cpu_host_memory():
        return MambaPoolHost(
            MambaStateBufferInfo(temporal=temporal, conv=tuple(conv)),
            host_to_device_ratio=1,
            host_size=0,
            device_capacity=temporal.shape[1] - 1,
            pin_memory=False,
            layout=layout,
        )


@host_memory_budget_scope(1 << 20)
def make_indexer_host(*, pages, page_size, dcp_size, dcp_rank, row_bytes=3):
    info = IndexKeyBufferInfo(
        page_size=page_size,
        compress_ratio=1,
        key_layout=IndexKeyLayout.KEY_ROWS,
        buffers=tuple(
            torch.zeros((page_size, 1, row_bytes), dtype=torch.uint8) for _ in range(2)
        ),
    )
    with cpu_host_memory():
        return DSAIndexerPoolHost(
            info,
            layer_mapping={0: 0, 1: 1},
            target_device_layer_num=2,
            num_host_pages=pages,
            transfer_page_size=page_size,
            layout="page_first",
            buffer_device="cpu",
            dtype=torch.uint8,
            pin_memory=False,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
        )
