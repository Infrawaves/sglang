"""Early image preparation sees only scheduler-published storage boundaries."""

from array import array
from collections import OrderedDict
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle  # noqa: E402
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (  # noqa: E402
    PrefetchOperation,
)
from sglang.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from sglang.srt.mem_cache.unified_radix_cache import (  # noqa: E402
    UnifiedRadixCache,
    _OngoingPrefetch,
)
from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _cache():
    cache = object.__new__(UnifiedRadixCache)
    cache.pending_hit_allocs = OrderedDict()
    cache._inflight_prefetch_io_ops = set()
    handle = CacheRequestHandle("r", 0)
    op = PrefetchOperation(handle, list(range(24)))
    op.storage_start = 8
    op.storage_hit_count = 16
    op.hash_value = ["a", "b", "c", "d"]
    cache.ongoing_prefetch = {
        handle: _OngoingPrefetch(0, RadixKey(array("q", range(24))), None, op, None, {})
    }
    cache.tree_core = SimpleNamespace(page_size=4)
    cache.host_memory_mode = "cache"
    cache.buffer_pipeline = None
    cache.prefetch_threshold = 4
    cache.enable_storage_metrics = False
    cache.enable_diagnostic_metrics = False
    cache.kda_l3_stats = None
    cache._invalidate_absent_from_hit_query = Mock()
    cache._record_storage_prefetch_hit = Mock()
    cache._account_prefetch_outcome = Mock()
    cache._resolve_storage_prefetch_tokens = Mock()
    cache._alloc_prefetch_aux_staging = lambda info, count: True
    cache.cache_controller = SimpleNamespace(
        prefetch_hit_queue=Queue(),
        prefetch_buffer=Queue(),
        ack_prefetch_queue=Queue(),
        ack_backup_queue=Queue(),
        host_mem_release_queue=Queue(),
        allocate_storage_hit=lambda *a, **kw: (list(range(16)), 16),
    )
    return cache, handle, op


def _drain(cache, count):
    cache._drain_storage_control_queues_impl(
        n_storage_hit=count,
        n_ack_prefetch=0,
        n_backup=0,
        n_release=0,
        extra_release_counts=None,
        log_metrics=False,
    )


def test_background_result_is_invisible_until_consensus_drain():
    cache, handle, op = _cache()
    assert cache.get_prefetch_prefix_hint(handle) is None
    cache.cache_controller.prefetch_hit_queue.put(op)
    _drain(cache, 0)
    assert cache.get_prefetch_prefix_hint(handle) is None
    _drain(cache, 1)
    assert cache.get_prefetch_prefix_hint(handle) == 24
    assert cache.cache_controller.prefetch_buffer.get_nowait() is op


def test_host_capacity_shortens_the_preparation_hint():
    cache, handle, op = _cache()
    cache.cache_controller.allocate_storage_hit = lambda *a, **kw: (list(range(8)), 8)
    cache.cache_controller.prefetch_hit_queue.put(op)
    _drain(cache, 1)
    assert cache.get_prefetch_prefix_hint(handle) == 16


def test_retired_read_does_not_keep_a_stale_prefix_hint():
    cache, handle, op = _cache()
    cache.cache_controller.prefetch_hit_queue.put(op)
    _drain(cache, 1)
    cache.ongoing_prefetch.clear()
    assert cache.get_prefetch_prefix_hint(handle) == 0


def test_staged_buffer_read_remains_a_preparation_hint():
    cache, handle, _ = _cache()
    cache.ongoing_prefetch.clear()
    cache.buffer_pipeline = SimpleNamespace(
        staged_prefetches={handle: SimpleNamespace(matched_len=8, num_tokens=12)}
    )
    assert cache.get_prefetch_prefix_hint(handle) == 20


def test_buffer_queue_prefetch_shortens_the_preparation_hint():
    from sglang.srt.mem_cache.buffer_mode.pipeline import BufferModePipeline

    cache, handle, op = _cache()
    op.scheduler_prefix_hint = 24
    op.pool_transfers = None
    cache.cache_controller.prefetch_tokens_occupied = 0
    pipeline = object.__new__(BufferModePipeline)
    pipeline._cache = cache
    pipeline.host_allocation_units = lambda host_indices, pool_transfers: len(
        host_indices
    )

    cache.buffer_pipeline = pipeline
    cache._queue_prefetch(
        op,
        cache.ongoing_prefetch[handle],
        hit_tokens=16,
        host_indices=list(range(8)),
        alloc_len=8,
    )

    assert cache.get_prefetch_prefix_hint(handle) == 16
