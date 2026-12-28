"""Ephemeral, rank-local CPU reservations. No CUDA calls in the worker."""

import logging
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar

logger = logging.getLogger(__name__)
_current = ContextVar("hicache_prefault", default=None)


class _Reservations:
    def __init__(self):
        self.pending = deque()

    def take(self, size):
        if not self.pending:
            return None
        if self.pending[0][0] != size:
            # Never reuse storage with a different extent, and never retain
            # a stale plan while allocating a second set of pools.
            logger.warning("HiCache prefault size changed, discarding unused plan")
            self.close()
            return None
        _, future = self.pending.popleft()
        start = time.perf_counter()
        try:
            mapping = future.result()
        except OSError:
            self.close()
            logger.warning("Prefault failed; retrying synchronously", exc_info=True)
            return None
        logger.info(
            "[startup-timing] hicache_prefault_take bytes=%d wait_s=%.4f",
            size,
            time.perf_counter() - start,
        )
        return mapping

    def close(self):
        for _, future in self.pending:
            future.cancel()
        while self.pending:
            _, future = self.pending.popleft()
            if not future.cancelled():
                try:
                    future.result().close()
                except Exception:
                    logger.warning("Unused HiCache prefault failed", exc_info=True)


def take_mapping(size):
    reservations = _current.get()
    return reservations.take(size) if reservations is not None else None


@contextmanager
def prefault_scope(sizes, budget, allocate):
    """Sequentially prefault anonymous CPU buffers while graphs are captured."""
    if (
        not sizes
        or any(size <= 0 for size in sizes)
        or sum(sizes) > budget
        or _current.get() is not None
    ):
        raise ValueError("Invalid or over-budget HiCache prefault plan")
    reservations = _Reservations()
    with ThreadPoolExecutor(1, thread_name_prefix="hicache-prefault") as pool:
        token = _current.set(reservations)
        try:
            for size in sizes:
                reservations.pending.append((size, pool.submit(allocate, size)))
            yield
        finally:
            _current.reset(token)
            reservations.close()


def _prepare_prefault(plan, memory):
    """Sample rank-local headroom without starting any allocations."""
    if not plan:
        return None
    if (
        memory.enable_mla_hicache_per_node
        or memory.enable_kda_hicache_node_aggregate
        or memory.hicache_draft_node_merge
    ):
        # Node-shared pools bypass take_mapping() and would coexist with
        # private reservations charged against the same budget snapshot.
        logger.warning("Skipping HiCache prefault for node-shared host pools")
        return None

    from mmap import PAGESIZE

    from sglang.srt.mem_cache.pool_host.base import host_memory_budget_bytes
    from sglang.srt.mem_cache.pool_host.common import _mooncake_private_threads

    threads = _mooncake_private_threads()
    if not threads:
        return None
    sizes = [int(s) for s in plan]
    if any(s <= 0 for s in sizes):
        raise ValueError("HiCache prefault sizes must be positive")
    sizes = [(s + PAGESIZE - 1) // PAGESIZE * PAGESIZE for s in sizes]
    try:
        budget = host_memory_budget_bytes(auto_size=True)
    except RuntimeError as exc:
        # The real pools still enforce their explicit-size or auto-size policy.
        logger.warning("Skipping HiCache prefault: %s", exc)
        return None
    fraction = memory.hicache_host_memory_fraction
    limit = budget if fraction is None else int(budget * fraction)
    if sum(sizes) > limit:
        logger.warning("HiCache prefault plan exceeds rank budget; skipping")
        return None
    return sizes, threads, budget, limit


def maybe_start_prefault(*, startup, plan, memory) -> bool:
    """Start prefault only after all ranks have accepted their own snapshots."""
    import torch
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    # Resolved dp_size counts independent TP/PP worlds. Attention DP is
    # already inside WORLD and has its own attn_dp_size.
    if parallel.dp_size > 1:
        if plan:
            logger.warning("Skipping HiCache prefault for independent DP replicas")
        return False

    try:
        prepared = _prepare_prefault(plan, memory)
        vote = int(prepared is not None)
    except ValueError:
        # Propagate a malformed plan to all ranks before any peer starts.
        vote = -1

    if torch.distributed.is_initialized():
        world = parallel.world_group
        if world.world_size > 1:
            # MIN also fences sampling. If one rank skips, all ranks must use
            # normal sizing so none samples memory depleted by a peer.
            status = torch.tensor([vote], dtype=torch.int32, device="cpu")
            torch.distributed.all_reduce(
                status, op=torch.distributed.ReduceOp.MIN, group=world.cpu_group
            )
            vote = status.item()
    if vote < 0:
        raise ValueError("HiCache prefault sizes must be positive integers")
    if not vote:
        return False

    from sglang.srt.mem_cache.pool_host.base import host_memory_budget_scope
    from sglang.srt.mem_cache.storage.mmap.mmap_allocator import (
        _mmap_private_parallel_prefaulted,
    )

    sizes, threads, budget, limit = prepared
    # auto_size_hicache applies the fraction itself to this raw snapshot.
    startup.enter_context(host_memory_budget_scope(budget))
    startup.enter_context(
        prefault_scope(
            sizes,
            limit,
            lambda n: _mmap_private_parallel_prefaulted(n, threads, touch_pages=True),
        )
    )
    return True
