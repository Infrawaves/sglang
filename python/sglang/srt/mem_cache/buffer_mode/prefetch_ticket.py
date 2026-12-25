"""PP1 buffer-only tickets. Only the scheduler allocates and frees host slots.

A query may bind its own reservation after TP consensus. A fallback closes
the fast path until the scheduler has dispatched or retired it in FIFO order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName
from sglang.srt.mem_cache.pool_host.base import uses_shared_host_layout

if TYPE_CHECKING:
    import torch

    from sglang.srt.mem_cache.buffer_mode.pipeline import BufferModePipeline
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        HybridCacheController,
        PrefetchOperation,
    )


@dataclass(frozen=True)
class _Reservation:
    kv: torch.Tensor
    mamba: torch.Tensor | None


class LocalPrefetchWindow:
    MAX_TICKETS = 8

    def __init__(self, controller: HybridCacheController, pipeline: BufferModePipeline):
        self.cc = controller
        self.pipeline = pipeline
        self.reset()

    def reset(self) -> None:
        self.pending: dict[PrefetchOperation, _Reservation] = {}
        self.inflight: set[PrefetchOperation] = set()
        # Monotone operation IDs are compared locally, never across ranks.
        # The worker advances the fence before publishing a fallback hit.
        # The scheduler advances the watermark only after all parked hits clear.
        self.last_fallback = -1
        self.last_consumed = -1
        self.resolved_through = -1

    def issue(self, op: PrefetchOperation) -> bool:
        """Scheduler only. Unsupported requests keep the usual hit-time grant."""
        cc = self.cc
        pools = cc.mem_pool_host
        if (
            op.start_page
            or cc.storage_backend_type != "mooncake"
            or cc.storage_page_group != 1
            or cc.is_kv_sharded
            or uses_shared_host_layout(pools.anchor_entry.host_pool)
            or self.pipeline.pending_hit_allocs
            or len(self.pending) >= self.MAX_TICKETS
        ):
            return False
        needs_mamba = False
        names = set()
        for transfer in op.pool_transfers or ():
            if transfer.host_indices is not None or transfer.name in names:
                return False
            names.add(transfer.name)
            if (
                transfer.name
                in (PoolName.INDEXER, PoolName.DRAFT, PoolName.DRAFT_INDEXER)
                and transfer.indices_from_pool == PoolName.KV
                and transfer.hit_policy == PoolHitPolicy.ALL_PAGES
            ):
                continue
            if (
                transfer.name != PoolName.MAMBA
                or transfer.indices_from_pool is not None
                or transfer.hit_policy != PoolHitPolicy.TRAILING_PAGES
                or len(transfer.keys or ()) != 1
            ):
                return False
            needs_mamba = True

        # Reserve only for requests actually submitted. Bound the sum of
        # outstanding reservations, including the unused tail of each ticket.
        reserved = sum(len(r.kv) for r in self.pending.values())
        available = pools.available_size()
        used = max(
            0, pools.logical_size - available - self.pipeline.write_staged_tokens_
        )
        size = min(
            len(op.token_ids),
            pools.logical_size // 16 - reserved,
            cc.prefetch_capacity_limit - used,
            available,
        )
        size -= size % cc.page_size
        if size < cc.prefetch_threshold:
            return False
        if needs_mamba:
            pool = pools.get_pool(PoolName.MAMBA)
            if pool.page_size != 1 or uses_shared_host_layout(pool):
                return False
            if (
                sum(r.mamba is not None for r in self.pending.values())
                >= pool.size // 16
            ):
                return False

        kv = pools.alloc(size)
        if kv is None:
            return False
        mamba = None
        if needs_mamba:
            try:
                mamba = pools.alloc(1, pool=PoolName.MAMBA)
            finally:
                if mamba is None:
                    pools.free(kv)
            if mamba is None:
                return False
        self.pending[op] = _Reservation(kv, mamba)
        cc.prefetch_tokens_occupied += size
        return True

    def capacity(self, op: PrefetchOperation) -> int:
        """Worker vote in logical tokens. KV and the optional Mamba slot
        were reserved atomically. Zero also votes against overtaking a fallback.
        """
        if op.local_ticket is None or self.last_fallback > self.resolved_through:
            return 0
        return len(self.pending[op].kv)

    def peek(self, op: PrefetchOperation, name: PoolName, size: int) -> torch.Tensor:
        """Worker only, after MIN established that the entire hit fits."""
        reservation = self.pending[op]
        assert name in (PoolName.KV, PoolName.MAMBA)
        indices = reservation.kv if name == PoolName.KV else reservation.mamba
        assert indices is not None and size <= len(indices)
        return indices[:size]

    def consume(self, op: PrefetchOperation) -> None:
        """Scheduler after hit publication. Reclaim even if later queries stall."""
        reservation = self.pending.pop(op)
        used = 0
        if op.host_indices is not None:
            used = len(op.host_indices)
            self.inflight.add(op)
        else:
            op.local_ticket = None
            if reservation.mamba is not None:
                self.cc.mem_pool_host.free(reservation.mamba, pool=PoolName.MAMBA)
        unused = reservation.kv[used:]
        if len(unused):
            self.cc.mem_pool_host.free(unused)
            self.cc.prefetch_tokens_occupied -= len(unused)

    def finish(self, op: PrefetchOperation) -> None:
        self.inflight.remove(op)
        op.local_ticket = None
        if op.buffer_host_occupied_units is None:
            # Aborted before adoption. The normal stale ACK frees the entire
            # grant, and no ongoing/staged entry inherited its charge.
            self.cc.prefetch_tokens_occupied -= len(op.host_indices)

    def after_stop(self) -> None:
        """After all storage threads join, replace any outstanding final ACKs.

        StorageAttachment releases the scheduler-owned completed prefix.
        A ticket abandoned before adoption still owns its entire grant.
        """
        for op in list(self.pending):
            self.consume(op)
        for op in sorted(self.inflight, key=lambda op: op.id):
            if op.host_indices is None:
                continue
            self.cc.append_host_mem_release(
                op.host_indices[op.completed_tokens :],
                op.pool_transfers if not op.pool_transfers_done else None,
            )
            if op.buffer_host_occupied_units is None:
                self.cc.prefetch_tokens_occupied -= len(op.host_indices)
        self.reset()
