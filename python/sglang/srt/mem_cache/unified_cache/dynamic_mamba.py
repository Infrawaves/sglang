"""Batch-owned GPU snapshots and request-owned host checkpoints for PD decode."""

from collections import Counter, deque

import msgspec
import torch

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.unified_cache.components.mamba import submit_mamba_backup
from sglang.srt.runtime_context import (
    mamba_track_grid,
    max_speculative_num_draft_tokens,
)


class TrackingLease(msgspec.Struct, eq=False):
    slot: torch.Tensor
    refs: int = 0
    busy: bool = False


class HostCheckpoint(msgspec.Struct, eq=False):
    slot: torch.Tensor
    boundary: int = 0
    event: object = None
    discard: bool = False


class DynamicMamba:
    """Borrow free live-state slots until verify and D2H have both retired."""

    def __init__(self, table):
        self.allocator = table.mamba_allocator
        self.dummy = torch.tensor([0, -1], device=table.device, dtype=torch.int64)
        self.host = {}
        self.pending = deque()
        self.leases = {}
        self.stats = Counter()

    def plan(self, batch, *, queued_rows=0):
        # Each launch owns a fresh list, also retained by ScheduleBatch.copy().
        grid = mamba_track_grid(batch.tree_cache.page_size)
        plain = batch.spec_algorithm.is_none()
        width = 1 if plain else max_speculative_num_draft_tokens()
        window = width * (2 if batch.enable_overlap else 1)
        # DFlash commit skips negative destinations. Slot zero is writable.
        n = len(batch.reqs)
        slots = [None] * n
        for i, req in enumerate(batch.reqs):
            if plain:
                if not batch.mamba_track_mask_cpu[i]:
                    continue
            elif req.kv.kv_committed_len % grid + window < grid:
                continue
            lease = self.leases.get(req)
            if lease is None:
                # Leave capacity for deferred PD admission.
                slot = (
                    self.allocator.alloc(1)
                    if self.allocator.available_size() > queued_rows
                    else None
                )
                if slot is None:
                    self.stats["no_gpu_slot"] += 1
                    continue
                lease = self.leases[req] = TrackingLease(slot)
            elif lease.busy or plain or lease.refs != 1 or 2 * width > grid:
                # Share only when at most one of two verifies can cross the grid.
                continue
            slots[i] = lease.slot
            lease.refs += 1
        batch.mamba_dynamic_slots = slots
        dummy = self.dummy[:1] if plain else self.dummy[1:]
        batch.mamba_track_indices = (
            torch.cat([slot if slot is not None else dummy for slot in slots])
            if any(slot is not None for slot in slots)
            else dummy.expand(n).contiguous()
        )
        if plain:
            batch.mamba_track_mask = batch.mamba_track_indices != 0

    def _release(self, req):
        lease = self.leases[req]
        lease.refs -= 1
        if not lease.refs:
            del self.leases[req]
            self.allocator.free(lease.slot)

    def settle(self, cache, batch, tokens):
        # The result fence covers the snapshot. Transfer its lease to D2H.
        grid = mamba_track_grid(cache.page_size)
        plain = batch.spec_algorithm.is_none()
        for i, slot in enumerate(batch.mamba_dynamic_slots):
            if slot is None:
                continue
            req = batch.reqs[i]
            if req.finished() or req.is_retracted or not cache.enable_storage:
                self._release(req)
                continue
            end = req.kv.kv_committed_len
            if plain:
                end -= req.decode_batch_idx - batch.mamba_decode_batch_idx_cpu[i]
            start = end - len(tokens[i])
            if end // grid == start // grid:
                self._release(req)
                continue
            self._copy(cache, req, end // grid * grid)

    def _copy(self, cache, req, boundary):
        lease = self.leases[req]
        if lease.busy:
            self._release(req)
            return
        lease.busy = True
        checkpoint = self.host.get(req)
        if checkpoint is None:
            pool = cache.host_pool_group.get_pool(PoolName.MAMBA)
            host_slot = pool.alloc(1)
            if host_slot is None:
                self.stats["no_host_slot"] += 1
                # Keep the FIFO aligned even on a rank with no host space.
                self.pending.append((req, None))
                return
            checkpoint = self.host[req] = HostCheckpoint(host_slot)
        try:
            checkpoint.event = submit_mamba_backup(
                cache.cache_controller, checkpoint.slot, lease.slot
            )
        except Exception:
            # Submission drains failed transfers. Never publish a partial overwrite.
            self.discard(cache, req)
            self.pending.append((req, None))
            raise
        checkpoint.boundary = boundary
        self.pending.append((req, checkpoint))

    def ready(self):
        count = 0
        for _, checkpoint in self.pending:
            if checkpoint is not None and not checkpoint.event.query():
                break
            count += 1
        return count

    def reap(self, cache, count):
        for _ in range(count):
            req, checkpoint = self.pending.popleft()
            self.leases[req].busy = False
            self._release(req)
            if checkpoint is not None:
                checkpoint.event = None
                if checkpoint.discard:
                    cache.host_pool_group.get_pool(PoolName.MAMBA).free(checkpoint.slot)

    def discard(self, cache, req):
        checkpoint = self.host.pop(req, None)
        if checkpoint is not None:
            if checkpoint.event is None:
                cache.host_pool_group.get_pool(PoolName.MAMBA).free(checkpoint.slot)
            else:
                checkpoint.discard = True

    def drain(self, cache):
        for _, checkpoint in self.pending:
            if checkpoint is not None:
                checkpoint.event.synchronize()
        self.reap(cache, len(self.pending))

    def reset(self, cache):
        self.drain(cache)
        self.host.clear()
        for lease in self.leases.values():
            self.allocator.free(lease.slot)
        self.leases.clear()
