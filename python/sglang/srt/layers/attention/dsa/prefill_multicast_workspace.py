"""Single-stream symmetric storage for the prefill indexer's two multicasts."""

from __future__ import annotations

import logging
import socket
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from sglang.srt.runtime_context import ParallelContext

logger = logging.getLogger(__name__)

DCP_SIZE = 8
HEAD_DIM = 128
INDEX_TOPK = 2048
MAX_QUERY_TOKENS = 16384
MAX_KV_TOKENS = 524288
MAX_BATCH_SIZE = 32

# TP and DCP have identical rank order. One rendezvous suffices for both
# regions, which remain disjoint even at the maximum KV and query lengths.
_KEY_BYTES = MAX_KV_TOKENS * (HEAD_DIM + 4)
_TOPK_BYTES = MAX_QUERY_TOKENS * INDEX_TOPK * 20 // 8


def _index_bits(width: int) -> int:
    # Valid indices are in [0, width). Reserve the all-ones code for -1.
    if not 0 < width <= MAX_KV_TOKENS:
        raise ValueError(f"Invalid prefill index width: {width}")
    return next(bits for bits in (16, 17, 18, 20) if width < 1 << bits)


class PrefillMulticastWorkspace:
    """Borrow K and scales until the next gather. TopK is unpacked into caller storage."""

    def __init__(self, memory: torch.Tensor, handle, offset: int, kernels, dcp_group):
        self._memory = memory
        self._handle = handle
        self._multicast_ptr = handle.multicast_ptr + offset
        self._kernels = kernels
        self._dcp_group = dcp_group
        self._stream = torch.cuda.current_stream(memory.device).cuda_stream
        self._packed = memory[_KEY_BYTES:].view(torch.int32)

    def gather_pages(
        self,
        cache: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        width: int,
        max_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._gather(
            self._kernels.multicast_pages, cache, table, lengths, width, max_len
        )

    def gather_keys(
        self,
        keys: torch.Tensor,
        scales: torch.Tensor,
        lengths: torch.Tensor,
        width: int,
        max_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._gather(
            self._kernels.multicast_keys, keys, scales, lengths, width, max_len
        )

    def _gather(self, kernel, data, metadata, lengths, width, max_len):
        if not (
            0 < max_len <= width <= MAX_KV_TOKENS
            and 0 < len(lengths) <= MAX_BATCH_SIZE
            and data.device == self._memory.device
        ):
            raise ValueError("Invalid prefill multicast key layout")
        # The first barrier protects peer reads from the previous call. The
        # second makes every rank's writes visible before scoring starts.
        self._handle.barrier()
        kernel(
            data,
            metadata,
            lengths,
            self._multicast_ptr,
            width,
            self._handle.rank,
            max_len,
        )
        self._handle.barrier()
        end = width * HEAD_DIM
        keys = self._memory[:end].view(width, HEAD_DIM)
        scales = self._memory[end : end + width * 4].view(width, 4)
        return keys, scales

    def collect_topk(
        self, indices: torch.Tensor, start: int, output: torch.Tensor, width: int
    ) -> None:
        rows = len(output)
        if not (
            0 <= start < start + len(indices) <= rows <= MAX_QUERY_TOKENS
            and indices.device == output.device == self._memory.device
        ):
            raise ValueError("Invalid prefill multicast TopK range")
        bits = _index_bits(width)
        packed = self._packed[: rows * INDEX_TOPK * bits // 32]
        self._handle.barrier()
        self._kernels.multicast_topk(
            indices, self._multicast_ptr + _KEY_BYTES, start, rows, bits
        )
        self._handle.barrier()
        self._kernels.unpack_topk(packed, output, bits)


def _reserve(device: torch.device):
    import torch.distributed._symmetric_memory as symm_mem

    from sglang.kernels.ops.attention.dsa import prefill_multicast

    prefill_multicast.get_module()
    with torch.inference_mode(False), torch.no_grad():
        memory = symm_mem.empty(
            (_KEY_BYTES + _TOPK_BYTES,), device=device, dtype=torch.uint8
        )
    return memory, symm_mem, prefill_multicast


def _create_workspace(
    parallel: ParallelContext, device: torch.device
) -> PrefillMulticastWorkspace | None:
    tp, dcp = parallel.attn_tp_group, parallel.dcp_group
    ranks = tuple(tp.ranks)
    valid = (
        tp.world_size == dcp.world_size == DCP_SIZE
        and tp.rank_in_group == dcp.rank_in_group == parallel.attn_dcp_rank
        and parallel.dcp_rank == tp.rank_in_group
        and tuple(dcp.ranks) == ranks
        and tuple(dist.get_process_group_ranks(tp.cpu_group)) == ranks
        and tuple(dist.get_process_group_ranks(dcp.cpu_group)) == ranks
    )
    topology = (socket.gethostname(), ranks) if valid else None
    peers = tp.all_gather_object(topology)
    if topology is None or any(peer != topology for peer in peers):
        logger.warning("DSA multicast needs matching TP and DCP ranks on one host")
        return None

    # No rank may enter the collective rendezvous if a peer failed to build
    # the extension or allocate memory. Cache the group's decision once.
    try:
        reservation = _reserve(device)
    except Exception as exc:
        logger.warning(
            "DSA multicast setup failed on rank %d: %s", tp.rank_in_group, exc
        )
        reservation = None
    if not all(tp.all_gather_object(reservation is not None)):
        return None
    assert reservation is not None
    memory, symm_mem, kernels = reservation
    # Rendezvous is itself a collective. Let communication failures propagate
    # rather than attempting a different collective on just one rank.
    handle = symm_mem.rendezvous(memory, tp.cpu_group.group_name)
    # A pooled allocation can start inside a larger multicast mapping.
    # Every writer must address the same offset on all peers.
    offset = None
    if handle is not None and handle.multicast_ptr and handle.rank == tp.rank_in_group:
        start = memory.data_ptr() - handle.buffer_ptrs[handle.rank]
        if 0 <= start <= handle.buffer_size - memory.nbytes and start % 16 == 0:
            offset = start
    offsets = tp.all_gather_object(offset)
    if offset is None or any(peer != offset for peer in offsets):
        logger.warning("DSA multicast unavailable on this TP group")
        return None
    return PrefillMulticastWorkspace(memory, handle, offset, kernels, dcp.cpu_group)


def get_workspace(
    parallel: ParallelContext, device: torch.device
) -> PrefillMulticastWorkspace | None:
    """Called collectively by all attention TP ranks outside graph capture."""
    if torch.cuda.is_current_stream_capturing():
        return None
    tp = parallel.attn_tp_group
    if not hasattr(tp, "_prefill_multicast_workspace"):
        tp._prefill_multicast_workspace = _create_workspace(parallel, device)
    workspace = tp._prefill_multicast_workspace
    if workspace is not None and (
        workspace._dcp_group is not parallel.dcp_group.cpu_group
        or workspace._memory.device != device
        or workspace._stream != torch.cuda.current_stream(device).cuda_stream
    ):
        raise RuntimeError("DSA multicast requires one stream and stable TP/DCP groups")
    return workspace
