"""Copy-engine pulls from static peer pools into one reusable layer buffer."""

from __future__ import annotations

import ctypes
import logging
from typing import List, Optional

import msgspec
import torch

from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

logger = logging.getLogger(__name__)

# cudaMemcpyDefault: the direction comes from the UVA pointers.
_CUDA_MEMCPY_DEFAULT = 4
# cudaStreamCaptureStatusNone.
_CUDA_STREAM_CAPTURE_STATUS_NONE = 0


class CopyOp(msgspec.Struct, frozen=True):
    """One 1D contiguous pull copy; all offsets / count are elements."""

    dst: str
    dst_offset: int
    src_rank: int
    src_offset: int
    count: int


class WeightCopyStream:
    """One independent stream and copy graph per slot sequence.

    The caller keeps the pools and staging tensors alive. Each prefetch must
    follow all readers of the previous slot on the current stream.
    """

    def __init__(
        self,
        *,
        staging: dict[str, torch.Tensor],
        pool_ptrs: list[int],
        elem: int,
        plans: list[list[CopyOp]],
    ) -> None:
        self._lib = CudaRTLibrary()
        self._copy_stream = torch.cuda.Stream()
        # Prebuilt cudaMemcpyAsync arguments per slot. Every pointer and the
        # stream are fixed for the process lifetime, so CUDA graphs can bake them.
        stream_handle = self._copy_stream.cuda_stream
        self._plans = [
            [
                (
                    staging[op.dst].data_ptr() + op.dst_offset * elem,
                    pool_ptrs[op.src_rank] + op.src_offset * elem,
                    op.count * elem,
                    _CUDA_MEMCPY_DEFAULT,
                    stream_handle,
                )
                for op in plan
            ]
            for plan in plans
        ]
        # Called raw: the wrapper's per-launch Python cost lands on the MLA
        # layers, where eager prefill is CPU launch-bound.
        self._memcpy_1d = self._lib.funcs["cudaMemcpyAsync"]
        self._stream_is_capturing = self._lib.funcs["cudaStreamIsCapturing"]
        self._capture_status = ctypes.c_int()
        self._capture_status_ref = ctypes.byref(self._capture_status)
        # Eager prefetch forks / joins the copy stream with these reused events.
        self._fork_event = torch.cuda.Event()
        self._ready_event = torch.cuda.Event()
        # Slot whose copy is queued on the copy stream and not yet acquired,
        # and whether it was queued by graph replay (joined via _ready_event).
        self._pending_slot: Optional[int] = None
        self._pending_replayed = False
        self._slot_graphs = self._capture_slot_graphs()

    @property
    def has_graphs(self) -> bool:
        return self._slot_graphs is not None

    def prefetch(self, slot: Optional[int]) -> None:
        """Queue the copy of ``slot`` after all work on the current stream, which
        must already have joined every reader of the staging weights."""
        if slot is None or slot == self._pending_slot:
            return
        current = torch.cuda.current_stream()
        if self._slot_graphs is None or self._is_capturing(current):
            # An enclosing capture (breakable prefill / decode graph) records
            # these launches itself; wait_stream keeps its fork tracking.
            self._copy_stream.wait_stream(current)
            self._launch_raw(self._plans[slot])
            self._pending_replayed = False
        else:
            self._fork_event.record(current)
            self._copy_stream.wait_event(self._fork_event)
            with torch.cuda.stream(self._copy_stream):
                self._slot_graphs[slot].replay()
            self._ready_event.record(self._copy_stream)
            self._pending_replayed = True
        self._pending_slot = slot

    def acquire(self, slot: int) -> None:
        """Make the current stream wait until ``slot`` is staged. The join is
        on the current stream so a breakable-CUDA-graph segment boundary
        between prefetch and acquire is covered by the segment-end join.
        prefetch and acquire of a slot run under the same capture state."""
        self.prefetch(slot)
        current = torch.cuda.current_stream()
        if self._pending_replayed:
            current.wait_event(self._ready_event)
        else:
            current.wait_stream(self._copy_stream)
        self._pending_slot = None
        self._pending_replayed = False

    def _launch_raw(self, plan) -> None:
        memcpy_1d = self._memcpy_1d
        for args in plan:
            err = memcpy_1d(*args)
            if err:
                self._lib.CUDART_CHECK(err)

    def _is_capturing(self, stream: torch.cuda.Stream) -> bool:
        # cudaStreamIsCapturing is capture-safe even under the "global" mode;
        # torch.cuda.is_current_stream_capturing() is unreliable inside a
        # breakable capture (see breakable_cuda_graph._is_stream_capturing).
        err = self._stream_is_capturing(stream.cuda_stream, self._capture_status_ref)
        if err:
            self._lib.CUDART_CHECK(err)
        return self._capture_status.value != _CUDA_STREAM_CAPTURE_STATUS_NONE

    def _capture_slot_graphs(self) -> Optional[List[torch.cuda.CUDAGraph]]:
        """One CUDA graph per slot holding its copies, so an eager prefetch is
        one launch instead of one per copy. None (raw launches) if the driver
        cannot capture the peer memcpys."""
        graphs = []
        torch.cuda.synchronize()
        try:
            with torch.cuda.stream(self._copy_stream):
                for plan in self._plans:
                    graph = torch.cuda.CUDAGraph()
                    # thread_local: other threads' CUDA calls cannot void it.
                    graph.capture_begin(capture_error_mode="thread_local")
                    try:
                        self._launch_raw(plan)
                    finally:
                        graph.capture_end()
                    graphs.append(graph)
        except Exception as exc:
            if self._is_capturing(self._copy_stream):
                raise RuntimeError(
                    "Weight-stream graph capture left the copy stream capturing"
                ) from exc
            logger.warning(
                "K3 weight streaming: cannot capture the per-layer "
                "copies as CUDA graphs (%r); launching them one by one.",
                exc,
            )
            return None
        torch.cuda.synchronize()
        return graphs
