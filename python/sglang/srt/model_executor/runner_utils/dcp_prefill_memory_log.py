"""Opt-in allocator log around eager sharded DSA DCP prefill forwards."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.dcp.layout import dsa_shards_index_k
from sglang.srt.layers.logits_processor import get_in_autotune_dummy_run
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)

_MIB = 1 << 20


class AllocatorSample(msgspec.Struct, frozen=True):
    reserved: int
    allocated: int
    active: int
    inactive_split: int
    lifetime_peak_allocated: int
    alloc_retries: int


def _read_allocator_sample(device_index: int) -> AllocatorSample:
    # Host-side caching-allocator bookkeeping: no device sync or D2H read.
    stats = torch.cuda.memory.memory_stats_as_nested_dict(device=device_index)
    return AllocatorSample(
        reserved=stats["reserved_bytes"]["all"]["current"],
        allocated=stats["allocated_bytes"]["all"]["current"],
        active=stats["active_bytes"]["all"]["current"],
        inactive_split=stats["inactive_split_bytes"]["all"]["current"],
        lifetime_peak_allocated=stats["allocated_bytes"]["all"]["peak"],
        alloc_retries=stats["num_alloc_retries"],
    )


def _mib(num_bytes: int) -> float:
    return num_bytes / _MIB


class DcpPrefillMemoryLog:
    """Logs this rank's reserved growth across eager EXTEND planning and forward.

    The window starts after input loading and includes every allocation the
    process makes during planning and model forward. Reserved is
    compared to a watermark, the reserved bytes at the last event or the
    lowest observed since, so a single large step is never suppressed and
    events are bounded by total reserved growth divided by the threshold.
    """

    def __init__(
        self,
        *,
        threshold_bytes: int,
        device_index: int,
        dcp_rank: int,
        dcp_size: int,
        dsa_prefill: Optional[str] = None,
    ) -> None:
        self._threshold_bytes = threshold_bytes
        self._device_index = device_index
        self._dcp_rank = dcp_rank
        self._dcp_size = dcp_size
        self._dsa_prefill = dsa_prefill
        self._watermark: Optional[int] = None
        self._windows_since_watermark = 0
        self._window_growth_since_watermark = 0

    @classmethod
    def maybe_create(
        cls,
        *,
        device: str,
        device_index: int,
        is_draft_worker: bool,
        dsa_prefill: Optional[str] = None,
    ) -> Optional[DcpPrefillMemoryLog]:
        threshold_mib = envs.SGLANG_LOG_DCP_PREFILL_RESERVED_GROWTH_MIB.get()
        if (
            threshold_mib <= 0
            or is_draft_worker
            or torch.device(device).type != "cuda"
            or not dsa_shards_index_k()
        ):
            return None
        parallel = get_parallel()
        return cls(
            threshold_bytes=threshold_mib * _MIB,
            device_index=device_index,
            dcp_rank=parallel.attn_dcp_rank,
            dcp_size=parallel.attn_dcp_size,
            dsa_prefill=dsa_prefill,
        )

    def begin(
        self, *, forward_batch: ForwardBatch, cp_active: bool
    ) -> Optional[AllocatorSample]:
        # Exactly EXTEND: decode, target verify and draft extend skip the gather.
        if (
            forward_batch.forward_mode != ForwardMode.EXTEND
            or cp_active
            or get_in_autotune_dummy_run()
        ):
            return None
        return _read_allocator_sample(self._device_index)

    def end(
        self,
        *,
        before: AllocatorSample,
        forward_batch: ForwardBatch,
        backend_name: str,
    ) -> None:
        after = _read_allocator_sample(self._device_index)
        low = min(before.reserved, after.reserved)
        if self._watermark is None or low < self._watermark:
            # A release (e.g. empty_cache) restarts accumulation from the new low.
            self._watermark = low
            self._windows_since_watermark = 0
            self._window_growth_since_watermark = 0
        window_growth = after.reserved - before.reserved
        self._windows_since_watermark += 1
        self._window_growth_since_watermark += window_growth
        growth = after.reserved - self._watermark
        if growth < self._threshold_bytes:
            return

        kind = "window" if window_growth >= self._threshold_bytes else "accumulated"
        seq_lens_cpu = forward_batch.seq_lens_cpu
        max_seq_len = int(seq_lens_cpu.max()) if seq_lens_cpu is not None else -1
        logger.info(
            "DCP prefill reserved growth (%s) on dcp_rank %d/%d cuda:%d, "
            "window=eager EXTEND planning and model forward, backend=%s, dsa_prefill=%s: "
            "reserved %.1f -> %.1f MiB (%+.1f), allocated %.1f -> %.1f MiB, "
            "active %.1f -> %.1f MiB, inactive_split %.1f -> %.1f MiB, "
            "lifetime peak allocated %.1f -> %.1f MiB, alloc retries %+d; "
            "%+.1f MiB over watermark across %d windows (%+.1f MiB inside them); "
            "batch_size=%d context_rows=%d extend_rows=%s max_seq_len=%d",
            kind,
            self._dcp_rank,
            self._dcp_size,
            self._device_index,
            backend_name,
            self._dsa_prefill,
            _mib(before.reserved),
            _mib(after.reserved),
            _mib(window_growth),
            _mib(before.allocated),
            _mib(after.allocated),
            _mib(before.active),
            _mib(after.active),
            _mib(before.inactive_split),
            _mib(after.inactive_split),
            _mib(before.lifetime_peak_allocated),
            _mib(after.lifetime_peak_allocated),
            after.alloc_retries - before.alloc_retries,
            _mib(growth),
            self._windows_since_watermark,
            _mib(self._window_growth_since_watermark),
            forward_batch.batch_size,
            forward_batch.seq_lens_sum,
            forward_batch.extend_num_tokens,
            max_seq_len,
        )
        self._watermark = after.reserved
        self._windows_since_watermark = 0
        self._window_growth_since_watermark = 0
