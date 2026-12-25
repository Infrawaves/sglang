"""Gather only the rows a prefill still reads after its last layer.

Position-sharded CP ends a prefill by gathering every row of the final and the
auxiliary hidden states. Without input logprobs only two readers follow: the last
row of each request makes the logits, and a DFlash draft with a KV ring keeps the
last ``ring.span`` positions of each request and sends the rest to a sink row.
"""

from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.cp.interleave import writes_owned_kv_only
from sglang.srt.layers.dp_attention import attn_cp_all_gather_into_tensor
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.common import is_pin_memory_available


class TailRows(NamedTuple):
    # Kept rows in sequence order.
    rows: np.ndarray
    # This rank's kept rows, as rows of its shard.
    local: np.ndarray
    # Position of each kept row in the gathered [size * stride] rows.
    gathered: np.ndarray
    # Rows every rank sends.
    stride: int


def plan_tail_rows(
    prefix_lens: Sequence[int],
    extend_lens: Sequence[int],
    *,
    span: int,
    rank: int,
    size: int,
) -> TailRows:
    """The last ``span`` positions of each request, position p on rank p % size."""
    ranks = np.arange(size)
    shard_base = np.zeros(size, dtype=np.int64)
    kept_base = np.zeros(size, dtype=np.int64)
    offset = 0
    rows, owners, shard_slots, kept_slots = [], [], [], []
    for prefix, extend in zip(prefix_lens, extend_lens):
        # Each rank's first token of this request, and its count before `start`.
        first = (ranks - prefix) % size
        start = max(0, extend - span)
        skipped = np.maximum(0, -((first - start) // size))
        tokens = np.arange(start, extend)
        owner = (prefix + tokens) % size
        nth = (tokens - first[owner]) // size
        rows.append(offset + tokens)
        owners.append(owner)
        shard_slots.append(shard_base[owner] + nth)
        kept_slots.append(kept_base[owner] + nth - skipped[owner])
        owned = np.maximum(0, -((first - extend) // size))
        shard_base += owned
        kept_base += owned - skipped
        offset += extend
    owner = np.concatenate(owners)
    stride = int(kept_base.max())
    return TailRows(
        rows=np.concatenate(rows),
        local=np.concatenate(shard_slots)[owner == rank],
        gathered=owner * stride + np.concatenate(kept_slots),
        stride=stride,
    )


def _tail_span(forward_batch, logits_processor) -> Optional[int]:
    if (
        not envs.SGLANG_DFLASH_PREFILL_TAIL_GATHER.get()
        or forward_batch.return_logprob
        or logits_processor.keep_last_hidden_states
        or not writes_owned_kv_only(forward_batch)
    ):
        return None
    from sglang.srt.speculative.dflash_draft_ring import get_draft_kv_ring

    ring = get_draft_kv_ring()
    return ring.span if ring is not None and ring.tail_only else None


def cp_gather_tail(
    tensors: List[torch.Tensor],
    forward_batch,
    logits_processor,
    *,
    extend_lens: Sequence[int],
) -> Optional[Tuple[List[torch.Tensor], torch.Tensor]]:
    """Full-length sequence-ordered tensors with only the kept rows filled, and
    the kept rows. None when a reader needs every row, or nearly all are kept."""
    span = _tail_span(forward_batch, logits_processor)
    if span is None:
        return None
    metadata = forward_batch.attn_cp_metadata
    extend_lens = [int(n) for n in extend_lens]
    total = sum(extend_lens)
    if 2 * sum(min(n, span) for n in extend_lens) > total:
        return None
    parallel = get_parallel()
    size = parallel.attn_cp_size
    plan = plan_tail_rows(
        metadata.prefix_lens_cpu,
        extend_lens,
        span=span,
        rank=parallel.attn_cp_rank,
        size=size,
    )
    device = tensors[0].device
    host = torch.from_numpy(np.concatenate([plan.rows, plan.local, plan.gathered]))
    if is_pin_memory_available(device):
        host = host.pin_memory()
    rows, local, gathered = host.to(device, non_blocking=True).split(
        [len(plan.rows), len(plan.local), len(plan.gathered)]
    )
    outputs = []
    for x in tensors:
        block = x.new_zeros((plan.stride, *x.shape[1:]))
        torch.index_select(x, 0, local, out=block[: len(plan.local)])
        everyone = x.new_empty((size * plan.stride, *x.shape[1:]))
        attn_cp_all_gather_into_tensor(everyone, block)
        full = x.new_empty((total, *x.shape[1:]))
        full.index_copy_(0, rows, everyone.index_select(0, gathered))
        outputs.append(full)
    return outputs, rows
