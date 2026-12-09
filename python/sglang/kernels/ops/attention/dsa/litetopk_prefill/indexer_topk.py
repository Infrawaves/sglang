"""Prefill DSA indexer top-k: the fp8 candidate indexer paired with the fp32 top-k of its slab.

It returns the same indices as the dense path's ragged top-k transform
(``dsv4.topk.topk_transform_ragged_v2``) for the same rows, so a caller can switch between them.
"""

from __future__ import annotations

from typing import Optional

import torch

from .fp8_indexer import fp8_indexer_candidates
from .topk_candidates import topk_candidates


def fp8_indexer_topk(
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    kv_fp8: torch.Tensor,
    kv_scale: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    topk: int,
    *,
    out_offsets: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Top-``topk`` keys of every row for the fp8 indexer (operands as in
    :func:`fp8_indexer_candidates`): ``out[r]`` holds ``j - ks[r] + out_offsets[r]`` for the
    ``topk`` highest-scoring keys ``j`` in ``[ks[r], ke[r])``, unordered, ``-1`` past
    ``min(topk, ke[r] - ks[r])``. ``out`` is int32 ``[rows, topk]``, ``topk`` in {512, 1024, 2048}.
    """
    if out is None:
        out = torch.empty(
            (q_fp8.shape[0], topk), dtype=torch.int32, device=q_fp8.device
        )
    if q_fp8.shape[0] == 0:  # e.g. a dummy run: nothing to launch
        return out
    cands = fp8_indexer_candidates(q_fp8, weights, kv_fp8, kv_scale, ks, ke, topk)
    topk_candidates(
        cands.scores,
        cands.indices,
        cands.counts,
        cands.thresholds,
        out,
        out_offsets=out_offsets,
    )
    return out
