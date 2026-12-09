"""Top-k over the candidate slabs of the prefill DSA indexer (SM100).

One CTA per row selects the ``k`` largest of at most 12288 candidates (all
``>= thr[row]``) and writes their key indices, unordered, ``-1`` past
``min(k, count[row])``; which copies of the k-th value are taken is
unspecified, and a rank-k bin wider than 256 elements (rare) leaves the
part of the quota beyond them at ``-1``. Kernel source:
``kernels/jit/csrc/dsa/litetopk_prefill/topk_candidates_fp32.cuh``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

TOPK_CANDIDATES_CAP = 12288
SUPPORTED_TOPK = (512, 1024, 2048)


@cache_once
def _jit_topk_candidates_module(topk: int) -> Module:
    if topk not in SUPPORTED_TOPK:
        raise RuntimeError(f"topk must be one of {SUPPORTED_TOPK}, got {topk}")
    args = make_cpp_args(topk)
    return load_jit(
        "dsa_prefill_topk_candidates_fp32",
        *args,
        cuda_files=["dsa/litetopk_prefill/topk_candidates_fp32.cuh"],
        cuda_wrappers=[("run", f"TopKCandidatesFP32Kernel<{args}>::run")],
    )


def topk_candidates(
    scores: torch.Tensor,
    indices: torch.Tensor,
    count: torch.Tensor,
    thr: torch.Tensor,
    out: torch.Tensor,
    *,
    out_offsets: Optional[torch.Tensor] = None,
) -> None:
    """``scores`` fp32 ``[rows, cap]`` and ``indices`` int32
    ``[rows, cap]`` (only the first ``min(count[row], cap)`` entries are read: an overflowing row is clipped), ``thr``
    fp32 ``[rows]`` (a per-row threshold <= every candidate, ``-inf`` keeps
    every key), ``out`` int32 ``[rows, k]``, ``k`` in {512, 1024, 2048};
    ``out_offsets[row]`` is added to every emitted index."""
    if scores.dtype != torch.float32:
        raise RuntimeError(f"scores must be fp32, got {scores.dtype}")
    module = _jit_topk_candidates_module(out.shape[1])
    module.run(scores, indices, count, thr, out_offsets, out)
