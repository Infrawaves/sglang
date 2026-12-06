"""Ascending order for DSA top-k indices; see ``jit/csrc/dsa/topk_order.cuh``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_topk_order_module() -> Module:
    return load_jit(
        "dsa_topk_order",
        cuda_files=["dsa/topk_order.cuh"],
        cuda_wrappers=[("topk_order", "DsaTopKOrderKernel::run")],
    )


def order_topk_indices(
    indices: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    row_to_batch: Optional[torch.Tensor] = None,
    page_size: int = 1,
) -> torch.Tensor:
    """Sort each row of ``indices`` ([rows, topk] int32, topk <= 2048, -1
    padded) ascending with -1 last, into ``out`` (``indices`` itself when
    omitted), and return ``out``.

    With ``page_table`` each sorted index ``p`` is written as
    ``page_table[b, p // page_size] * page_size + p % page_size``, where ``b =
    row_to_batch[row]``, or the row itself when ``row_to_batch`` is omitted.
    No host sync, so CUDA graphs can capture it.
    """
    if out is None:
        out = indices
    _jit_topk_order_module().topk_order(
        indices, out, page_table, row_to_batch, page_size
    )
    return out
