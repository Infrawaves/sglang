"""NVLink multicast for the DSA prefill indexer.

The caller owns the symmetric buffers and brackets each multicast with
barriers on the current stream. All ranks must use the same packed layout.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def get_module() -> Module:
    """Build all entry points before the first collective."""
    return load_jit(
        "dsa_prefill_multicast",
        cuda_files=["dsa/prefill_multicast.cuh"],
        cuda_wrappers=[
            (name, f"dsa_prefill_multicast::{name}")
            for name in (
                "multicast_pages",
                "multicast_keys",
                "multicast_topk",
                "unpack_topk",
                "fill_visible",
            )
        ],
    )


def multicast_pages(
    cache: torch.Tensor,
    table: torch.Tensor,
    lengths: torch.Tensor,
    multicast_ptr: int,
    width: int,
    rank: int,
    max_len: int,
) -> None:
    """Read paged index keys directly into [width, 128] bytes plus FP32 scales."""
    get_module().multicast_pages(
        cache, table, lengths, multicast_ptr, width, rank, max_len
    )


def multicast_keys(
    keys: torch.Tensor,
    scales: torch.Tensor,
    lengths: torch.Tensor,
    multicast_ptr: int,
    width: int,
    rank: int,
    max_len: int,
) -> None:
    """Scatter compact local keys and scales into the same request-major layout."""
    get_module().multicast_keys(
        keys, scales, lengths, multicast_ptr, width, rank, max_len
    )


def multicast_topk(
    indices: torch.Tensor,
    multicast_ptr: int,
    start: int,
    rows: int,
    bits: int,
) -> None:
    """Sort and pack this rank's rows starting at global row index start."""
    get_module().multicast_topk(indices, multicast_ptr, start, rows, bits)


def unpack_topk(packed: torch.Tensor, output: torch.Tensor, bits: int) -> None:
    """Restore the local copy of the packed rows, including -1 padding."""
    get_module().unpack_topk(packed.view(torch.uint8).view(-1), output, bits)


def fill_visible(
    lengths: torch.Tensor, offsets: torch.Tensor, output: torch.Tensor
) -> None:
    """Write all visible indices, leaving any padded output rows unchanged."""
    get_module().fill_visible(lengths, offsets, output)
