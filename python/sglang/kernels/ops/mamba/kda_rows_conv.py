"""Depthwise causal conv of the KDA prefill fast path over rows in any order.

Same arithmetic as ``causal_conv1d_fn`` at width 4 without bias, but sequence row
``t`` is read from ``x[row_index[t]]``. The input projection can then run on the
rows in the order the CP gather delivers them, and the conv is the one place that
puts them into sequence order. A program loads its rows before it computes, so the
loads overlap instead of waiting for each other.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.mamba.causal_conv1d_triton import (
    CAUSAL_CONV1D_FWD_BLOCK_M,
    PAD_SLOT_ID,
)

_WIDTH = 4


@triton.jit
def _row(x, row_index, t, last, stride_x, feats, mask):
    """x[row_index[t]], or an unused load of row ``last`` past the block's end."""
    slot = tl.load(row_index + tl.minimum(t, last)).to(tl.int64)
    return tl.load(x + slot * stride_x + feats, mask=mask, other=0.0)


@triton.jit
def _out(o, x0, x1, x2, x3, w0, w1, w2, w3, mask):
    acc = tl.zeros_like(w0).to(tl.float32)
    acc += x0 * w0
    acc += x1 * w1
    acc += x2 * w2
    acc += x3 * w3
    acc = acc / (1 + tl.exp(-acc))
    tl.store(o, acc, mask=mask)


@triton.jit
def _rows_conv_kernel(
    x,  # [slots, dim]
    row_index,  # [tokens] sequence row -> slot
    w,  # [dim, 4]
    conv_pool,  # [cache slots, 3, dim]
    cache_indices,  # [rows]
    has_initial_state,  # [rows] bool
    cu_seqlens,  # [rows + 1] int32
    block_table,  # [blocks, 2] int32 (row, block); PAD_SLOT_ID pads
    o,  # [dim / PLANE, tokens, PLANE]
    tokens,
    stride_x,
    stride_pool_slot,
    stride_pool_row,
    dim: tl.constexpr,
    PLANE: tl.constexpr,
    PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    p = tl.program_id(0)
    seq = tl.load(block_table + 2 * p)
    if seq == PAD:
        return
    slot = tl.load(cache_indices + seq).to(tl.int64)
    if slot == PAD:
        return
    block = tl.load(block_table + 2 * p + 1)
    begin = tl.load(cu_seqlens + seq)
    end = tl.load(cu_seqlens + seq + 1)
    start = begin + block * BLOCK_M
    n = tl.minimum(end - start, BLOCK_M)
    if n <= 0:
        return
    last = start + n - 1

    feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = feats < dim
    w0 = tl.load(w + feats * 4, mask=mask, other=0.0)
    w1 = tl.load(w + feats * 4 + 1, mask=mask, other=0.0)
    w2 = tl.load(w + feats * 4 + 2, mask=mask, other=0.0)
    w3 = tl.load(w + feats * 4 + 3, mask=mask, other=0.0)

    r0 = _row(x, row_index, start, last, stride_x, feats, mask)
    r1 = _row(x, row_index, start + 1, last, stride_x, feats, mask)
    r2 = _row(x, row_index, start + 2, last, stride_x, feats, mask)
    r3 = _row(x, row_index, start + 3, last, stride_x, feats, mask)
    r4 = _row(x, row_index, start + 4, last, stride_x, feats, mask)
    r5 = _row(x, row_index, start + 5, last, stride_x, feats, mask)
    r6 = _row(x, row_index, start + 6, last, stride_x, feats, mask)
    r7 = _row(x, row_index, start + 7, last, stride_x, feats, mask)

    pool = conv_pool + slot * stride_pool_slot + feats
    if block == 0:
        if tl.load(has_initial_state + seq).to(tl.int1):
            ty = x.dtype.element_ty
            p0 = tl.load(pool, mask=mask, other=0.0).to(ty)
            p1 = tl.load(pool + stride_pool_row, mask=mask, other=0.0).to(ty)
            p2 = tl.load(pool + 2 * stride_pool_row, mask=mask, other=0.0).to(ty)
        else:
            p0 = tl.zeros((BLOCK_N,), dtype=x.dtype.element_ty)
            p1 = tl.zeros((BLOCK_N,), dtype=x.dtype.element_ty)
            p2 = tl.zeros((BLOCK_N,), dtype=x.dtype.element_ty)
        # The sequence's last three inputs, counting the previous window.
        seqlen = end - begin
        if seqlen >= 3:
            s0 = _row(x, row_index, end - 3, end - 1, stride_x, feats, mask)
            s1 = _row(x, row_index, end - 2, end - 1, stride_x, feats, mask)
            s2 = _row(x, row_index, end - 1, end - 1, stride_x, feats, mask)
        elif seqlen == 2:
            s0 = p2
            s1 = r0
            s2 = r1
        else:
            s0 = p1
            s1 = p2
            s2 = r0
        tl.store(pool, s0, mask=mask)
        tl.store(pool + stride_pool_row, s1, mask=mask)
        tl.store(pool + 2 * stride_pool_row, s2, mask=mask)
    else:
        p0 = _row(x, row_index, start - 3, last, stride_x, feats, mask)
        p1 = _row(x, row_index, start - 2, last, stride_x, feats, mask)
        p2 = _row(x, row_index, start - 1, last, stride_x, feats, mask)

    plane = (feats // PLANE).to(tl.int64) * tokens * PLANE + feats % PLANE
    out = o + start.to(tl.int64) * PLANE + plane
    _out(out, p0, p1, p2, r0, w0, w1, w2, w3, mask)
    _out(out + PLANE, p1, p2, r0, r1, w0, w1, w2, w3, mask & (n > 1))
    _out(out + 2 * PLANE, p2, r0, r1, r2, w0, w1, w2, w3, mask & (n > 2))
    _out(out + 3 * PLANE, r0, r1, r2, r3, w0, w1, w2, w3, mask & (n > 3))
    _out(out + 4 * PLANE, r1, r2, r3, r4, w0, w1, w2, w3, mask & (n > 4))
    _out(out + 5 * PLANE, r2, r3, r4, r5, w0, w1, w2, w3, mask & (n > 5))
    _out(out + 6 * PLANE, r3, r4, r5, r6, w0, w1, w2, w3, mask & (n > 6))
    _out(out + 7 * PLANE, r4, r5, r6, r7, w0, w1, w2, w3, mask & (n > 7))


def kda_rows_conv(
    *,
    x: torch.Tensor,
    row_index: torch.Tensor,
    weight: torch.Tensor,
    conv_pool: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    block_table: torch.Tensor,
    plane: int,
    block_n: int = 256,
) -> torch.Tensor:
    """SiLU(conv(x[row_index])) as [dim / plane, tokens, plane]; updates conv_pool.
    Rows past the batch's tokens are left unwritten."""
    dim, tokens = x.shape[1], row_index.shape[0]
    assert weight.shape == (dim, _WIDTH) and weight.stride(1) == 1
    assert conv_pool.shape[1:] == (_WIDTH - 1, dim) and conv_pool.stride(-1) == 1
    assert x.stride(1) == 1
    assert dim % plane == 0 and CAUSAL_CONV1D_FWD_BLOCK_M == 8
    out = x.new_empty((dim // plane, tokens, plane))
    _rows_conv_kernel[(block_table.shape[0], triton.cdiv(dim, block_n))](
        x,
        row_index,
        weight,
        conv_pool,
        cache_indices,
        has_initial_state,
        cu_seqlens,
        block_table,
        out,
        tokens,
        x.stride(0),
        conv_pool.stride(0),
        conv_pool.stride(1),
        dim=dim,
        PLANE=plane,
        PAD=PAD_SLOT_ID,
        BLOCK_M=CAUSAL_CONV1D_FWD_BLOCK_M,
        BLOCK_N=block_n,
    )
    return out


@triton.jit
def _zero_rows_after_kernel(
    o,  # [planes, tokens, PLANE]
    num_logical_tokens,  # [1]
    tokens,
    PLANE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.load(num_logical_tokens) + tl.program_id(1)
    if row >= tokens:
        return
    feats = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    base = (tl.program_id(0) * tokens + row).to(tl.int64) * PLANE
    zeros = tl.zeros((BLOCK,), dtype=o.dtype.element_ty)
    tl.store(o + base + feats, zeros, mask=feats < PLANE)


def zero_rows_after(
    planes: torch.Tensor, num_logical_tokens: torch.Tensor, rows: int
) -> None:
    """Zero the first ``rows`` rows past the batch's tokens in each [tokens, dim]
    plane. The launch grid does not depend on the batch."""
    count, tokens, dim = planes.shape
    assert planes.is_contiguous()
    block = 256
    _zero_rows_after_kernel[(count, rows, triton.cdiv(dim, block))](
        planes, num_logical_tokens, tokens, PLANE=dim, BLOCK=block
    )
