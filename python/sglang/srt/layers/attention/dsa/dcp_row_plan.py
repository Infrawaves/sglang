"""Planned DCP prefill row gathers for DSA (KV and index-K).

Under token-interleaved DCP, position p of a request lives on rank p % W.
``all_gather_kv_cache_for_dcp`` pads each request to P = ceil(L / W) rows per
rank, all-gathers, then reorders and slices request by request. With the
request lengths fixed for a forward, both the pack and the unpack are fixed
index maps, so they are built once per forward and each layer runs one
``index_select`` / ``index_copy_`` on either side of the unchanged collective.
"""

from __future__ import annotations

from typing import Optional, Tuple

import msgspec
import torch

from sglang.srt.layers.dcp.layout import get_dcp_lens
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.common import async_h2d


class DcpRowPlan(msgspec.Struct, frozen=True):
    """Row maps of one forward's DCP prefill gathers.

    padded_rows and out_rows are the same on every rank; the pack maps are
    this rank's.
    """

    padded_rows: int  # rows every rank sends: sum of ceil(L / W)
    local_rows: int  # this rank's real rows
    out_rows: int  # rows of the position-ordered result: sum of L
    pack_dst: torch.Tensor  # [local_rows] int64: send row of each local row
    # [padded_rows] int64: KV cache row of each send row; pad rows read row 0.
    kv_pack_src: torch.Tensor
    unpack_idx: torch.Tensor  # [out_rows] int64: gathered row of each output row


def build_dcp_row_plan(
    *,
    seq_lens_cpu: torch.Tensor,
    local_kv_rows: torch.Tensor,
    dcp_size: int,
    dcp_rank: int,
    device: torch.device,
) -> DcpRowPlan:
    """Plan the gathers of requests with KV lengths ``seq_lens_cpu``.

    ``local_kv_rows`` holds this rank's KV cache rows, request after request in
    local position order (the rows ``all_gather_kv_cache_for_dcp`` packs).
    """
    lens = seq_lens_cpu.to(torch.int64)
    padded = (lens + dcp_size - 1) // dcp_size
    local = get_dcp_lens(lens, dcp_size, dcp_rank).to(torch.int64)
    padded_rows, local_rows, out_rows = (
        int(padded.sum()),
        int(local.sum()),
        int(lens.sum()),
    )
    assert local_kv_rows.shape[0] == local_rows, (
        f"DCP row plan: {local_kv_rows.shape[0]} local KV rows, expected {local_rows}"
    )
    padded_starts = torch.cumsum(padded, 0) - padded
    local_starts = torch.cumsum(local, 0) - local
    out_starts = torch.cumsum(lens, 0) - lens
    pack_shift, local_d, out_starts_d, lens_d, padded_starts_d = async_h2d(
        [
            (padded_starts - local_starts).tolist(),
            local.tolist(),
            out_starts.tolist(),
            lens.tolist(),
            padded_starts.tolist(),
        ],
        dtype=torch.int64,
        device=device,
    )
    # output_size keeps repeat_interleave from reading the totals back to host.
    pack_dst = torch.repeat_interleave(
        pack_shift, local_d, output_size=local_rows
    ) + torch.arange(local_rows, dtype=torch.int64, device=device)
    pos = torch.arange(
        out_rows, dtype=torch.int64, device=device
    ) - torch.repeat_interleave(out_starts_d, lens_d, output_size=out_rows)
    # Position j of request i comes from rank j % W, local row j // W.
    unpack_idx = (
        (pos % dcp_size) * padded_rows
        + torch.repeat_interleave(padded_starts_d, lens_d, output_size=out_rows)
        + pos // dcp_size
    )
    kv_pack_src = torch.zeros(padded_rows, dtype=torch.int64, device=device)
    kv_pack_src.index_copy_(0, pack_dst, local_kv_rows.to(torch.int64))
    return DcpRowPlan(
        padded_rows=padded_rows,
        local_rows=local_rows,
        out_rows=out_rows,
        pack_dst=pack_dst,
        kv_pack_src=kv_pack_src,
        unpack_idx=unpack_idx,
    )


def _word_dtype(*row_bytes: int) -> Optional[torch.dtype]:
    """Widest word that tiles every byte span, so the gathers copy words."""
    if all(n % 8 == 0 for n in row_bytes):
        return torch.int64
    if all(n % 4 == 0 for n in row_bytes):
        return torch.int32
    return None


def _as_words(rows: torch.Tensor, word: Optional[torch.dtype]) -> torch.Tensor:
    return rows if word is None else rows.view(word)


def _word_view_ok(rows: torch.Tensor, word: Optional[torch.dtype]) -> bool:
    """Whether the uint8 ``rows`` can be viewed as ``word`` (offset and row
    stride aligned to the word); a cache slice may not be."""
    if word is None:
        return True
    size = torch.iinfo(word).bits // 8
    return (
        rows.stride(-1) == 1
        and rows.storage_offset() % size == 0
        and all(stride % size == 0 for stride in rows.stride()[:-1])
    )


def _all_gather_rank_major(send: torch.Tensor) -> torch.Tensor:
    """[W * rows, width] uint8, rank after rank; the same collective (dtype,
    count) as all_gather_kv_cache_for_dcp, without its reorder."""
    parallel = get_parallel()
    gathered = send.new_empty((send.shape[0] * parallel.dcp_size, send.shape[1]))
    parallel.dcp_group.all_gather_into_tensor(gathered, send)
    return gathered


def dcp_kv_gather_buffers(
    rows: torch.Tensor, plan: DcpRowPlan, *, page_size: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The (send, gathered, out) memory of one dcp_gather_kv_rows_planned call,
    from the current stream's pool."""
    width, pad = rows.shape[1], -plan.out_rows % page_size
    return (
        rows.new_empty((plan.padded_rows, width)),
        rows.new_empty((plan.padded_rows * get_parallel().dcp_size, width)),
        rows.new_empty((plan.out_rows + pad, width)),
    )


def dcp_gather_kv_rows_planned(
    rows: torch.Tensor,
    plan: DcpRowPlan,
    *,
    page_size: int,
    buffers: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """``rows``: [cache rows, width] uint8 KV cache. Returns [out_rows + pad,
    width] uint8, request after request in position order, zero-padded to
    whole pages (the dcp_gather_kv_cache layout)."""
    width = rows.shape[1]
    if plan.padded_rows == 0:
        return rows.new_empty((0, width))
    word = _word_dtype(width)
    pack_word = word if _word_view_ok(rows, word) else None
    if buffers is None:
        buffers = dcp_kv_gather_buffers(rows, plan, page_size=page_size)
    send, gathered, out = buffers
    torch.index_select(
        _as_words(rows, pack_word),
        0,
        plan.kv_pack_src,
        out=_as_words(send, pack_word),
    )
    get_parallel().dcp_group.all_gather_into_tensor(gathered, send)
    torch.index_select(
        _as_words(gathered, word),
        0,
        plan.unpack_idx,
        out=_as_words(out[: plan.out_rows], word),
    )
    if out.shape[0] > plan.out_rows:
        out[plan.out_rows :].zero_()
    return out


def dcp_gather_index_k_planned(
    k_bytes: torch.Tensor, s_bytes: torch.Tensor, plan: DcpRowPlan
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``k_bytes``/``s_bytes``: this rank's [local_rows, *] uint8 index-K and
    scale rows. Returns both for every position, each a dense uint8 tensor."""
    assert k_bytes.shape[0] == plan.local_rows == s_bytes.shape[0], (
        f"DCP row plan: index-K has {k_bytes.shape[0]} rows, planned {plan.local_rows}"
    )
    kw, sw = k_bytes.shape[1], s_bytes.shape[1]
    if plan.padded_rows == 0:
        return k_bytes.new_empty((0, kw)), s_bytes.new_empty((0, sw))
    word = _word_dtype(kw, sw)
    pack_word = (
        word if _word_view_ok(k_bytes, word) and _word_view_ok(s_bytes, word) else None
    )
    send = k_bytes.new_empty((plan.padded_rows, kw + sw))
    send_words = _as_words(send, pack_word)
    pack_k_cols = kw // send_words.element_size()
    send_words[:, :pack_k_cols].index_copy_(
        0, plan.pack_dst, _as_words(k_bytes, pack_word)
    )
    send_words[:, pack_k_cols:].index_copy_(
        0, plan.pack_dst, _as_words(s_bytes, pack_word)
    )
    gathered = _all_gather_rank_major(send)
    words = _as_words(gathered, word)
    k_cols = kw // words.element_size()
    # index_select writes dense rows, so each part keeps its own row stride
    # (DeepGEMM's TMA needs a 16-byte-aligned stride for the K rows).
    k = words[:, :k_cols].index_select(0, plan.unpack_idx)
    s = words[:, k_cols:].index_select(0, plan.unpack_idx)
    return k.view(torch.uint8), s.view(torch.uint8)
