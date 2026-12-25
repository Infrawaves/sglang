"""Same-host multicast for the Kimi K3.1 prefill indexer.

The TP and DCP groups have identical rank order. All ranks reconstruct the
same ragged K, then score disjoint query intervals and multicast ordered TopK
rows. Only replicated metadata can decide whether to enter these collectives.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cache
from math import isqrt
from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.attention.dsa.head_gate import indexer_q_quant_head_gate
from sglang.kernels.ops.attention.dsa.topk_order import order_topk_indices
from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_v2
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import (
    BaseIndexerMetadata,
    DSAIndexerMetadata,
    RaggedPrefillLayout,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa.prefill_multicast_workspace import (
    DCP_SIZE,
    HEAD_DIM,
    INDEX_TOPK,
    MAX_BATCH_SIZE,
    MAX_KV_TOKENS,
    MAX_QUERY_TOKENS,
    PrefillMulticastWorkspace,
    get_workspace,
)
from sglang.srt.layers.attention.dsa.utils import resolve_fp8_mqa_logits_fn
from sglang.srt.layers.attention.mqa_logits_utils import (
    mqa_logits_row_bytes,
    mqa_logits_should_chunk,
)
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.dcp.layout import dsa_shards_index_k, get_dcp_lens
from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


def _query_bounds(lengths: list[int], extends: list[int]) -> list[int]:
    """Match the indexer's KV-cost split without materializing one cost per row."""
    cumulative = []
    total = 0
    for length, count in zip(lengths, extends):
        prefix = length - count
        total += count * (2 * prefix + count + 1) // 2
        cumulative.append(total)

    rows = sum(extends)
    bounds = [0]
    req = base = prior = 0
    for rank in range(1, DCP_SIZE):
        target = total * rank // DCP_SIZE
        while cumulative[req] <= target:
            prior = cumulative[req]
            base += extends[req]
            req += 1
        # The first t queries cost t * (2 * prefix + t + 1) / 2.
        # Round ties to the left as in searchsorted(..., right=True).
        a = 2 * (lengths[req] - extends[req]) + 1
        cut = base + (isqrt(a * a + 8 * (target - prior)) - a) // 2
        bounds.append(min(max(cut, bounds[-1] + 1), rows - DCP_SIZE + rank))
    return bounds + [rows]


def _get_layout(
    batch: ForwardBatch, metadata: BaseIndexerMetadata, rows: int, device: torch.device
) -> RaggedPrefillLayout | None:
    if (
        batch.forward_mode != ForwardMode.EXTEND
        or batch.attn_cp_metadata is not None
        or is_cp_active(batch)
        or not dsa_shards_index_k()
        or not 0 < rows <= MAX_QUERY_TOKENS
        or type(metadata) is not DSAIndexerMetadata
        or metadata.dcp_size != 1
        or metadata.topk_transform_method != TopkTransformMethod.RAGGED
        or metadata.force_unfused_topk
        or not metadata.topk_backend.should_use_topk_v2()
        or not envs.SGLANG_DSA_FUSE_TOPK.get()
        or not envs.SGLANG_ENABLE_DSA_CANONICAL_TOPK.get()
    ):
        return None

    attn = metadata.attn_metadata
    layout = attn.ragged_prefill_layout
    if (
        layout is None
        or layout.bounds is not attn.indexer_k_start_end
        or layout.offsets is not attn.topk_indices_offset
        or layout.visible is not attn.dsa_seqlens_expanded
        or layout.lengths is not attn.cache_seqlens_int32
        or attn.pooled_index_kpool != 1
        or attn.kpool_extend_plan is not None
        or attn.indexer_seq_lens is not batch.seq_lens
        or attn.indexer_seq_lens_cpu is not batch.seq_lens_cpu
        or attn.dsa_extend_seq_lens_list is not batch.extend_seq_lens_cpu
        or batch.seq_lens_cpu is None
        or batch.seq_lens_cpu.device.type != "cpu"
        or batch.seq_lens_cpu.shape != (batch.batch_size,)
        or batch.seq_lens.shape != layout.lengths.shape
        or layout.lengths.shape != (batch.batch_size,)
        or batch.seq_lens.dtype not in (torch.int32, torch.int64)
    ):
        return None

    coordinates = (*layout.bounds, layout.offsets, layout.visible)
    if any(x.shape != (rows,) for x in coordinates) or any(
        x.dtype != torch.int32 or x.device != device or not x.is_contiguous()
        for x in (*coordinates, layout.lengths)
    ):
        return None
    return layout


def _can_read_pages(pool, table: torch.Tensor, max_len: int) -> bool:
    from sglang.srt.mem_cache.index_key_cache import IndexKeyCache
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, HybridLinearKVPool

    inner = pool.full_kv_pool if type(pool) is HybridLinearKVPool else pool
    return (
        type(inner) is DSATokenToKVPool
        and type(inner.index_key_cache) is IndexKeyCache
        and inner.page_size == inner.index_page_size == 64
        and inner.index_kpool == 1
        and not inner.index_kpool_compress
        and inner.quant_block_size == inner.index_head_dim == HEAD_DIM
        and table.dtype in (torch.int32, torch.int64)
        and table.ndim == 2
        and table.stride(1) == 1
        and table.size(1) >= (max_len + 511) // 512
        and table.stride(0) < 2**25
    )


@dataclass(frozen=True)
class MulticastPlan:
    layout: RaggedPrefillLayout
    workspace: PrefillMulticastWorkspace
    lengths: list[int]
    width: int
    start: int
    end: int
    split: bool

    def _gather_keys(self, layer_id: int, table: torch.Tensor):
        pool = get_token_to_kv_pool()
        max_len = max(self.lengths)
        lengths = self.layout.lengths
        if _can_read_pages(pool, table, max_len):
            # The wrapper waits for layer transfer and translates PP layer IDs.
            cache = pool.get_index_k_with_scale_buffer(layer_id)
            return self.workspace.gather_pages(
                cache, table, lengths, self.width, max_len
            )

        # The compact reader uses exactly the same multicast and barriers.
        rank = get_parallel().attn_dcp_rank
        local = [(n + DCP_SIZE - 1 - rank) // DCP_SIZE for n in self.lengths]
        keys, scales = pool.get_index_k_scale_buffer(
            layer_id,
            get_dcp_lens(lengths, DCP_SIZE, rank),
            table,
            sum(local),
            max(local),
        )
        keys = keys.view(torch.uint8).flatten(1)
        scales = scales.view(torch.uint8).flatten(1)
        if keys.shape != (sum(local), HEAD_DIM) or scales.shape != (sum(local), 4):
            raise RuntimeError("Unexpected DCP index key layout")
        return self.workspace.gather_keys(keys, scales, lengths, self.width, max_len)

    def _logits(self, q, kv, gates, start, stop, chunked):
        import deep_gemm

        ks, ke = (x[start:stop] for x in self.layout.bounds)
        sms = deep_gemm.get_num_sms()
        if not (self.split and 65536 <= self.width <= 262144 and sms in (147, 148)):
            return deep_gemm.fp8_mqa_logits(q, kv, gates, ks, ke, clean_logits=False)

        # Only reuse the schedule within this forward. A chunk's bounds depend
        # on the local memory budget and must not populate the shared cache.
        key = (sms, start, stop, self.width, torch.cuda.current_stream().cuda_stream)
        schedules = self.layout.schedules
        schedule = None if chunked else schedules.get(key)
        if schedule is None:
            schedule = deep_gemm.get_mqa_logits_metadata(ks, ke, self.width, 32)
            if not chunked:
                schedules[key] = schedule
        return deep_gemm.fp8_fp4_mqa_logits(
            q, kv, gates, ks, ke, clean_logits=False, schedule_meta=schedule
        )

    def run(
        self,
        indexer: Indexer,
        layer_id: int,
        table: torch.Tensor,
        query: torch.Tensor,
        gates: torch.Tensor,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score local Q rows but preserve global KV offsets and TopK row IDs."""
        rows = len(self.layout.visible)
        local = slice(self.start, self.end)
        if query.dtype == torch.bfloat16:
            # Keep both projection GEMMs full-sized to preserve BF16 rounding.
            # Defer quantization only for sufficiently large, split batches.
            if (
                self.split
                and rows >= 8192
                and len(self.lengths) <= 16
                and 65536 <= self.width <= 262144
            ):
                query, gates = query[local], gates[local]
                local = slice(None)
            query, gates = indexer_q_quant_head_gate(
                query.contiguous(), gates, indexer.softmax_scale, indexer.scale_fmt
            )
            gates = gates.squeeze(-1)
        query, gates = query[local], gates[local]
        keys, scales = self._gather_keys(layer_id, table)
        kv = keys.view(torch.float8_e4m3fn), scales.view(torch.float32).view(-1)
        raw = torch.empty(
            (len(query), INDEX_TOPK), dtype=torch.int32, device=query.device
        )
        chunked, budget = mqa_logits_should_chunk(
            num_rows=len(query),
            num_cols=self.width,
            get_budget_bytes=lambda: indexer._get_mqa_logits_budget_bytes(
                query.device.index
            ),
            rocm=False,
        )
        step = (
            max(1, budget // mqa_logits_row_bytes(self.width))
            if chunked
            else len(query)
        )
        for start in range(self.start, self.end, step):
            stop = min(self.end, start + step)
            part = slice(start - self.start, stop - self.start)
            with indexer._with_real_sm_count():
                logits = self._logits(
                    query[part], kv, gates[part], start, stop, chunked
                )
            topk_transform_ragged_v2(
                logits,
                self.layout.visible[start:stop],
                out_offsets=self.layout.offsets[start:stop],
                out_indices=raw[part],
                row_starts=self.layout.bounds[0][start:stop],
                deterministic=True,
            )
            del logits

        # All live rows are overwritten. A graph owns its padded suffix.
        if output is None:
            output = raw.new_empty((rows, INDEX_TOPK))
        if self.split:
            self.workspace.collect_topk(raw, self.start, output[:rows], self.width)
        else:
            order_topk_indices(raw, out=output[:rows])
        return output


def prepare_multicast(
    indexer: Indexer,
    batch: ForwardBatch,
    metadata: BaseIndexerMetadata,
    rows: int,
    device: torch.device,
) -> MulticastPlan | None:
    """Decide before projecting Q or touching the shared workspace."""
    layout = _get_layout(batch, metadata, rows, device)
    if (
        layout is None
        or not 1 <= batch.batch_size <= MAX_BATCH_SIZE
        or indexer.num_init_tokens
        or indexer.num_local_tokens
        or indexer.tp_split_min_rows is None
        or torch.cuda.is_current_stream_capturing()
        or envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.get()
    ):
        return None

    import deep_gemm

    parallel = get_parallel()
    tp = parallel.attn_tp_group
    if (
        not parallel.dcp_enabled
        or parallel.attn_dcp_size != DCP_SIZE
        or parallel.dcp_size != DCP_SIZE
        or tp.world_size != DCP_SIZE
        or tp.pynccl_comm is None
        or not tp.pynccl_comm.available
        or resolve_fp8_mqa_logits_fn() is not deep_gemm.fp8_mqa_logits
        or not hasattr(deep_gemm, "get_mqa_logits_metadata")
        or not hasattr(deep_gemm, "fp8_fp4_mqa_logits")
        or not hasattr(deep_gemm, "get_num_sms")
    ):
        return None

    lengths = batch.seq_lens_cpu.tolist()
    extends = batch.extend_seq_lens_cpu
    width = sum(lengths)
    if (
        min(lengths) <= 0
        or not 1024 <= width <= MAX_KV_TOKENS
        or not isinstance(extends, (list, tuple))
        or len(extends) != len(lengths)
        or any(type(n) is not int or not 0 <= n <= k for n, k in zip(extends, lengths))
        or sum(extends) != rows
        or len(metadata.get_logical_page_table()) != len(lengths)
    ):
        return None
    # Keep very wide single-request prefills on the generic chunked path.
    split = rows >= max(DCP_SIZE, indexer.tp_split_min_rows)
    if split and len(lengths) == 1 and width >= 163840 and rows >= 8192:
        return None

    workspace = get_workspace(parallel, device)
    if workspace is None:
        return None
    start, end = 0, rows
    if split:
        bounds = _query_bounds(lengths, extends)
        start, end = bounds[tp.rank_in_group : tp.rank_in_group + 2]
    return MulticastPlan(layout, workspace, lengths, width, start, end, split)


@cache
def _visible_kernel():
    from sglang.kernels.ops.attention.dsa import prefill_multicast

    # Short K-only batches do not initialize the collective workspace.
    try:
        prefill_multicast.get_module()
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "DSA visible index JIT unavailable: %s", exc
        )
        return None
    return prefill_multicast.fill_visible


def visible_topk(
    batch: ForwardBatch, metadata: BaseIndexerMetadata, lengths: torch.Tensor
) -> torch.Tensor | None:
    """All visible keys fit in one row. Emit offsets without dummy logits."""
    layout = _get_layout(batch, metadata, len(lengths), lengths.device)
    if (
        layout is None
        or layout.visible is not lengths
        or not batch.seq_lens_cpu.numel()
        or int(batch.seq_lens_cpu.max()) > INDEX_TOPK
        or torch.cuda.is_current_stream_capturing()
    ):
        return None

    fill_visible = _visible_kernel()
    if fill_visible is None:
        return None

    output = lengths.new_empty((len(lengths), INDEX_TOPK))
    fill_visible(lengths, layout.offsets, output)
    return output
