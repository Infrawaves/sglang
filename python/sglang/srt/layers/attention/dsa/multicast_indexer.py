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



# This registry contains only bounded scalar probe results, never schedules,
# tensors, streams or layout references. Each rank verifies its own metadata.
_W22_VERIFIED = {}


def _w22_equal(a, b):
    # Unknown, aliased or non-contiguous metadata cannot establish equality.
    # Compare storage bytes, including padding. A mismatch disables this case
    # even if the difference was just uninitialized padding.
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        if (a.device != b.device or a.dtype != b.dtype or a.shape != b.shape
                or a.layout != torch.strided or not a.is_contiguous()
                or not b.is_contiguous() or not a.numel()
                or a.data_ptr() == b.data_ptr()):
            return False
        return torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))
    if isinstance(a, (list, tuple)):
        return bool(a) and len(a) == len(b) and all(
            _w22_equal(x, y) for x, y in zip(a, b)
        )
    return type(a) in (int, bool, bytes) and a == b



def _w22_compare_fields(a, b, sms):
    if _w22_equal(a, b):
        return True, False
    if (sms != 147 or type(a) is not torch.Tensor or type(b) is not torch.Tensor
            or a.dtype != torch.int32 or b.dtype != a.dtype or a.device != b.device
            or not a.is_cuda or a.layout != torch.strided or b.layout != torch.strided
            or a.shape != b.shape or a.ndim != 1 or a.numel() < 444 or a.numel() % 2
            or not a.is_contiguous() or not b.is_contiguous()
            or a.data_ptr() == b.data_ptr()):
        return False, False
    # SM100MQALogitsScheduler::kMetaSpanWordOffset rounds 3*sms up
    # to an even number of words. Compare every word on both sides.
    pad = 3 * sms
    same = torch.equal(a[:pad], b[:pad]) and torch.equal(a[pad+1:], b[pad+1:])
    return same, same


def _w22_schedule(plan, dg, ks, ke, start, stop, sms, chunked):
    # RaggedPrefillLayout is created once per forward. The original layout
    # validator checks all tensor identities before creating MulticastPlan.
    # Retain the two parent tensors locally to exclude object ID reuse.
    layout = plan.layout
    lo, hi = layout.bounds
    width = plan.width
    rows = len(layout.visible)
    wide = width > 262144
    # Audit once per hot row count and policy. Bucket the other row counts
    # together to avoid repeated GPU synchronization as traffic changes.
    probe = (sms, wide, bool(chunked), rows if rows in (16320, 16352, 16384) else 0)
    verified = _W22_VERIFIED.get(probe)
    if verified is False:
        return None
    stream = torch.cuda.current_stream().cuda_stream
    key = ("w22", id(lo), id(hi), start, stop, sms, width, stream, bool(chunked))
    saved = layout.schedules.get(key)
    if saved is None:
        schedule = dg.get_mqa_logits_metadata(ks, ke, width, 32)
        if schedule is not None:
            layout.schedules[key] = (lo, hi, schedule)
        return schedule
    old_lo, old_hi, schedule = saved
    if old_lo is not lo or old_hi is not hi:
        raise RuntimeError("W22 unexpected layout change")
    if verified is None:
        fresh = dg.get_mqa_logits_metadata(ks, ke, width, 32)
        valid, gap_only = _w22_compare_fields(schedule, fresh, sms)
        _W22_VERIFIED[probe] = valid
        p = get_parallel()
        log = logging.getLogger(__name__)
        emit = log.info if valid else log.warning
        emit(
            "W22 %s pp=%d tp=%d rows=%d width=%d wide=%d chunked=%d "
            "start=%d stop=%d sms=%d metadata=%s gap_only=%d",
            "reuse_ok" if valid else "native_fallback", p.pp_group.rank_in_group,
            p.tp_rank, rows, width, wide, chunked, start, stop, sms,
            type(schedule).__name__, int(gap_only),
        )
        if not valid:
            del layout.schedules[key]
            return None
    return schedule



_Q53_SIZE = 2304


def _q53_window(rows, start, end):
    # Only real rows. Retain the enclosing 128-row tile whenever possible.
    # The last window may start on a 32-row boundary, never past the end.
    lo = min(start // 128 * 128, rows - _Q53_SIZE)
    if not (rows in (16320, 16352) and 0 <= lo <= start < end <= lo + _Q53_SIZE
            and 1792 <= end - start <= 2176):
        return None
    return lo


def _q82_backend(proj):
    try:
        from sglang.srt.layers.linear import ReplicatedLinear
        from sglang.srt.layers.quantization.unquant import (
            UnquantizedLinearMethod, get_bf16_gemm_backend,
        )
        method = proj.quant_method
        if (type(proj) is not ReplicatedLinear or type(method) is not UnquantizedLinearMethod
                or method.apply.__func__ is not UnquantizedLinearMethod.apply
                or proj.forward.__func__ is not ReplicatedLinear.forward
                or proj.weight.requires_grad or torch.compiler.is_compiling()
                or torch.is_autocast_enabled()):
            return None
        name = get_bf16_gemm_backend().value
        if name not in ("auto", "torch", "cutedsl", "gemv"):
            return None
        return (name, id(ReplicatedLinear.forward), id(UnquantizedLinearMethod.apply),
                id(indexer_q_quant_head_gate), torch.are_deterministic_algorithms_enabled(),
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
    except (ImportError, AttributeError):
        return None


def _q56_count(owner, event, layer, rows):
    counter = (event, layer, rows)
    count = owner._q56_counts.get(counter, 0) + 1
    owner._q56_counts[counter] = count
    if count in (1, 32, 128, 256):
        p = get_parallel()
        logging.getLogger(__name__).info(
            "Q82 count pp=%d tp=%d rows=%d layer=%d event=%s count=%d cached=%d",
            p.pp_group.rank_in_group, p.tp_rank, rows, layer, event, count,
            len(owner._q53_checks),
        )


def _q53_log(owner, mode, plan, layer, impl):
    _q56_emit(owner, mode, layer, len(plan.layout.visible), plan.width,
              plan.start, plan.end, impl)


def _q56_emit(owner, mode, layer, rows, width, start, end, impl):
    _q56_count(owner, mode, layer, rows)
    marker = (mode, rows, layer)
    if marker in owner._q53_reported:
        return
    owner._q53_reported.add(marker)
    p = get_parallel()
    logging.getLogger(__name__).info(
        "Q82 %s pp=%d tp=%d rows=%d layer=%d width=%d start=%d end=%d "
        "projected=%d impl=%s", mode, p.pp_group.rank_in_group, p.tp_rank,
        rows, layer, width, start, end, _Q53_SIZE if mode == "active" else rows, impl,
    )


def _q56_commit(owner, key, meta, passed):
    owner._q53_checks[key] = passed
    if passed and key[5] != "base":
        _q56_count(owner, "witness_ok", meta[0], meta[1])
        if key[5] == "crop":
            _q56_count(owner, "crop_witness_ok", meta[0], meta[1])
    if not passed:
        owner._q53_disabled = True
    _q56_emit(owner, "shadow_ok" if passed else "rejected", *meta)


def _q56_submit(owner, key, meta, flag):
    # Retain neither the plan nor any Q/K/weight tensor. The only pending
    # tensor is a zero-dimensional, non-differentiable device bool.
    if owner._q56_pending is not None:
        raise RuntimeError("Q82 would overwrite an outstanding check")
    if flag is False:
        # Q53 shape/device/type failures are known without reading a GPU flag.
        _q56_commit(owner, key, meta, False)
        return
    if (flag.dtype != torch.bool or flag.ndim != 0 or not flag.is_cuda
            or flag.device != key[6] or torch.cuda.is_current_stream_capturing()):
        raise RuntimeError("Q82 invalid comparison flag or capture")
    stream = torch.cuda.current_stream()
    if stream.cuda_stream != key[-1]:
        raise RuntimeError("Q82 stream changed before submission")
    if owner._q56_bank is None:
        host = torch.empty((), dtype=torch.bool, device="cpu", pin_memory=True)
        if not host.is_pinned():
            raise RuntimeError("Q82 requires a pinned CPU flag")
        owner._q56_bank = host, torch.cuda.Event(enable_timing=False), flag.device
    host, done, device = owner._q56_bank
    if device != flag.device:
        raise RuntimeError("Q82 unexpected layer migration")
    # Keep both allocations alive even on a submission error. Never poll
    # an old event after a failed copy/record, and never retry the forward.
    owner._q56_pending = key, meta, flag
    try:
        host.copy_(flag, non_blocking=True)
        done.record(stream)
    except Exception:
        owner._q53_disabled = True
        raise


def _q56_poll(owner):
    pending = owner._q56_pending
    if pending is None:
        return True
    host, done, _ = owner._q56_bank
    try:
        if not done.query():
            return False
        # Only the CPU scalar is read, and only after its D2H completion.
        passed = bool(host.item())
    except Exception:
        owner._q53_disabled = True
        raise
    key, meta, _ = pending
    owner._q56_pending = None
    _q56_commit(owner, key, meta, passed)
    return passed


def _q53_method(proj):
    # A dynamic scale shared across rows would let omitted tokens affect Q.
    # Reject unknown schemes and dynamic per-tensor FP8 even after a match.
    method = proj.quant_method
    name = type(method).__name__
    w = getattr(proj, "weight", None)
    if w is None:
        return None
    if name == "UnquantizedLinearMethod" and w.dtype == torch.bfloat16:
        return "bf16"
    if w.dtype != torch.float8_e4m3fn:
        return None
    if name == "Fp8LinearMethod" and getattr(method, "block_quant", False):
        return "block_fp8"
    scheme = getattr(proj, "scheme", None)
    if name == "CompressedTensorsLinearMethod" and type(scheme).__name__ == "CompressedTensorsW8A8Fp8":
        if scheme.weight_block_size is not None:
            return "ct_block"
        if scheme.is_static_input_scheme and getattr(proj, "input_scale", None) is not None:
            return "ct_static"
        strategy = getattr(scheme.strategy, "value", scheme.strategy)
        if strategy == "channel" and getattr(proj, "weight_scale", None) is not None:
            # CompressedTensorsW8A8Fp8 uses dynamic per-token x per-channel.
            if proj.weight_scale.numel() == 4096 and proj.input_scale is None:
                return "ct_channel"
    return None


def _q53_signature(t):
    if t is None:
        return None
    return (id(t), t.data_ptr(), t.dtype, tuple(t.shape), tuple(t.stride()),
            None if t.is_inference() else t._version)


def _q53_compare(reference, candidate, q8, cq8, scales, cscales):
    for a, b in ((reference, candidate), (q8, cq8), (scales, cscales)):
        if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
            return False
    # Signed zero, BF16 rounding and the FP32 gate scale must all agree.
    same = ((reference.view(torch.int16) == candidate.view(torch.int16)).all()
            & (q8.view(torch.uint8) == cq8.view(torch.uint8)).all()
            & (scales.view(torch.int32) == cscales.view(torch.int32)).all()
            & torch.isfinite(candidate).all() & torch.isfinite(cscales).all())
    return same


def _q53_quant(owner, layer, plan, query, gate, probe):
    key, lo, trial_x, impl = probe
    local = slice(plan.start, plan.end)
    crop = slice(plan.start - lo, plan.end - lo)
    def quant(q, g):
        fp8, w = indexer_q_quant_head_gate(
            q.contiguous(), g, owner.softmax_scale, owner.scale_fmt
        )
        return fp8, w.squeeze(-1)

    if trial_x is None:
        # The normal native _get_q_k_bf16 already projected this window.
        if query.shape != (_Q53_SIZE, 32, 128) or query.dtype != torch.bfloat16:
            raise RuntimeError("Q82 local output contract changed")
        result = quant(query[crop], gate[local])
        if key[5] == "crop":
            _q56_count(owner, "crop_active", layer, len(plan.layout.visible))
        return result

    # First use returns the native outputs regardless of the audit result.
    # Y quantizes local rows only up to width 262144.
    reference = query[local]
    if plan.width <= 262144:
        q8, w = quant(reference, gate[local])
    else:
        full_q8, full_w = quant(query, gate)
        q8, w = full_q8[local], full_w[local]

    # Duplicate only the pure row projection, never the K projection, cache
    # write, module hooks, multicast or TopK. RoPE and Hadamard are excluded.
    proj = owner.wq_b
    trial = proj.quant_method.apply(proj, trial_x, None)
    valid = (trial.dtype == torch.bfloat16 and trial.shape == (_Q53_SIZE, 4096)
             and trial.device == query.device and trial.is_contiguous())
    if valid:
        region = slice(lo, lo + _Q53_SIZE)
        window = trial.view(_Q53_SIZE, 32, 128)
        candidate = window[crop]
        cq8, cw = quant(candidate, gate[local])
        # Always retain the old crop test against the exact native return.
        valid = _q53_compare(reference, candidate, q8, cq8, w, cw)
        if valid is not False:
            # Also check both flanks, even when this crop omits them.
            if plan.width <= 262144:
                rq8, rw = quant(query[region], gate[region])
            else:
                rq8, rw = full_q8[region], full_w[region]
            wq8, ww = quant(window, gate[region])
            whole = _q53_compare(query[region], window, rq8, wq8, rw, ww)
            valid = False if whole is False else valid & whole
    meta = (layer, len(plan.layout.visible), plan.width, plan.start, plan.end, impl)
    _q56_submit(owner, key, meta, valid)
    return q8, w


@dataclass(frozen=True)
class MulticastPlan:
    layout: RaggedPrefillLayout
    workspace: PrefillMulticastWorkspace
    lengths: list[int]
    width: int
    start: int
    end: int
    split: bool


    def _q53_select(self, owner, layer, q, batch):
        rows = len(self.layout.visible)
        if not (self.split and ((rows == 16320 and len(self.lengths) == 3
                                  and 270336 <= self.width <= 300000)
                                 or (rows == 16352 and len(self.lengths) == 2
                                     and 180224 <= self.width <= 200000))):
            return q, None
        lo = _q53_window(rows, self.start, self.end)
        if (lo is None or not owner.use_prefill_multicast or not owner.skip_rope
                or owner.rope_head_dim != 0 or owner.apply_hadamard
                or owner.use_dsa_indexer_fusion or owner.dsa_enable_prefill_cp
                or not owner.bf16_head_gate or owner.n_heads != 32
                or owner.head_dim != 128 or owner.block_size != 128
                or batch.forward_mode != ForwardMode.EXTEND
                or batch.attn_cp_metadata is not None or is_cp_active(batch)
                or getattr(owner, "_q53_disabled", False)
                or q.dtype != torch.bfloat16 or not q.is_cuda or q.ndim != 2
                or q.shape != (rows, owner.q_lora_rank) or q.stride(1) != 1
                or q.stride(0) < q.shape[1] or q.stride(0) % 8 or q.data_ptr() % 16
                or torch.cuda.is_current_stream_capturing()):
            return q, None
        proj = owner.wq_b
        if (type(proj).__name__ != "ReplicatedLinear" or proj.bias is not None
                or getattr(proj, "set_lora", False) or proj._forward_hooks
                or proj._forward_pre_hooks):
            return q, None
        if not hasattr(owner, "_q53_checks"):
            owner._q53_checks = {}
            owner._q53_reported = set()
            owner._q56_pending = owner._q56_bank = None
            owner._q56_counts = {}
            owner._q82_origins = {}
        # A failed check disables the whole layer. Until the outstanding
        # decision is known, even a formerly approved key must stay native.
        if not _q56_poll(owner):
            if owner._q56_pending is not None:
                _q56_count(owner, "pending_native", layer, rows)
            return q, None
        impl = _q53_method(proj)
        backend = _q82_backend(proj) if impl == "bf16" else None
        if (backend is None or proj.weight.device != q.device
                or proj.weight.shape != (4096, q.shape[1])
                or len(self.lengths) != (3 if self.width > 262144 else 2)
                or sum(self.lengths) != self.width):
            _q53_log(owner, "native", self, layer, type(proj.quant_method).__name__)
            return q, None
        window = q[lo:lo + _Q53_SIZE]
        key = (layer, rows, lo, self.width <= 262144, backend, "base",
               q.device, q.shape[1], q.stride(0), q.data_ptr() % 256,
               window.data_ptr() % 256, tuple(window.stride()),
               owner.softmax_scale, owner.scale_fmt, impl, id(proj), id(proj.quant_method),
               _q53_signature(proj.weight), _q53_signature(getattr(proj, "weight_scale", None)),
               _q53_signature(getattr(proj, "weight_scale_inv", None)),
               _q53_signature(getattr(proj, "input_scale", None)),
               torch.cuda.current_stream().cuda_stream)
        desc = (self.start, self.end, self.width, tuple(self.lengths))
        valid = owner._q53_checks.get(key)
        if valid:
            origin = owner._q82_origins[key]
            if desc != origin:
                # A metadata-only change must not authorize a new crop.
                kind = "metadata" if desc[:2] == origin[:2] else "crop"
                key = key[:5] + (kind,) + key[6:]
                valid = owner._q53_checks.get(key)
        if valid:
            _q53_log(owner, "active", self, layer, impl)
            return window, (key, lo, None, impl)
        if valid is False or len(owner._q53_checks) >= 512:
            if valid is None:
                _q56_count(owner, "cache_full", layer, rows)
            return q, None
        if key[5] == "base":
            owner._q82_origins[key] = desc
        else:
            _q56_count(owner, "witness_started", layer, rows)
        _q56_count(owner, "shadow_started", layer, rows)
        return q, (key, lo, window, impl)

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
        # Only additional W22 cases. Preserve existing MQA, projection,
        # local Q quantization and TopK behavior in every other case.
        if (self.split and len(self.lengths) > 1 and sms in (147, 148)
                and 65536 <= self.width <= 524288
                and (chunked or self.width > 262144)):
            schedule = _w22_schedule(self, deep_gemm, ks, ke, start, stop, sms, chunked)
            if schedule is not None:
                return deep_gemm.fp8_fp4_mqa_logits(
                    q, kv, gates, ks, ke, clean_logits=False, schedule_meta=schedule
                )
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
        *, q53=None,
    ) -> torch.Tensor:
        """Score local Q rows but preserve global KV offsets and TopK row IDs."""
        rows = len(self.layout.visible)
        local = slice(self.start, self.end)
        if q53 is not None:
            query, gates = _q53_quant(indexer, layer_id, self, query, gates, q53)
            local = slice(None)
        elif query.dtype == torch.bfloat16:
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
