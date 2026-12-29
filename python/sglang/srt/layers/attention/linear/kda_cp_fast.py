"""KDA prefill fast path under prefill CP with CP-TP group sharing (opt-in).

The default path gathers the bf16 attention input over the group, projects every
row with this rank's head shard, and reduce-scatters a full-width TP-partial
o_proj output. Here the stage boundary hands over this rank's CP rows as they are:

* the input is quantized to MXFP8 on the local rows and gathered as fp8 + ue8m0
  (half the bytes); [f_a | b] run locally in bf16 and ride in the same block;
* [q, k, v, g] is one MXFP8 GEMM (SGLANG_K3_KDA_CP_FP8);
* the attention output moves by all-to-all from (all rows, my heads) to
  (my rows, all heads), and o_proj runs once with the full weight on the local
  rows, so there is no partial sum to reduce.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F

from sglang.srt.environ import envs
from sglang.srt.layers.deep_gemm_wrapper.compile_utils import precompile_mxfp8_gemm
from sglang.srt.runtime_context import get_parallel, get_schedule

logger = logging.getLogger(__name__)

# Set around the attention stage's prepare (its CP gather passes the local rows
# through) and around the following FFN stage's prepare (the reduce-scatter that
# would complete the attention output passes it through: it is already complete
# on the local rows). Separate, because a dense FFN gathers in that same prepare.
# "ffn_exit": the dense FFN's output already is complete on the local rows.
# "tail_fill": a captured KDA extend leaves rows past the batch unwritten and hands
# over their mask, so the fill runs once on the quantized rows.
_SKIP = {
    "gather": False,
    "reduce_scatter": False,
    "ffn_exit": False,
    "tail_fill": False,
}
tail_mask: Optional[torch.Tensor] = None
# Set while mixed_qkv is handed over in rank-major order: sequence row -> its row.
# The captured extend reads through it (kda_rows_conv) instead of a reordered copy.
qkv_row_index: Optional[torch.Tensor] = None


_UPDATE_ERROR = (
    "Online weight updates are not supported while Kimi-K3's prefill-CP weight "
    "copies are active: in-place weight writes do not refresh them. Restart with "
    "the SGLANG_K3_*_FP8 and SGLANG_K3_KDA_CP_FAST switches off to update weights."
)
_EXPORT_ERROR = (
    "Weight export is not supported while Kimi-K3 weights are held in MXFP8: their "
    "scales are not parameters. Restart with the SGLANG_K3_*_FP8 switches off."
)


def refuse_weight_sync(module: torch.nn.Module, *, exports: bool) -> None:
    """Make the online weight updater refuse ``module``, whose weights have copies
    outside its parameters. exports: the parameters still can be exported."""
    module._derived_weight_cache_error = _UPDATE_ERROR
    if not exports:
        module._weight_export_error = _EXPORT_ERROR


def log_switches(switches) -> None:
    """switches: (env var, whether what it needs is in place)."""
    switches = [(env.name, ready) for env, ready in switches if env.get()]
    if idle := [name for name, ready in switches if not ready]:
        logger.warning("K3 prefill switches set but without effect: %s", idle)
    if active := [name for name, ready in switches if ready]:
        logger.info("K3 prefill switches in effect: %s", active)


def skips(move: str) -> bool:
    return _SKIP[move]


@contextmanager
def skip(move: str):
    _SKIP[move] = True
    try:
        yield
    finally:
        _SKIP[move] = False


def quant_mxfp8(x: torch.Tensor):
    """MXFP8 rows and scales (1x32 blocks, ue8m0), as DeepGEMM takes them."""
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )

    return sglang_per_token_group_quant_fp8(
        x, 32, column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=True
    )


class Mxfp8Weight:
    """A dense bf16 weight converted once to MXFP8 (1x32 blocks, ue8m0)."""

    def __init__(self, weight: torch.Tensor):
        n, k = weight.shape
        assert n % 64 == 0 and k % 128 == 0, (n, k)
        self.q, self.s = quant_mxfp8(weight.contiguous())

    def __call__(self, xq: torch.Tensor, xs: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.gemm.fp8_kernel import w8a8_mxfp8_matmul_deepgemm

        return w8a8_mxfp8_matmul_deepgemm(
            xq, self.q, xs, self.s, output_dtype=torch.bfloat16
        )


class _Mxfp8LinearMethod:
    """quant_method of a bf16 linear whose weight was replaced by Mxfp8Weight.
    Batches below the fast path's size use it."""

    def __init__(self, weight: Mxfp8Weight):
        self.weight = weight

    def process_weights_after_loading(self, layer) -> None:
        pass  # already quantized

    def apply(self, layer, x: torch.Tensor, bias=None) -> torch.Tensor:
        assert bias is None
        return self.weight(*quant_mxfp8(x.contiguous()))


def _replace_bf16(linear: torch.nn.Module, weight: Mxfp8Weight) -> None:
    linear.quant_method = _Mxfp8LinearMethod(weight)
    linear.weight.data = linear.weight.data.new_empty(0)
    refuse_weight_sync(linear, exports=False)


class Mxfp8InPlaceMethod(_Mxfp8LinearMethod):
    """Reads weight and weight_scale from the layer, so CP decode attention TP can
    swap in this rank's slices of both."""

    def __init__(self):
        pass

    def apply(self, layer, x: torch.Tensor, bias=None) -> torch.Tensor:
        assert bias is None
        return matmul_mxfp8(quant_mxfp8(x.contiguous()), layer)


def matmul_mxfp8(x, linear: torch.nn.Module) -> torch.Tensor:
    """x (rows, scales) through a linear that quantize_linears converted."""
    from sglang.kernels.ops.gemm.fp8_kernel import w8a8_mxfp8_matmul_deepgemm

    return w8a8_mxfp8_matmul_deepgemm(
        x[0], linear.weight, x[1], linear.weight_scale, output_dtype=torch.bfloat16
    )


def quantize_linears(*linears: torch.nn.Module) -> None:
    """Move bf16 linears to MXFP8 in place; one already converted stays as it is.
    Only for full-width weights applied to this rank's CP rows."""
    for linear in linears:
        if linear.weight.dtype != torch.bfloat16:
            continue
        q, s = quant_mxfp8(linear.weight.data.contiguous())
        linear.weight.data = q
        linear.weight_scale = s
        linear.quant_method = Mxfp8InPlaceMethod()
        refuse_weight_sync(linear, exports=False)
    torch.cuda.empty_cache()


def _gather_weight(weight: torch.Tensor, dim: int, group) -> torch.Tensor:
    out = [torch.empty_like(weight) for _ in range(group.world_size)]
    dist.all_gather(out, weight.contiguous(), group=group.device_group)
    return torch.cat(out, dim=dim)


class KdaCpFast:
    """Weights and forward of one KDA layer. Built after weight loading."""

    def __init__(self, layer: torch.nn.Module):
        parallel = get_parallel()
        self.layer = layer
        self.group = parallel.attn_cp_group
        self.size = self.group.world_size
        self.rank = self.group.rank_in_group
        self.hidden = layer.hidden_size
        self.local_heads = layer.local_num_heads
        self.n_fa = layer.head_dim
        # Every rank computes [f_a | b] for all heads on its own rows.
        self.bfa = torch.cat(
            [
                layer.f_a_proj.weight.data,
                _gather_weight(layer.b_proj.weight.data, 0, self.group),
            ]
        ).contiguous()
        o_proj = _gather_weight(layer.o_proj.weight.data, 1, self.group)
        # Give the temporary bf16 blocks back first: a kept weight carved out of
        # one of them would pin the whole segment.
        torch.cuda.empty_cache()
        self.fp8 = envs.SGLANG_K3_KDA_CP_FP8.get()
        self.qkvg = Mxfp8Weight(layer.fused_qkvg_proj.weight.data) if self.fp8 else None
        self.o_proj = Mxfp8Weight(o_proj) if self.fp8 else o_proj
        del o_proj
        if self.fp8:
            # One copy per weight: the default path (small batches) reads the
            # same MXFP8 [q, k, v, g] and an MXFP8 copy of this rank's o_proj shard.
            _replace_bf16(layer.fused_qkvg_proj, self.qkvg)
            _replace_bf16(layer.o_proj, Mxfp8Weight(layer.o_proj.weight.data))
        refuse_weight_sync(layer, exports=True)
        torch.cuda.empty_cache()

    # -- input: my rows -> all rows, sequence order ---------------------------

    def _gather(self, block: torch.Tensor) -> torch.Tensor:
        out = block.new_empty((self.size, *block.shape))
        self.group.all_gather_into_tensor(
            out.view(-1, *block.shape[1:]) if block.dim() > 1 else out.view(-1), block
        )
        return out

    def _slots(self, metadata) -> torch.Tensor:
        """Sequence row -> rank-major slot (rank * rows + local row)."""
        # A prefill graph reads the index from one fixed address; its tail rows
        # point at distinct padding slots (fill_graph_gather_index).
        if metadata.graph_gather_index is not None:
            return metadata.graph_gather_index
        if metadata.gather_index is not None:
            return metadata.gather_index
        rows, total = metadata.max_rank_len[0], metadata.total_seq_lens
        pos = torch.arange(total, device="cuda")
        return (pos % self.size) * rows + pos // self.size

    def _gather_inputs(self, x: torch.Tensor, slots: torch.Tensor):
        rows, bfa = x.shape[0], F.linear(x, self.bfa)
        if not self.fp8:
            full = self._gather(x).view(-1, self.hidden)
            side = self._gather(bfa).view(-1, bfa.shape[1])
            return full.index_select(0, slots), None, side.index_select(0, slots)
        xq, xs = quant_mxfp8(x)
        k, ks, kb = self.hidden, self.hidden // 32, bfa.shape[1] * 2
        # One uint8 block per rank: [fp8 rows | side rows (scales, bfa)], padded to
        # whole fp8 rows so both parts index as rows of one matrix.
        side_width = 1024
        assert ks + kb <= side_width and k % side_width == 0
        per = k // side_width
        side_rows = (rows + per - 1) // per
        block = x.new_empty(((rows + side_rows) * k,), dtype=torch.uint8)
        block[: rows * k].view(rows, k).copy_(xq.view(torch.uint8))
        side = block[rows * k :].view(-1, side_width)[:rows]
        side[:, :ks].copy_(xs.contiguous().view(torch.uint8).view(rows, ks))
        side[:, ks : ks + kb].copy_(bfa.view(torch.uint8))
        full = self._gather(block).view(-1)
        rank, row = slots // rows, slots % rows
        stride = rows + side_rows
        # 8-byte words: index_select copies element by element.
        xq = (
            full.view(torch.int64)
            .view(-1, k // 8)
            .index_select(0, rank * stride + row)
            .view(torch.uint8)
            .view(torch.float8_e4m3fn)
        )
        side = (
            full.view(torch.int64)
            .view(-1, side_width // 8)
            .index_select(0, (rank * stride + rows) * per + row)
            .view(torch.uint8)
        )
        m = slots.shape[0]
        aligned = (m + 3) // 4 * 4
        xs = side.new_zeros((ks // 4, aligned), dtype=torch.int32)
        xs[:, :m].copy_(side[:, :ks].contiguous().view(torch.int32).t())
        bfa = side[:, ks : ks + kb].contiguous().view(torch.bfloat16)
        return xq, xs.t()[:m], bfa

    def _gather_rank_major(self, x: torch.Tensor, slots: torch.Tensor):
        """fp8 rows and scales in the order the gather delivers them; bfa in
        sequence order."""
        rows, bfa = x.shape[0], F.linear(x, self.bfa)
        xq, xs = quant_mxfp8(x)
        k, ks, total = self.hidden, self.hidden // 32, self.size * rows
        side = torch.cat(
            [
                xs.contiguous().view(torch.uint8).view(rows, ks),
                bfa.view(torch.uint8).view(rows, -1),
            ],
            dim=1,
        )
        full = side.new_empty((total, k))
        sides = side.new_empty((total, side.shape[1]))
        group = self.group.device_group
        # One launch for both, so the small one does not pay its own latency.
        with dist._coalescing_manager(group=group, device=x.device):
            dist.all_gather_into_tensor(full, xq.view(torch.uint8), group=group)
            dist.all_gather_into_tensor(sides, side, group=group)
        xs = side.new_zeros((ks // 4, (total + 3) // 4 * 4), dtype=torch.int32)
        xs[:, :total].copy_(sides[:, :ks].contiguous().view(torch.int32).t())
        bfa = sides[:, ks:].contiguous().view(torch.bfloat16).index_select(0, slots)
        return full.view(torch.float8_e4m3fn), xs.t()[:total], bfa

    def _rank_major(self, metadata, rows: int) -> bool:
        """The merged reorder + conv exists only in the captured extend, and its
        index has to cover every gathered row: buckets that are whole multiples of
        size ** 2 (rows are padded to a multiple of size)."""
        from sglang.srt.layers.radix_linear_attention import (
            linear_extend_reads_row_index,
        )

        return (
            self.fp8
            and envs.SGLANG_K3_KDA_CP_ROWS_CONV.get()
            and metadata.graph_gather_index is not None
            and metadata.graph_gather_index.shape[0] == self.size * rows
            and linear_extend_reads_row_index()
        )

    # -- output: all rows, my heads -> my rows, all heads ---------------------

    def _o_proj_fp8(self, out, slots, rows, tail):
        """slots None: out and tail already are in rank-major order.

        Quantize before the exchange: o_proj's 1x32 blocks never cross a head
        shard, so this equals quantizing the exchanged row and moves half the bytes.
        Rows travel as 8-byte words [k fp8 | k / 32 scales | pad]."""
        k = out.shape[1]
        nq, ns = k // 8, k // 256
        xq, xs = quant_mxfp8(out.contiguous())
        xq, xs = xq.view(torch.int64), xs.contiguous().view(torch.int64)
        if tail is not None:
            xq.masked_fill_(tail[:, None], 0)
            xs.masked_fill_(tail[:, None], 0)
        shape = (self.size * rows, nq + ns)
        if slots is None:
            send = torch.cat([xq, xs], dim=1)
        else:
            # The graph index covers every slot; a live index leaves padding slots.
            full = slots.shape[0] == shape[0]
            send = xq.new_empty(shape) if full else xq.new_zeros(shape)
            send[:, :nq].index_copy_(0, slots, xq)
            send[:, nq:].index_copy_(0, slots, xs)
        recv = torch.empty_like(send)
        self.group.all_to_all_single(recv.view(-1), send.view(-1))
        recv = recv.view(self.size, rows, nq + ns).transpose(0, 1)
        xq = recv[..., :nq].reshape(rows, -1).view(torch.uint8)
        side = recv[..., nq:].reshape(rows, -1).view(torch.int32)
        xs = side.new_zeros((side.shape[1], (rows + 3) // 4 * 4))
        xs[:, :rows].copy_(side.t())
        return self.o_proj(xq.view(torch.float8_e4m3fn), xs.t()[:rows])

    def _o_proj(self, out: torch.Tensor, slots: torch.Tensor, rows: int, tail):
        if self.fp8:
            return self._o_proj_fp8(out, slots, rows, tail)
        if tail is not None:
            out = out.masked_fill(tail[:, None], 0)
        send = out.new_zeros((self.size * rows, out.shape[1]))
        send.index_copy_(0, slots, out)
        recv = torch.empty_like(send)
        # Flat views: the pynccl path splits by element count, not by rows.
        self.group.all_to_all_single(recv.view(-1), send.view(-1))
        x = recv.view(self.size, rows, -1).transpose(0, 1).reshape(rows, -1)
        return F.linear(x, self.o_proj)

    def forward(self, x: torch.Tensor, forward_batch, on_gathered) -> torch.Tensor:
        """on_gathered: runs once the input gather is queued, for copies that would
        otherwise share NVLink with it."""
        global tail_mask, qkv_row_index
        layer, rows = self.layer, x.shape[0]
        metadata = forward_batch.attn_cp_metadata
        slots, rank_major = self._slots(metadata), self._rank_major(metadata, rows)
        gather = self._gather_rank_major if rank_major else self._gather_inputs
        full, scales, bfa = gather(x.contiguous(), slots)
        on_gathered()
        fused = (
            self.qkvg(full, scales)
            if self.fp8
            else layer.fused_qkvg_proj.quant_method.apply(layer.fused_qkvg_proj, full)
        )
        qkv, gate = torch.split(fused, layer.split_sizes, dim=-1)
        forget = F.linear(bfa[:, : self.n_fa].contiguous(), layer.f_b_proj.weight)
        first = self.n_fa + self.rank * self.local_heads
        beta = bfa[:, first : first + self.local_heads].contiguous()
        tail_mask, qkv_row_index = None, slots if rank_major else None
        try:
            with skip("tail_fill"):
                out = layer.attn(
                    forward_batch,
                    mixed_qkv=qkv,
                    a=forget.unflatten(-1, (-1, layer.head_dim)).unsqueeze(0),
                    b=beta.unsqueeze(0),
                )
            tail = tail_mask
        finally:
            tail_mask, qkv_row_index = None, None
        if rank_major:
            # Back to the order of the gate rows, which is also the send order.
            # As 8-byte words: index_copy_ moves one element at a time.
            words = out.contiguous().view(out.shape[1], -1).view(torch.int64)
            words = torch.empty_like(words).index_copy_(0, slots, words)
            out = words.view(out.dtype).view(out.shape)
            if tail is not None:
                tail = torch.empty_like(tail).index_copy_(0, slots, tail)
            slots = None
        out = layer.o_norm(out, gate.unflatten(-1, (-1, layer.head_dim)))
        return self._o_proj(out.squeeze(0).flatten(-2), slots, rows, tail)


class DenseMlpRows:
    """The dense FFN on this rank's CP rows with full MXFP8 weights: no input gather
    and no output reduce-scatter. Keeps the TP shards for the other paths."""

    def __init__(self, mlp: torch.nn.Module):
        group = get_parallel().attn_cp_group
        gate, up = mlp.gate_up_proj.weight.data.chunk(2)
        self.gate_up = Mxfp8Weight(
            torch.cat([_gather_weight(gate, 0, group), _gather_weight(up, 0, group)])
        )
        self.act_fn = mlp.act_fn
        self.down = Mxfp8Weight(_gather_weight(mlp.down_proj.weight.data, 1, group))
        refuse_weight_sync(mlp, exports=True)
        torch.cuda.empty_cache()
        # Interleaved shards hold at most ceil(tokens / size) rows plus padding.
        # chunked_prefill_size is -1 (or None) without chunked prefill.
        schedule = get_schedule()
        tokens = max(schedule.chunked_prefill_size or 0, 0)
        tokens = tokens or schedule.max_prefill_tokens
        rows = tokens // group.world_size + 128
        for weight in (self.gate_up.q, self.down.q):
            precompile_mxfp8_gemm(*weight.shape, max_m=rows)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(
            *quant_mxfp8(self.act_fn(self.gate_up(*quant_mxfp8(x.contiguous()))))
        )


def maybe_build(layer: torch.nn.Module) -> Optional[KdaCpFast]:
    parallel = get_parallel()
    if (
        not envs.SGLANG_K3_KDA_CP_FAST.get()
        or not parallel.enable_cp_tp_group_sharing
        or not layer.use_full_rank_gate
    ):
        return None
    return KdaCpFast(layer)
