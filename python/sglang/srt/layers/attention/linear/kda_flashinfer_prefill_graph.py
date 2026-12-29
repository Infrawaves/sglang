"""Fixed-capacity FlashInfer KDA plans for breakable prefill graphs."""

import logging
from contextlib import contextmanager, nullcontext

import numpy as np
import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.kda_input_pack import contiguous_kda_inputs

logger = logging.getLogger(__name__)


@contextmanager
def _two_kernel_route():
    """FlashInfer picks its faster two-kernel route from the number of sequence
    slots. In a graph most slots are empty, so that rule sees a crowd that is not
    there; compile with the route fixed instead."""
    from flashinfer.kda_kernels import kda_chunked_bt16

    compile_auto = kda_chunked_bt16.compile
    kda_chunked_bt16.compile = lambda **kw: compile_auto(**{**kw, "mode": "decomp"})
    try:
        yield
    finally:
        kda_chunked_bt16.compile = compile_auto


def _share_offsets(wrapper, cu_seqlens: torch.Tensor) -> bool:
    """Make ``wrapper`` read ``cu_seqlens`` itself instead of plan()'s copy of it.
    False if this FlashInfer keeps that copy somewhere else."""
    own = vars(wrapper._impl).get("cu_seqlens_buf")
    if (
        not isinstance(own, torch.Tensor)
        or own.shape != cu_seqlens.shape
        or own.dtype != cu_seqlens.dtype
    ):
        return False
    wrapper._impl.cu_seqlens_buf = cu_seqlens
    return True


class FlashInferKDAPrefillGraph:
    # Scratch of the two-kernel route (~150 MB at 16K tokens). Layers run one after
    # another on one stream, so all plans share the largest one.
    _scratch = None

    def __init__(
        self, *, wrapper_cls, num_tokens, max_seqs, track, device, two_kernel=False
    ):
        self.route = _two_kernel_route if two_kernel else nullcontext
        self.wrapper_cls = wrapper_cls
        # A workspace can be captured only once: each layer owns its plan.
        self.wrappers = {}
        # Those whose offsets fill() has to refresh one by one.
        self.planned_wrappers = []
        self.cu_seqlens = torch.empty(max_seqs + 1, dtype=torch.int64, device=device)
        self.cache_indices = torch.empty(max_seqs, dtype=torch.int32, device=device)
        self.track = track
        if track:
            self.checkpoint_cu_starts = torch.empty_like(self.cu_seqlens)
            self.checkpoint_indices = torch.full(
                (num_tokens // 64,), -1, dtype=torch.int32, device=device
            )

    def fill(self, meta, extend_seq_lens, track_rows):
        self.cu_seqlens.copy_(meta.cu_seqlens)
        # FlashInfer does not accept Triton's negative state-slot sentinel. Empty
        # padded sequences read and rewrite slot 0, which the allocator reserves.
        self.cache_indices.copy_(meta.cache_indices.clamp_min(0))
        if self.track:
            counts = np.asarray(extend_seq_lens, dtype=np.int64) // 64
            starts = np.empty(self.cu_seqlens.numel(), dtype=np.int64)
            starts[0] = 0
            np.cumsum(counts, out=starts[1 : len(counts) + 1])
            starts[len(counts) + 1 :] = starts[len(counts)]
            indices = np.full(self.checkpoint_indices.numel(), -1, dtype=np.int32)
            if track_rows is not None:
                for row, chunk in track_rows.chunk_rows:
                    # Triton names the state before chunk; FlashInfer snapshots
                    # after each interval. Write that snapshot directly to row.
                    indices[starts[row] + chunk - 1] = row
            self.checkpoint_cu_starts.copy_(
                torch.from_numpy(starts).pin_memory(), non_blocking=True
            )
            self.checkpoint_indices.copy_(
                torch.from_numpy(indices).pin_memory(), non_blocking=True
            )
        for wrapper in self.planned_wrappers:
            wrapper.plan(self.cu_seqlens)

    def run(self, *, layer, q, k, v, g, beta, ssm_states, h_track):
        num_tokens = q.shape[1]
        if num_tokens <= self.cache_indices.numel():
            # FlashInfer selects prefill only when T > number of sequence slots.
            # Small buckets have one slot per token, including empty sequences.
            # An unused trailing token keeps the prefill dispatch; cu_seqlens
            # excludes it, so it cannot read or update any request state.
            q, k, v, g, beta = (
                F.pad(x, (0, 0) * (x.ndim - 2) + (0, 1)) for x in (q, k, v, g, beta)
            )
        wrapper = self.wrappers.get(layer.layer_id)
        if wrapper is None:
            wrapper = self.wrapper_cls(q.device)
            wrapper.plan(self.cu_seqlens)
            # Every layer reads this bucket's one offsets buffer, so fill()
            # refreshes all plans with a single copy.
            if not _share_offsets(wrapper, self.cu_seqlens):
                if not self.planned_wrappers:
                    logger.warning(
                        "FlashInfer KDA plans cannot share one offsets buffer; "
                        "refreshing the plan of every layer in each prefill."
                    )
                self.planned_wrappers.append(wrapper)
            self.wrappers[layer.layer_id] = wrapper
            if FlashInferKDAPrefillGraph._scratch is not None:
                wrapper._impl.workspace.__dict__["_cute_dsl_workspace"] = (
                    FlashInferKDAPrefillGraph._scratch
                )
        checkpoints = {}
        if self.track:
            checkpoints = dict(
                state_checkpoints=h_track,
                checkpoint_cu_starts=self.checkpoint_cu_starts,
                checkpoint_state_indices=self.checkpoint_indices,
                checkpoint_every_n_tokens=64,
            )
        q, k, v, g, beta = contiguous_kda_inputs(q, k, v, g, beta)
        with self.route():
            out = wrapper.run(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                A_log=layer.A_log.reshape(-1).float().contiguous(),
                dt_bias=layer.dt_bias.reshape(-1).float().contiguous(),
                initial_state=ssm_states,
                ssm_state_indices=self.cache_indices,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                lower_bound=layer.lower_bound,
                beta_is_logit=True,
                output=torch.empty_like(q),
                **checkpoints,
            )[0][:, :num_tokens]
        scratch = wrapper._impl.workspace.__dict__.get("_cute_dsl_workspace")
        shared = FlashInferKDAPrefillGraph._scratch
        if scratch is not None and (shared is None or scratch.numel() > shared.numel()):
            FlashInferKDAPrefillGraph._scratch = scratch
        return out
