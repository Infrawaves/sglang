"""K3 SP-MoE MNNVL reduce-scatter/all-gather dispatch.

The reduce-scatter folds the pending attention residual into its reduction
epilogue.  The matching all-gather reassembles the token shards after MoE.
Both reuse CustomAllReduceV2's push workspace and fall back as a pair outside
the checked-in GB200/GB300 tuning envelope.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.communication import k3_ar_fusion
from sglang.srt.runtime_context import get_exec, get_parallel

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.distributed.parallel_state import GroupCoordinator

logger = logging.getLogger(__name__)

_HIDDEN_SIZE = 7168
_SUPPORTED_WORLD_SIZES = (4, 8, 16)

# Named persistent symmetric buffers, one per NVLS-aliased tensor. Every rank
# must resolve the same (buffer, offset) for these, which a per-forward
# allocation does not give -- see k3_ar_fusion.symm_buffer.
_O_PROJ = "sp_o_proj"  # TP-partial o_proj output, read by the pull RS
_ALL_GATHER = "sp_all_gather"  # full-batch output of the direct AG
_ATTN_RES_AG = "sp_attn_res_ag"  # ... and of its attention-residual fusion


class _State:
    def __init__(self, group: GroupCoordinator, comm: CustomAllReduceV2):
        self.group = group
        self.comm = comm
        self.gemm_fusion_manager = None
        self.ag_gemm_fusion_manager = None


_STATE: Optional[_State] = None
_CP_STATE: Optional[_State] = None
_INITIALIZED = False
_CP_INITIALIZED = False
_O_PROJ_RESULT_BUFFERS: dict[int, torch.Tensor] = {}


def _probe_state(
    group: GroupCoordinator, a2a_allowed: tuple[str, ...]
) -> Optional[_State]:
    """Build the collective state over ``group``, or None outside its envelope."""
    explicit = envs.SGLANG_K3_SP_COLLECTIVE.is_set()
    if explicit and not envs.SGLANG_K3_SP_COLLECTIVE.get():
        return None

    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.utils.common import get_device_sm

    a2a = get_exec().moe.moe_a2a_backend
    comm = group.ca_comm
    device_sm = get_device_sm()
    is_custom_allreduce = isinstance(comm, CustomAllReduceV2)
    if is_custom_allreduce:
        comm_disabled = comm.disabled
        has_multicast = comm.has_multicast
    else:
        comm_disabled = None
        has_multicast = None
    if (
        device_sm not in (100, 103)
        or group.world_size not in _SUPPORTED_WORLD_SIZES
        or a2a not in a2a_allowed
        or not is_custom_allreduce
        or comm_disabled
        or not has_multicast
    ):
        message = (
            "K3 SP collective requires SM100/SM103, TP4/TP8/TP16, "
            "MegaMoE/DeepEP, and CustomAllReduceV2 with multicast; using NCCL "
            "(sm=%s, world_size=%s, a2a=%s, comm=%s, disabled=%s, "
            "has_multicast=%s)."
            % (
                device_sm,
                group.world_size,
                a2a,
                type(comm).__name__ if comm is not None else None,
                comm_disabled,
                has_multicast,
            )
        )
        (logger.warning if explicit else logger.info)(message)
        return None

    from sglang.kernels.ops.communication import sp_collective

    # Refuse to enable without a checked-in table for this exact device.
    if (
        sp_collective.get_dispatch(
            "reduce_scatter",
            group.world_size,
            _HIDDEN_SIZE,
            1,
            torch.device("cuda"),
        )
        is None
    ):
        (logger.warning if explicit else logger.info)(
            "K3 SP collective has no tuning table for %s; using NCCL.",
            torch.cuda.get_device_name(),
        )
        return None

    sp_collective.register_comm(comm.obj)
    return _State(group, comm)


def _init_state() -> Optional[_State]:
    global _STATE, _INITIALIZED
    if _INITIALIZED:
        return _STATE
    _INITIALIZED = True

    state = _probe_state(get_parallel().attn_tp_group, ("megamoe", "deepep"))
    if state is None:
        return None
    group, comm = state.group, state.comm
    explicit = envs.SGLANG_K3_SP_COLLECTIVE.is_set()

    from sglang.kernels.ops.communication import attn_res_collective

    attn_res_collective.register_comm(comm.obj)
    _STATE = state
    logger.info(
        "K3 SP collective enabled (TP%d, fused RS residual + AG)",
        group.world_size,
    )
    attn_res_enabled = envs.SGLANG_K3_SP_ATTN_RES.get()
    gemm_fusion_enabled = envs.SGLANG_K3_SP_GEMM_FUSION.get()
    if gemm_fusion_enabled:
        # kimi_k3.py on the layer_boundary design does not call the fused
        # AG+qkv_proj / o_proj+RS+prefix_add kernels yet, so the flag must not
        # turn the attention-residual fast path off.
        logger.warning(
            "SGLANG_K3_SP_GEMM_FUSION is set but K3's layer_boundary path does "
            "not use the fused GEMM collectives yet; it has no effect."
        )
    if attn_res_enabled:
        logger.info(
            "K3 SP attention-residual carry enabled "
            "(local agg/bank write + normalized AG)"
        )
    _create_sp_symm_buffers(_STATE)
    if gemm_fusion_enabled:
        from sglang.srt.layers.communication.k3_sp_gemm_fusion import (
            create_ag_gemm_fusion_manager,
            create_gemm_fusion_manager,
        )

        _STATE.gemm_fusion_manager = create_gemm_fusion_manager(group, _HIDDEN_SIZE)
        if _STATE.gemm_fusion_manager is not None:
            logger.info("K3 SP GEMM fusion enabled (o_proj + RS + prefix addition)")
        _STATE.ag_gemm_fusion_manager = create_ag_gemm_fusion_manager(
            group, _HIDDEN_SIZE
        )
        if _STATE.ag_gemm_fusion_manager is not None:
            logger.info("K3 SP AG GEMM fusion enabled (AG + qkv_proj)")
    return _STATE


def _create_sp_symm_buffers(state: _State) -> None:
    names = [_O_PROJ, _ALL_GATHER]
    if envs.SGLANG_K3_SP_ATTN_RES.get():
        names.append(_ATTN_RES_AG)
    for name in names:
        _symm_buffer(state, name, 1, _HIDDEN_SIZE, torch.bfloat16)


def enabled() -> bool:
    return _init_state() is not None


def _init_cp_state() -> Optional[_State]:
    """The same collective over the attention-CP group under CP-TP group
    sharing, where the TP group is the CP group (``attn_cp_group is tp_group``).
    The SP-MoE state above runs over the attention-TP group, which is one rank
    wide there."""
    global _CP_STATE, _CP_INITIALIZED
    if _CP_INITIALIZED:
        return _CP_STATE
    _CP_INITIALIZED = True
    parallel = get_parallel()
    if not parallel.enable_cp_tp_group_sharing:
        return None
    _CP_STATE = _probe_state(parallel.attn_cp_group, ("megamoe", "deepep", "none"))
    if _CP_STATE is not None:
        logger.info(
            "K3 SP collective enabled for attention CP (CP%d, fused RS residual)",
            _CP_STATE.group.world_size,
        )
    return _CP_STATE


def cp_enabled() -> bool:
    return _init_cp_state() is not None


def install_o_proj_wrapper(o_proj) -> None:
    state = _init_state()
    manager = state.gemm_fusion_manager
    if manager is not None and not manager.supports(o_proj):
        manager = None
    native_o_proj_forward = o_proj.forward

    def forward(x, *args, **kwargs):
        if manager is not None and not args:
            fused_output = manager.try_fused_o_proj(o_proj, x, **kwargs)
            if fused_output is not None:
                return fused_output

        # v0.5.22 dropped the padded-row override (attention runs on all rows).
        output_rows = x.shape[0]
        if requires_symmetric_rs(output_rows, x.device, x.element_size()):
            output = get_o_proj_output_buffer(output_rows, x.dtype, o_proj.output_size)
            result = native_o_proj_forward(
                x, *args, output_tensor=output[: x.shape[0]], **kwargs
            )
            register_o_proj_output(result[0], output)
            return result
        return native_o_proj_forward(x, *args, **kwargs)

    o_proj.forward = forward


def o_proj_fusion_call(prefix_sum, num_global_tokens: int):
    state = _STATE
    if state is None or state.gemm_fusion_manager is None:
        return nullcontext(None)
    from sglang.srt.layers.communication.k3_sp_gemm_fusion import (
        use_o_proj_fusion_call,
    )

    return use_o_proj_fusion_call(prefix_sum, num_global_tokens)


def install_qkv_proj_wrapper(qkv_proj) -> bool:
    state = _init_state()
    manager = None if state is None else state.ag_gemm_fusion_manager
    if manager is None or not manager.register(qkv_proj):
        return False
    native_qkv_proj_forward = qkv_proj.forward

    def forward(x, *args, **kwargs):
        if not args and not kwargs:
            fused_output = manager.try_fused_qkv_proj(x)
            if fused_output is not None:
                return fused_output
        return native_qkv_proj_forward(x, *args, **kwargs)

    qkv_proj.forward = forward
    return True


def qkv_proj_fusion_call(fused_output):
    from sglang.srt.layers.communication.k3_sp_gemm_fusion import (
        use_qkv_proj_fusion_output,
    )

    return use_qkv_proj_fusion_output(fused_output)


def ag_qkv_proj_input(qkv_proj, num_shard_tokens: int) -> Optional[torch.Tensor]:
    state = _STATE
    if state is None or state.ag_gemm_fusion_manager is None:
        return None
    return state.ag_gemm_fusion_manager.local_input_shard(qkv_proj, num_shard_tokens)


def ag_qkv_proj(qkv_proj, local_input: torch.Tensor):
    return _STATE.ag_gemm_fusion_manager.fused_qkv_proj(qkv_proj, local_input)


def prepare_gemm_fusion() -> None:
    state = _STATE
    if state is None:
        return
    # Both allocate symmetric memory collectively; keep the order on every rank.
    managers = [
        manager
        for manager in (state.gemm_fusion_manager, state.ag_gemm_fusion_manager)
        if manager is not None
    ]
    if not managers:
        return
    from sglang.srt.runtime_context import max_prefill_buffer_tokens

    for manager in managers:
        manager.prepare(max_prefill_buffer_tokens())


def _symm_buffer(
    state: _State, name: str, rows: int, width: int, dtype: torch.dtype
) -> torch.Tensor:
    """Named persistent symmetric buffer over the group this module reduces on."""
    return k3_ar_fusion.symm_buffer(
        name, rows, width, dtype, group_name=state.group.cpu_group.group_name
    )


def requires_symmetric_rs(
    num_tokens: int, device: torch.device, element_size: int
) -> bool:
    """Whether standalone or fused RS reads o_proj through its NVLS alias."""
    state = _init_state()
    if state is None:
        return False
    from sglang.kernels.ops.communication import sp_collective

    dispatch = sp_collective.get_dispatch(
        "reduce_scatter",
        state.group.world_size,
        _HIDDEN_SIZE,
        num_tokens,
        device,
        element_size=element_size,
        max_push_size=state.comm.max_push_size,
    )
    if dispatch is not None and dispatch.strategy == "pull":
        return True
    if not envs.SGLANG_K3_SP_ATTN_RES.get():
        return False
    fusion = sp_collective.get_fusion_dispatch(
        "reduce_scatter_attn_res",
        state.group.world_size,
        _HIDDEN_SIZE,
        num_tokens,
        device,
    )
    return fusion is not None and fusion.strategy == "fused_pull"


def get_o_proj_output_buffer(
    num_tokens: int, dtype: torch.dtype, hidden_size: int = _HIDDEN_SIZE
) -> torch.Tensor:
    """Persistent symmetric storage for a TP-partial o_proj output."""
    state = _init_state()
    assert state is not None, "K3 SP collective is not initialized"
    return _symm_buffer(state, _O_PROJ, num_tokens, hidden_size, dtype)


def register_o_proj_output(result: torch.Tensor, output: torch.Tensor) -> None:
    """Associate a model-visible o_proj result/view with its symmetric backing."""
    if (
        result.ndim != output.ndim
        or result.shape[1:] != output.shape[1:]
        or result.shape[0] > output.shape[0]
        or result.dtype != output.dtype
    ):
        raise RuntimeError(
            "K3 o_proj result does not match its persistent symmetric output"
        )
    _O_PROJ_RESULT_BUFFERS[result.data_ptr()] = output


def _resolve_symmetric_o_proj_input(tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Recover the persistent o_proj buffer if a model wrapper rebound its view.

    The second element is 0 when neither is symmetric, and the caller falls back.
    """
    input_mc_ptr = k3_ar_fusion.find_mc_ptr(tensor)
    if input_mc_ptr is not None:
        return tensor, input_mc_ptr
    output = _O_PROJ_RESULT_BUFFERS.get(tensor.data_ptr())
    if output is None:
        return tensor, 0
    return output, k3_ar_fusion.find_mc_ptr(output) or 0


def _eligible(
    state: _State,
    tensor: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
) -> bool:
    if (
        tensor.dtype != torch.bfloat16
        or not tensor.is_contiguous()
        or tensor.ndim != 2
        or tensor.shape[1] != _HIDDEN_SIZE
        or tensor.shape[0] <= 0
        or tensor.shape[0] % state.group.world_size != 0
    ):
        return False
    if residual is not None:
        local_shape = (tensor.shape[0] // state.group.world_size, tensor.shape[1])
        if (
            residual.shape not in (tensor.shape, local_shape)
            or residual.dtype != tensor.dtype
            or not residual.is_contiguous()
        ):
            return False
    # Note(ajit283): Push capacity participates in dispatch selection so an
    # oversized push can advance to a tuned pull/direct configuration.
    return True


def reduce_scatter_res(
    tensor: torch.Tensor, residual: Optional[torch.Tensor]
) -> Optional[torch.Tensor]:
    """Return a fused local shard, or None when the NCCL fallback should run."""
    return _reduce_scatter_res_with(_init_state(), tensor, residual)


def reduce_scatter_res_cp(
    tensor: torch.Tensor, residual: Optional[torch.Tensor]
) -> Optional[torch.Tensor]:
    """``reduce_scatter_res`` over the attention-CP group (CP-TP group sharing)."""
    return _reduce_scatter_res_with(_init_cp_state(), tensor, residual)


def _reduce_scatter_res_with(
    state: Optional[_State],
    tensor: torch.Tensor,
    residual: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    if state is None or not _eligible(state, tensor, residual):
        return None
    from sglang.kernels.ops.communication import sp_collective

    dispatch = sp_collective.get_dispatch(
        "reduce_scatter",
        state.group.world_size,
        tensor.shape[1],
        tensor.shape[0],
        tensor.device,
        element_size=tensor.element_size(),
        max_push_size=state.comm.max_push_size,
    )
    if dispatch is None:
        return None
    output = torch.empty(
        (tensor.shape[0] // state.group.world_size, tensor.shape[1]),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    if dispatch.strategy == "push":
        return sp_collective.reduce_scatter_res(
            state.group.world_size,
            tensor,
            output,
            residual,
            tuning=dispatch.tuning,
        )
    if dispatch.strategy == "pull":
        tensor, input_mc_ptr = _resolve_symmetric_o_proj_input(tensor)
        if input_mc_ptr == 0:
            logger.warning("K3 pull RS input is not symmetric; using NCCL.")
            return None
        return sp_collective.reduce_scatter_pull(
            state.group.world_size,
            tensor,
            output,
            residual,
            input_mc_ptr=input_mc_ptr,
            tuning=dispatch.tuning,
        )
    raise AssertionError(f"unknown K3 reduce-scatter strategy: {dispatch.strategy}")


def reduce_scatter_attn_res(
    tensor: torch.Tensor,
    residual: Optional[torch.Tensor],
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    nvb: int,
    eps: float,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Fused NVLS pull RS + local residual + attention-residual aggregation."""
    state = _init_state()
    if (
        state is None
        or not envs.SGLANG_K3_SP_ATTN_RES.get()
        or not _eligible(state, tensor, residual)
    ):
        return None
    local_tokens = tensor.shape[0] // state.group.world_size
    if (
        bank.shape[0] != local_tokens
        or bank.ndim != 3
        or bank.shape[2] != _HIDDEN_SIZE
        or not bank.is_contiguous()
        or cw.shape != (_HIDDEN_SIZE,)
        or ow.shape != (_HIDDEN_SIZE,)
    ):
        return None
    from sglang.kernels.ops.communication import attn_res_collective, sp_collective

    dispatch = sp_collective.get_fusion_dispatch(
        "reduce_scatter_attn_res",
        state.group.world_size,
        tensor.shape[1],
        tensor.shape[0],
        tensor.device,
    )
    if dispatch is None or dispatch.strategy != "fused_pull":
        return None
    tensor, input_mc_ptr = _resolve_symmetric_o_proj_input(tensor)
    if input_mc_ptr == 0:
        logger.warning("K3 fused pull RS input is not symmetric; using separate path.")
        return None
    normed = torch.empty(
        (local_tokens, tensor.shape[1]), dtype=tensor.dtype, device=tensor.device
    )
    prefix = torch.empty_like(normed)
    attn_res_collective.attn_res_fused_pull_rs(
        state.group.world_size,
        tensor,
        residual,
        bank,
        cw,
        ow,
        normed,
        prefix,
        nvb,
        eps,
        input_mc_ptr=input_mc_ptr,
        max_blocks=dispatch.max_blocks,
    )
    return normed, prefix


def all_gather(tensor: torch.Tensor) -> Optional[torch.Tensor]:
    """Return the reassembled full batch, or None for the NCCL fallback."""
    state = _init_state()
    if state is None:
        return None
    global_tokens = tensor.shape[0] * state.group.world_size
    if (
        tensor.dtype != torch.bfloat16
        or not tensor.is_contiguous()
        or tensor.ndim != 2
        or tensor.shape[1] != _HIDDEN_SIZE
        or tensor.shape[0] <= 0
    ):
        return None
    from sglang.kernels.ops.communication import sp_collective

    dispatch = sp_collective.get_dispatch(
        "all_gather",
        state.group.world_size,
        tensor.shape[1],
        global_tokens,
        tensor.device,
        element_size=tensor.element_size(),
        max_push_size=state.comm.max_push_size,
    )
    if dispatch is None:
        return None
    output_shape = (global_tokens, tensor.shape[1])
    if dispatch.strategy == "push":
        output = torch.empty(output_shape, dtype=tensor.dtype, device=tensor.device)
        return sp_collective.all_gather(
            state.group.world_size,
            tensor,
            output,
            tuning=dispatch.tuning,
        )
    if dispatch.strategy == "direct":
        output = _symm_buffer(
            state, _ALL_GATHER, global_tokens, tensor.shape[1], tensor.dtype
        )
        return sp_collective.all_gather_direct(
            state.group.world_size,
            tensor,
            output,
            output_mc_ptr=k3_ar_fusion.get_mc_ptr(output),
            tuning=dispatch.tuning,
        )
    raise AssertionError(f"unknown K3 all-gather strategy: {dispatch.strategy}")


def attn_res_all_gather(
    prefix: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    nvb: int,
    eps: float,
    *,
    write_prefix: bool = False,
) -> Optional[torch.Tensor]:
    """Fused local attention-residual aggregation + direct multicast AG."""
    state = _init_state()
    if (
        state is None
        or not envs.SGLANG_K3_SP_ATTN_RES.get()
        or prefix.dtype != torch.bfloat16
        or not prefix.is_contiguous()
        or prefix.ndim != 2
        or prefix.shape[1] != _HIDDEN_SIZE
        or prefix.shape[0] <= 0
        or bank.ndim != 3
        or bank.shape[0] != prefix.shape[0]
        or bank.shape[2] != _HIDDEN_SIZE
        or not bank.is_contiguous()
        or cw.shape != (_HIDDEN_SIZE,)
        or ow.shape != (_HIDDEN_SIZE,)
    ):
        return None
    from sglang.kernels.ops.communication import attn_res_collective, sp_collective

    global_tokens = prefix.shape[0] * state.group.world_size
    dispatch = sp_collective.get_fusion_dispatch(
        "attn_res_all_gather",
        state.group.world_size,
        prefix.shape[1],
        global_tokens,
        prefix.device,
    )
    if dispatch is None or dispatch.strategy != "fused_direct":
        return None
    output = _symm_buffer(
        state, _ATTN_RES_AG, global_tokens, prefix.shape[1], prefix.dtype
    )
    attn_res_collective.attn_res_fused_direct_ag(
        state.group.world_size,
        prefix,
        bank,
        cw,
        ow,
        output,
        nvb,
        eps,
        output_mc_ptr=k3_ar_fusion.get_mc_ptr(output),
        max_blocks=dispatch.max_blocks,
        write_prefix=write_prefix,
    )
    return output
