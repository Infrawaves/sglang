"""Kimi-K3 shared-expert weight streaming over the shared-expert TP subgroup.

Each rank keeps its TP shard of every MoE layer's shared MLP in one CUDA IPC
pool. Before a layer's shared MLP runs, every rank's shard of that layer is
pulled (copy engine: no SMs, no NCCL) into one full-width staging weight, so
the shared MLP runs on the rank-local rows exactly as in TP1 and needs no
activation all-gather / reduce-scatter inside the MoE block. That block is
where MegaMoE leaves ~2 SMs free, so nothing on a side stream progresses
there; the weights are static, so their copy can run in the attention block
instead. Memory: the pool holds the same shards as plain shared-expert TP,
plus one layer of full-width staging.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import List, Optional

import torch
import torch.distributed as dist

from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from sglang.srt.layers.communication.k3_weight_stream import CopyOp, WeightCopyStream

logger = logging.getLogger(__name__)

_GATE_UP = "gate_up"
_DOWN = "down"


WEIGHT_STREAM_OFF = "off"
# Stream when the layers and the subgroup allow it, else keep activations.
WEIGHT_STREAM_AUTO = "auto"
# Stream or fail at load.
WEIGHT_STREAM_ON = "on"


def weight_stream_policy(*, disaggregation_mode: str, env_value: Optional[bool]) -> str:
    """Shared-expert TP mode per PD role.

    Prefill pulls the weights: its row count makes the per-layer activation
    AG/RS cost more than the fixed weight copy. Decode pulls the activations:
    a few rows per step move far fewer bytes than a full layer of weights, and
    the staging copy would not hide behind the short decode attention. The
    env var (None when unset) forces the choice on prefill and on non-PD
    servers; decode ignores it."""
    if disaggregation_mode == "decode":
        return WEIGHT_STREAM_OFF
    if env_value is None:
        return (
            WEIGHT_STREAM_AUTO
            if disaggregation_mode == "prefill"
            else WEIGHT_STREAM_OFF
        )
    return WEIGHT_STREAM_ON if env_value else WEIGHT_STREAM_OFF


def slot_copy_plan(
    *, slot: int, rank: int, world_size: int, shard: int, hidden: int
) -> List[CopyOp]:
    """1D contiguous copies assembling one layer's full-width weights on ``rank``
    from every rank's pool.

    A pool slot is [gate_r (shard, hidden) | up_r (shard, hidden) | down_r^T
    (shard, hidden)]. Staging is: gate_up (2*full, hidden), down_T (full,
    hidden). All three pulls per rank use contiguous memcpy operations."""
    block = shard * hidden
    base = slot * 3 * block
    full = shard * world_size
    ops = []
    # Peers first, rotated so the ranks do not all pull from the same pool at
    # once; the local copies last.
    for step in range(1, world_size + 1):
        src_rank = (rank + step) % world_size
        # 1) gate_r -> staging_gate_up[r*shard : (r+1)*shard, :]
        ops.append(
            CopyOp(
                dst=_GATE_UP,
                dst_offset=src_rank * block,
                src_rank=src_rank,
                src_offset=base,
                count=block,
            )
        )
        # 2) up_r -> staging_gate_up[full + r*shard : full + (r+1)*shard, :]
        ops.append(
            CopyOp(
                dst=_GATE_UP,
                dst_offset=(full + src_rank * shard) * hidden,
                src_rank=src_rank,
                src_offset=base + block,
                count=block,
            )
        )
        # 3) down_r^T (shard, hidden) -> staging_down_T[r*shard : (r+1)*shard, :]
        ops.append(
            CopyOp(
                dst=_DOWN,
                dst_offset=src_rank * block,
                src_rank=src_rank,
                src_offset=base + 2 * block,
                count=block,
            )
        )
    return ops


class _DeviceBuffer:
    """Exposes a raw cudaMalloc pointer to torch.as_tensor."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "strides": None,
            "version": 3,
        }


class SharedWeightStream:
    """IPC pool, staging weights and copy stream for the shared MLPs of every
    local MoE layer; slot i is the i-th such layer in forward order."""

    def __init__(
        self,
        *,
        mlps: List[torch.nn.Module],
        cpu_group: dist.ProcessGroup,
        rank: int,
        world_size: int,
    ):
        from sglang.srt.distributed.parallel_state import in_the_same_node_as

        if not all(in_the_same_node_as(cpu_group, source_rank=0)):
            raise ValueError(
                "SGLANG_K3_SHARED_EXPERTS_WEIGHT_STREAM needs the shared-expert "
                "TP subgroup on one node (CUDA IPC)."
            )
        hidden, shard = mlps[0].down_proj.weight.shape
        dtype = mlps[0].down_proj.weight.dtype
        device = mlps[0].down_proj.weight.device
        for mlp in mlps:
            gate_up = mlp.gate_up_proj.weight
            down = mlp.down_proj.weight
            if (
                gate_up.shape != (2 * shard, hidden)
                or down.shape != (hidden, shard)
                or gate_up.dtype != dtype
                or down.dtype != dtype
            ):
                raise ValueError(
                    "Shared-expert weight streaming needs identical dense "
                    "shared MLP shards in every MoE layer."
                )

        self._lib = CudaRTLibrary()
        block = shard * hidden
        elem = torch.empty((), dtype=dtype).element_size()
        nbytes = 3 * block * len(mlps) * elem
        pool_ptr = self._lib.cudaMalloc(nbytes)
        pool = torch.as_tensor(_DeviceBuffer(pool_ptr.value, nbytes), device=device)
        pool = pool.view(dtype)
        # The pool replaces the module parameters, so the activation path and
        # weight reloads keep working on the same storage.
        for slot, mlp in enumerate(mlps):
            base = slot * 3 * block
            gate_up = pool[base : base + 2 * block].view(2 * shard, hidden)
            down_t = pool[base + 2 * block : base + 3 * block].view(shard, hidden)
            gate_up.copy_(mlp.gate_up_proj.weight.data)
            down_t.copy_(mlp.down_proj.weight.data.t())
            mlp.gate_up_proj.weight.data = gate_up
            mlp.down_proj.weight.data = down_t.t()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        handle = self._lib.cudaIpcGetMemHandle(pool_ptr)
        handles = [None] * world_size
        dist.all_gather_object(handles, handle, group=cpu_group)
        pool_ptrs = [
            pool_ptr.value if r == rank else self._lib.cudaIpcOpenMemHandle(h).value
            for r, h in enumerate(handles)
        ]

        full = shard * world_size
        staging = {
            _GATE_UP: torch.empty((2 * full, hidden), dtype=dtype, device=device),
            _DOWN: torch.empty((full, hidden), dtype=dtype, device=device),
        }
        # Stand-ins for the linear layers: gate_up uses quant_method.apply;
        # down is pre-transposed to (full, hidden) for direct torch.mm(act, down_T).
        self._gate_up = SimpleNamespace(weight=staging[_GATE_UP])
        self._down = SimpleNamespace(weight=staging[_DOWN])
        self._copies = WeightCopyStream(
            staging=staging,
            pool_ptrs=pool_ptrs,
            elem=elem,
            plans=[
                slot_copy_plan(
                    slot=slot,
                    rank=rank,
                    world_size=world_size,
                    shard=shard,
                    hidden=hidden,
                )
                for slot in range(len(mlps))
            ],
        )
        logger.info(
            "K3 shared-expert weight streaming: %d layers, pool %.2f GiB, "
            "staging %.2f GiB, per-layer copy graphs %s",
            len(mlps),
            nbytes / 2**30,
            3 * full * hidden * elem / 2**30,
            "on" if self._copies.has_graphs else "off",
        )

    def prefetch(self, slot: Optional[int]) -> None:
        self._copies.prefetch(slot)

    def acquire(self, slot: int) -> None:
        self._copies.acquire(slot)

    def forward(self, mlp: torch.nn.Module, hidden_states: torch.Tensor):
        """Full-width shared MLP on the staged weights (call after acquire)."""
        gate_up = mlp.gate_up_proj.quant_method.apply(
            layer=self._gate_up, x=hidden_states
        )
        act = mlp.act_fn(gate_up)
        act_2d = act if act.ndim == 2 else act.reshape(-1, act.shape[-1])
        bias = getattr(mlp.down_proj, "bias", None)
        if bias is None:
            out = torch.mm(act_2d, self._down.weight)
        else:
            out = torch.addmm(bias, act_2d, self._down.weight)
        return out if act.ndim == 2 else out.reshape(*act.shape[:-1], out.shape[-1])
