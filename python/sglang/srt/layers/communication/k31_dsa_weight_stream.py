"""Kimi-K3.1 DSA weight sharding for disaggregated PCP + DCP prefill.

Keep the same head partitions used by CP attention TP on ordinary batches.
During a CP extend, pull one DSA layer at a time into full-head staging.
QKV-A and the indexer are replicated even in normal TP and stay resident.
"""

from __future__ import annotations

import logging
import os
import weakref
from contextlib import ExitStack
from functools import partial

import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.layers.communication.k3_weight_stream import CopyOp, WeightCopyStream
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_model,
    get_parallel,
    get_platform,
)

logger = logging.getLogger(__name__)

_FLAG = "SGLANG_K31_DSA_DWDP"
# Checkpoint loaders feed full tensors to the per-parameter loader. TransferEngine
# writes the local shards directly and acknowledges them after all ranks succeed.
_LOAD_FORMATS = {
    "auto",
    "safetensors",
    "fastsafetensors",
    "pt",
    "npcache",
    "instanttensor",
    "dummy",
}


def create_dsa_weight_stream(config) -> DsaWeightStream | None:
    """Validate the opt-in before replacing any parameter storage."""
    if (
        not envs.SGLANG_K31_DSA_DWDP.get()
        or get_disagg().disaggregation_mode != "prefill"
    ):
        return None

    from sglang.srt.layers.cp.cp_decode_attn_tp import can_defer_cp_decode_attn_tp

    parallel = get_parallel()
    if not (
        get_platform().is_cuda
        and config.dsa_config is not None
        and parallel.enable_prefill_cp
        and parallel.cp_strategy == "interleave"
        and parallel.attn_cp_size == parallel.attn_dcp_size == parallel.tp_size > 1
        and parallel.attn_tp_size == parallel.attn_dp_size == 1
        and not parallel.dcp_replicate_q_proj
        and can_defer_cp_decode_attn_tp()
    ):
        raise ValueError(
            f"{_FLAG} needs Kimi-K3.1 CUDA prefill with interleaved PCP + DCP "
            "(TP == CP == DCP > 1) and --enable-cp-decode-attn-tp"
        )
    model, execution = get_model(), get_exec()
    if model.load_format == "remote_instance":
        if model.remote_instance_weight_loader_backend != "transfer_engine":
            raise ValueError(
                f"{_FLAG} only supports remote weights via transfer_engine"
            )
    elif model.load_format not in _LOAD_FORMATS:
        raise ValueError(f"{_FLAG} does not support load_format={model.load_format!r}")
    if model.is_startup_weight_load_overlap or model.weight_cache_mode != "off":
        raise ValueError(
            f"{_FLAG} requires serial weight loading and --weight-cache-mode off"
        )
    if (
        execution.offload.cpu_offload_gb > 0
        or execution.offload.offload_group_size > 0
        or execution.features.enable_memory_saver
        or execution.features.enable_weights_cpu_backup
    ):
        raise ValueError(
            f"{_FLAG} requires resident GPU shards without weight offload or memory saver"
        )
    return DsaWeightStream(parallel.attn_cp_group, dummy=model.load_format == "dummy")


class _PeerPool:
    """One exportable VMM allocation per CP rank, mapped once at startup."""

    def __init__(self, group, nbytes: int, device_id: int):
        from sglang.srt.utils import cuda_vmm_utils as vmm

        self.group = group
        self.device_id = device_id
        # A seed exposes this allocation directly to the NIC. Query granularity
        # with the same flags as cuMemCreate, including the FABRIC handle.
        seed = get_model().remote_instance_weight_loader_start_seed_via_transfer_engine
        prop = vmm.make_device_allocation_prop(
            device_id, gpu_direct_rdma=seed and vmm.supports_vmm_rdma(device_id)
        )
        gran = vmm.get_allocation_granularity(prop)
        self.size = vmm.align_up(nbytes, gran)
        self._resources = ExitStack()
        self._close = weakref.finalize(self, self._resources.close)
        local = vmm.VmmReservation(
            self.size,
            prop,
            device_id,
            alignment=gran,
        )
        self._resources.callback(local.close)
        self.handle = local.map(0, self.size, retain_handle=True)
        self.storage = vmm.tensor_from_pointer(local.base, nbytes, device_id=device_id)

    def connect(self, layout) -> list[int]:
        from sglang.srt.utils import cuda_vmm_utils as vmm

        rank, world = self.group.rank_in_group, self.group.world_size
        # Raw memcpy plans assume identical slot order, strides and allocation
        # size on every rank. Check this before mapping any peer.
        local = (self.size, layout)
        layouts = [None] * world
        dist.all_gather_object(layouts, local, group=self.group.cpu_group)
        if any(peer != local for peer in layouts):
            raise ValueError(f"{_FLAG} requires matching DSA layouts across CP ranks")
        # All shard writes must have completed before any peer starts reading.
        torch.cuda.synchronize(self.device_id)
        fabric, handles = vmm.exchange_shareable_handles(
            [self.handle], self.group.cpu_group, rank, world
        )
        ptrs = [0] * world
        ptrs[rank] = self.storage.data_ptr()
        try:
            for peer in range(world):
                if peer == rank:
                    continue
                handle = handles[peer, 0]
                ptr = vmm.import_and_map_alloc(
                    handle if fabric else None,
                    None if fabric else handle,
                    self.size,
                    self.device_id,
                    use_fabric=fabric,
                    peer_rank=peer,
                )
                self._resources.callback(
                    vmm.release_mappings, [(ptr, self.size, [(0, self.size)])]
                )
                ptrs[peer] = ptr
        finally:
            if not fabric:
                for fd in handles.values():
                    os.close(fd)
        dist.barrier(group=self.group.cpu_group)
        return ptrs


def _packed_weights(attn):
    """(pool key, owner, attribute, shard axis, tensor in copy order).

    O is column-sharded, so the pool stores O^T. The absorbed K/V tensors
    retain the exact strides produced by post_load_weights by copying their
    contiguous transposes. PCP + DCP always selects MLA, so raw KV-B stays
    local and only the absorbed weights travel.
    """
    yield "q_b_proj", attn.q_b_proj, "weight", 0, attn.q_b_proj.weight.data
    if attn.use_output_gate:
        yield "g_proj", attn.g_proj, "weight", 0, attn.g_proj.weight.data
    yield "o_proj", attn.o_proj, "weight", 1, attn.o_proj.weight.data.t()
    yield "w_kc", attn, "w_kc", 0, attn.w_kc.transpose(1, 2)
    yield "w_vc", attn, "w_vc", 0, attn.w_vc.transpose(1, 2)


def _logical_view(name: str, packed: torch.Tensor) -> torch.Tensor:
    if name in ("o_proj", "w_kc", "w_vc"):
        return packed.transpose(-1, -2)
    return packed


def slot_copy_plan(
    slot: int, rank: int, world: int, sizes: dict[str, int]
) -> list[CopyOp]:
    """Concatenate each weight's contiguous head blocks in CP rank order."""
    ops = []
    base = slot * sum(sizes.values())
    for step in range(1, world + 1):
        peer = (rank + step) % world
        offset = base
        for name, size in sizes.items():
            ops.append(CopyOp(name, peer * size, peer, offset, size))
            offset += size
    return ops


class DsaWeightStream:
    """Own the local shards, a single staging slot and the DSA-only copy stream."""

    def __init__(self, group, *, dummy: bool):
        self.group = group
        self._dummy = dummy
        self._missing = set()
        self._layers = []
        self._copies = None
        self._count = 0

    def shard_layer(self, attn) -> None:
        """Release each layer's full uninitialized projections during construction."""
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        if not (
            attn.use_dsa
            and attn.defer_cp_decode_attn_tp
            and attn.num_heads % self.group.world_size == 0
        ):
            raise ValueError(
                f"{_FLAG} requires DSA heads evenly partitioned across CP ranks"
            )
        axes = {"q_b_proj": 0, "kv_b_proj": 0, "o_proj": 1}
        if attn.use_output_gate:
            axes["g_proj"] = 0
        for name, dim in axes.items():
            linear = getattr(attn, name)
            if (
                type(linear.quant_method) is not UnquantizedLinearMethod
                or linear.weight.dtype not in (torch.bfloat16, torch.float16)
                or not linear.weight.is_cuda
                or not linear.weight.is_contiguous()
                or linear.weight.ndim != 2
                or linear.weight.shape[dim] % self.group.world_size
            ):
                raise ValueError(
                    f"{_FLAG} requires dense CUDA BF16/FP16 {name} at layer {attn.layer_id}"
                )
            self._shard_parameter(linear.weight, (attn.layer_id, name), dim)
        self._layers.append(attn)

    def _shard_parameter(self, param, key, dim):
        full_shape = param.shape
        width = full_shape[dim] // self.group.world_size
        start = self.group.rank_in_group * width
        shape = list(full_shape)
        shape[dim] = width
        param.data = param.new_empty(shape)
        self._missing.add(key)

        def load_shard(param, loaded_weight):
            self.check_reload()
            if loaded_weight.shape != full_shape:
                raise ValueError(
                    f"{_FLAG} expected {full_shape} for {key}, got {loaded_weight.shape}"
                )
            param.data.copy_(loaded_weight.narrow(dim, start, width))
            self._missing.discard(key)

        param.weight_loader = load_shard
        param._remote_instance_loaded = partial(self._missing.discard, key)
        if dim == 1:
            param._remote_instance_packed_transpose = True

    def check_reload(self) -> None:
        if self._copies is not None:
            raise RuntimeError(
                f"{_FLAG} does not support online weight updates or reloads"
            )

    def finish_load(self) -> None:
        """After local KV-B absorption, bind full staging and permanent TP shards."""
        from sglang.srt.layers.cp.cp_decode_attn_tp import get_cp_decode_attn_tp_ctx

        self.check_reload()
        if not self._layers:
            return  # A PP stage can own KDA layers only.
        if self._missing and not self._dummy:
            raise ValueError(f"{_FLAG} missing DSA weights: {sorted(self._missing)}")
        ctx = get_cp_decode_attn_tp_ctx()
        rank, world = self.group.rank_in_group, self.group.world_size
        if (ctx.decode_tp_rank, ctx.decode_tp_size) != (rank, world):
            raise ValueError(
                f"{_FLAG} requires matching attention CP and local TP ranks"
            )
        first = self._layers[0]
        dtype = first.q_b_proj.weight.dtype
        device = first.q_b_proj.weight.device
        shapes = {name: w.shape for name, _, _, _, w in _packed_weights(first)}
        for attn in self._layers:
            layout = {name: w.shape for name, _, _, _, w in _packed_weights(attn)}
            if layout != shapes or any(
                w.device != device or w.dtype != dtype
                for _, _, _, _, w in _packed_weights(attn)
            ):
                raise ValueError(
                    f"{_FLAG} needs a uniform DSA layout, dtype and device"
                )
        sizes = {name: shape.numel() for name, shape in shapes.items()}
        count = len(self._layers)
        elem = dtype.itemsize
        nbytes = count * sum(sizes.values()) * elem
        torch.cuda.empty_cache()
        self._pool = _PeerPool(self.group, nbytes, device.index)
        self._staging = {
            name: torch.empty(
                (world * shape[0], *shape[1:]), dtype=dtype, device=device
            )
            for name, shape in shapes.items()
        }
        self._bind_weights(self._pool.storage.view(dtype), ctx)
        layout = (
            tuple(attn.layer_id for attn in self._layers),
            dtype,
            tuple(shapes.items()),
        )
        self._copies = WeightCopyStream(
            staging=self._staging,
            pool_ptrs=self._pool.connect(layout),
            elem=elem,
            plans=[slot_copy_plan(i, rank, world, sizes) for i in range(count)],
        )
        self._layers.clear()
        self._count = count
        logger.info(
            "K3.1 DSA DWDP: %d layers, CP%d, local pool %.2f GiB, staging %.2f GiB",
            count,
            world,
            self._pool.size / 2**30,
            world * sum(sizes.values()) * elem / 2**30,
        )

    def _bind_weights(self, pool, ctx) -> None:
        offset = 0
        for slot, attn in enumerate(self._layers):
            for name, obj, attr, dim, packed in _packed_weights(attn):
                local = pool.narrow(0, offset, packed.numel()).view_as(packed)
                local.copy_(packed)
                offset += packed.numel()
                full = _logical_view(name, self._staging[name])
                shard = _logical_view(name, local)
                if attr == "weight":
                    # The background seed thread can run while CP swaps .data.
                    # Publish this immutable layer slice, never the staging slot.
                    obj.weight._remote_instance_source = shard
                    obj.weight.data = full
                else:
                    setattr(obj, attr, full)
                ctx.register_local_shard(obj, attr, dim, shard)
            attn._dsa_weight_stream = self
            attn._dsa_weight_slot = slot

    def prefetch_first(self) -> None:
        if self._copies is not None:
            self._copies.prefetch(0)

    def acquire(self, slot: int) -> None:
        self._copies.acquire(slot)

    def prefetch_next(self, slot: int) -> None:
        if slot + 1 < self._count:
            self._copies.prefetch(slot + 1)
