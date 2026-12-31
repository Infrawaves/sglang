"""Kimi-K3 / K3.1 decoupled Dense DWDP weight streaming (FABRIC VMM / CUDA IPC).

Shards replicated TP1 dense weights across ranks along dim 0 into one
contiguous VMM pool per rank (1 FABRIC handle per rank across MNNVL nodes, or
POSIX fd fallback on a single host) and pulls each layer's full-width weights
into fixed-address ping-pong staging buffers on a single copy stream using 1D
``cudaMemcpyAsync`` + per-layer Copy CUDA Graphs.

Scopes are independently toggleable via ``SGLANG_K3_DENSE_DWDP``:
  - ``off``    : disabled
  - ``attn``   : attention dense projections only (KDA / MLA)
  - ``shared`` : MoE shared-expert MLP weights only (replicated TP1)
  - ``all``    : both ``attn`` and ``shared`` share one VMM pool (1 handle/rank)
                 and one ``_copy_stream``
"""

from __future__ import annotations

import ctypes
import logging
import os
import weakref
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

import msgspec
import torch
import torch.distributed as dist

from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    get_current_capture,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)

try:
    from cuda.bindings import runtime as _cuda_rt
except ImportError:
    _cuda_rt = None

logger = logging.getLogger(__name__)

STAGE_ATTN = "attn"
STAGE_SHARED = "shared"
ALL_DENSE_DWDP_SCOPES: FrozenSet[str] = frozenset({STAGE_ATTN, STAGE_SHARED})

# 256-byte alignment keeps every tensor slice safe for 16B vectorized loads,
# Tensor Core TMA descriptors, and cuBLAS / CuteDSL alignment constraints.
DEFAULT_WEIGHT_ALIGNMENT = 256
# cudaMemcpyDefault: direction inferred from UVA pointers (D2D or P2P).
_CUDA_MEMCPY_DEFAULT = 4
# cudaStreamCaptureStatusNone.
_CUDA_STREAM_CAPTURE_STATUS_NONE = 0


def parse_dense_dwdp_scopes(raw: Optional[str]) -> FrozenSet[str]:
    """Parse ``SGLANG_K3_DENSE_DWDP`` into a subset of ``{'attn', 'shared'}``.

    Accepted values (case-insensitive):
      - ``off`` / ``none`` / ``0`` / ``false`` / ``""`` -> empty set
      - ``attn`` -> ``{'attn'}``
      - ``shared`` -> ``{'shared'}``
      - ``all`` / ``1`` / ``true`` -> ``{'attn', 'shared'}``
      - comma-separated combination such as ``attn,shared``
    """
    if raw is None:
        return frozenset()
    text = raw.strip().lower()
    if text in ("", "off", "none", "0", "false"):
        return frozenset()
    if text in ("all", "1", "true"):
        return ALL_DENSE_DWDP_SCOPES
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        return frozenset()
    scopes = set()
    for part in parts:
        if part == "all":
            scopes.update(ALL_DENSE_DWDP_SCOPES)
        elif part in ALL_DENSE_DWDP_SCOPES:
            scopes.add(part)
        else:
            raise ValueError(
                f"Invalid SGLANG_K3_DENSE_DWDP scope {part!r} in {raw!r}; "
                "expected 'off', 'attn', 'shared', 'all', or comma-separated "
                "combinations of 'attn' and 'shared'."
            )
    return frozenset(scopes)


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _same_capture_session(
    pending_tok: Optional[tuple], current_ctx: Optional[tuple]
) -> bool:
    """Return True iff ``pending_tok`` and ``current_ctx`` belong to the same
    live CUDA graph capture session (same BreakableCUDAGraphCapture instance or
    same full-graph CUDA capture ID)."""
    if pending_tok is None or current_ctx is None:
        return False
    if pending_tok[0] != current_ctx[0]:
        return False
    if pending_tok[0] == "breakable":
        pending_cap = pending_tok[1]()
        current_cap = current_ctx[1]()
        return pending_cap is not None and pending_cap is current_cap
    return pending_tok[1] == current_ctx[1]


class DenseWeightSpec(msgspec.Struct, frozen=True):
    """Metadata for one 2D contiguous dense weight registered in the pool."""

    layer_idx: int
    stage: str
    name: str
    rows: int
    cols: int
    elem_size: int

    @property
    def nbytes(self) -> int:
        return self.rows * self.cols * self.elem_size


class DenseCopyOp(msgspec.Struct, frozen=True):
    """One 1D contiguous byte copy from ``pool_ptrs[src_rank]`` into staging."""

    dst_offset: int
    src_rank: int
    src_offset: int
    nbytes: int


class DenseLayoutPlan(msgspec.Struct, frozen=True):
    """Deterministic pool layout, ping-pong staging sizes, and 1D copy plans."""

    pool_bytes: int
    stage_staging_bytes: Dict[str, int]
    stage_layer_slots: Dict[str, Dict[int, int]]
    pool_offsets: Dict[Tuple[int, str, str], int]
    staging_offsets: Dict[Tuple[int, str, str], int]
    copy_plans: Dict[Tuple[str, int], List[DenseCopyOp]]


def build_dense_layout_plan(
    specs: Sequence[DenseWeightSpec],
    *,
    rank: int,
    world_size: int,
    alignment: int = DEFAULT_WEIGHT_ALIGNMENT,
) -> DenseLayoutPlan:
    """Build the single-pool byte layout and per-(stage, layer) 1D copy plans.

    Every registered weight ``(rows, cols)`` is partitioned uniformly along
    dim 0 into ``world_size`` contiguous shards of ``rows // world_size`` rows.
    All registered stages (``attn``, ``shared``, or both) share the same
    contiguous per-rank pool so only one VMM/FABRIC handle is exported per rank.
    Each active stage receives its own ping-pong staging size (max layer bytes
    across that stage).
    """
    if world_size < 2:
        raise ValueError(f"Dense DWDP requires world_size >= 2, got {world_size}")
    if not (0 <= rank < world_size):
        raise ValueError(f"rank {rank} out of range [0, {world_size})")
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a positive power of two, got {alignment}")
    if not specs:
        raise ValueError("Dense DWDP requires at least one registered weight spec")

    seen_keys = set()
    by_stage_layer: Dict[Tuple[str, int], List[DenseWeightSpec]] = {}
    stage_layers: Dict[str, List[int]] = {}
    for spec in specs:
        if spec.stage not in ALL_DENSE_DWDP_SCOPES:
            raise ValueError(f"Unsupported dense DWDP stage: {spec.stage!r}")
        if spec.rows <= 0 or spec.cols <= 0 or spec.elem_size <= 0:
            raise ValueError(f"Invalid weight spec dimensions: {spec}")
        if spec.rows % world_size != 0:
            raise ValueError(
                f"Weight {(spec.layer_idx, spec.stage, spec.name)} rows "
                f"({spec.rows}) must be divisible by world_size ({world_size})"
            )
        key = (spec.layer_idx, spec.stage, spec.name)
        if key in seen_keys:
            raise ValueError(f"Duplicate dense DWDP weight key: {key}")
        seen_keys.add(key)
        sl = (spec.stage, spec.layer_idx)
        if sl not in by_stage_layer:
            by_stage_layer[sl] = []
            stage_layers.setdefault(spec.stage, []).append(spec.layer_idx)
        by_stage_layer[sl].append(spec)

    # Sort layer order per stage so ping-pong slot assignment follows forward order.
    stage_layer_slots: Dict[str, Dict[int, int]] = {}
    for stage, layers in stage_layers.items():
        ordered = sorted(layers)
        stage_layer_slots[stage] = {li: idx for idx, li in enumerate(ordered)}

    pool_cursor = 0
    pool_offsets: Dict[Tuple[int, str, str], int] = {}
    staging_offsets: Dict[Tuple[int, str, str], int] = {}
    stage_staging_bytes: Dict[str, int] = {}
    copy_plans: Dict[Tuple[str, int], List[DenseCopyOp]] = {}

    # Deterministic iteration: stage order then forward layer order.
    for stage in sorted(stage_layers.keys()):
        max_stage_bytes = 0
        for layer_idx in sorted(stage_layers[stage]):
            layer_specs = by_stage_layer[(stage, layer_idx)]
            stage_cursor = 0
            for spec in layer_specs:
                key = (spec.layer_idx, spec.stage, spec.name)
                shard_bytes = spec.nbytes // world_size

                pool_cursor = _align_up(pool_cursor, alignment)
                pool_offsets[key] = pool_cursor
                pool_cursor += shard_bytes

                stage_cursor = _align_up(stage_cursor, alignment)
                staging_offsets[key] = stage_cursor
                stage_cursor += spec.nbytes

            stage_total = _align_up(stage_cursor, alignment)
            if stage_total > max_stage_bytes:
                max_stage_bytes = stage_total

            # Ring-rotated peers first to avoid NVSwitch incast; local copies last.
            ops: List[DenseCopyOp] = []
            for step in range(1, world_size + 1):
                src_rank = (rank + step) % world_size
                for spec in layer_specs:
                    key = (spec.layer_idx, spec.stage, spec.name)
                    shard_bytes = spec.nbytes // world_size
                    ops.append(
                        DenseCopyOp(
                            dst_offset=staging_offsets[key] + src_rank * shard_bytes,
                            src_rank=src_rank,
                            src_offset=pool_offsets[key],
                            nbytes=shard_bytes,
                        )
                    )
            copy_plans[(stage, layer_idx)] = ops

        stage_staging_bytes[stage] = max_stage_bytes

    pool_bytes = _align_up(pool_cursor, alignment)
    return DenseLayoutPlan(
        pool_bytes=pool_bytes,
        stage_staging_bytes=stage_staging_bytes,
        stage_layer_slots=stage_layer_slots,
        pool_offsets=pool_offsets,
        staging_offsets=staging_offsets,
        copy_plans=copy_plans,
    )


class FabricWeightPool:
    """Single contiguous per-rank VMM pool exported across ranks (1 handle/rank).

    Uses ``CU_MEM_HANDLE_TYPE_FABRIC`` whenever available (required across
    MNNVL nodes with ``nvidia-imex``), and automatically falls back to POSIX
    file descriptors over UNIX domain sockets on a single host.
    """

    def __init__(
        self,
        *,
        pool_bytes: int,
        device_id: int,
        cpu_group: dist.ProcessGroup,
        rank: int,
        world_size: int,
        gpu_direct_rdma: bool = False,
    ) -> None:
        from sglang.srt.utils.cuda_vmm_utils import (
            VmmReservation,
            align_up,
            get_allocation_granularity,
            make_device_allocation_prop,
            tensor_from_pointer,
        )

        self._device_id = int(device_id)
        self._cpu_group = cpu_group
        self._rank = int(rank)
        self._world_size = int(world_size)
        self._pool_bytes = int(pool_bytes)

        self._prop = make_device_allocation_prop(
            self._device_id, gpu_direct_rdma=gpu_direct_rdma
        )
        granularity = get_allocation_granularity(self._prop)
        self._granularity = granularity
        self._phys_size = align_up(max(self._pool_bytes, 1), granularity)

        self._local_res: Optional[VmmReservation] = None
        self._peer_reservations: List[VmmReservation] = []
        self._imported_handles: List[int] = []
        self._pool_ptrs: List[int] = []
        self._use_fabric: bool = False
        self._closed: bool = False

        local_res = VmmReservation(
            self._phys_size,
            self._prop,
            self._device_id,
            alignment=granularity,
        )
        self._local_res = local_res
        try:
            self._local_handle = int(
                local_res.map(0, self._phys_size, retain_handle=True)
            )
            self._local_view = tensor_from_pointer(
                local_res.base,
                self._pool_bytes,
                shape=(self._pool_bytes,),
                dtype=torch.uint8,
                device_id=self._device_id,
            )
        except Exception:
            self.close()
            raise

    @property
    def local_view(self) -> torch.Tensor:
        return self._local_view

    @property
    def phys_size(self) -> int:
        return self._phys_size

    @property
    def use_fabric(self) -> bool:
        return self._use_fabric

    @property
    def pool_ptrs(self) -> List[int]:
        return self._pool_ptrs

    def exchange_and_map_peers(self) -> List[int]:
        """Publish this rank's single pool handle and map every peer's pool."""
        from sglang.srt.utils.cuda_vmm_utils import (
            VmmReservation,
            exchange_shareable_handles,
            import_peer_handle,
        )

        # Ensure all local shard writes are visible before peers read via NVLink.
        torch.cuda.synchronize(self._device_id)

        use_fabric, peer_handles = exchange_shareable_handles(
            [self._local_handle],
            self._cpu_group,
            self._rank,
            self._world_size,
        )
        self._use_fabric = use_fabric

        ptrs = [0] * self._world_size
        ptrs[self._rank] = self._local_res.base
        try:
            for peer_rank in range(self._world_size):
                if peer_rank == self._rank:
                    continue
                raw = peer_handles[(peer_rank, 0)]
                imported_h = import_peer_handle(
                    raw if use_fabric else None,
                    None if use_fabric else raw,
                    use_fabric=use_fabric,
                    peer_rank=peer_rank,
                )
                self._imported_handles.append(int(imported_h))
                peer_res = VmmReservation(
                    self._phys_size,
                    self._prop,
                    self._device_id,
                    alignment=self._granularity,
                )
                try:
                    peer_res.map_existing(0, self._phys_size, int(imported_h))
                except Exception:
                    peer_res.close(release_handles=False)
                    raise
                self._peer_reservations.append(peer_res)
                ptrs[peer_rank] = peer_res.base
        except Exception:
            self.close()
            raise
        finally:
            if not use_fabric:
                for fd in peer_handles.values():
                    try:
                        os.close(fd)
                    except OSError:
                        pass

        self._pool_ptrs = ptrs
        dist.barrier(group=self._cpu_group)
        return self._pool_ptrs

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        from cuda.bindings import driver as cuda
        from sglang.srt.utils.cuda_vmm_utils import check_drv

        for res in self._peer_reservations:
            try:
                res.close(release_handles=False)
            except Exception:
                logger.warning("Failed to close peer VMM reservation", exc_info=True)
        self._peer_reservations.clear()

        for h in self._imported_handles:
            try:
                check_drv(cuda.cuMemRelease(h), "cuMemRelease(peer)")
            except Exception:
                logger.warning("Failed to release imported VMM handle", exc_info=True)
        self._imported_handles.clear()

        if self._local_res is not None:
            try:
                self._local_res.close(release_handles=True)
            except Exception:
                logger.warning("Failed to close local VMM reservation", exc_info=True)
            self._local_res = None
        self._pool_ptrs.clear()


class DenseWeightStream:
    """Single-pool, single-copy-stream 1D weight prefetcher for K3 Dense DWDP.

    ``entries`` is a list of either:
      - ``(layer_idx, stage, name, linear_module)`` (post-load mode, ``defer_load=False``), or
      - ``(layer_idx, stage, name, linear_module, shape, dtype)`` (load-time mode,
        ``defer_load=True``), where ``linear_module.weight.data`` may already have been
        freed during model initialization so full replicated weights never coexist on GPU.

    Every linear keeps its native ``(rows, cols)`` contiguous layout inside a
    fixed-address ping-pong staging buffer, so all existing GEMM backends
    (cuBLAS, CuteDSL, Split-K, fused_a_gemm) run unchanged.
    """

    def __init__(
        self,
        *,
        entries: Sequence[tuple],
        cpu_group: dist.ProcessGroup,
        rank: int,
        world_size: int,
        defer_load: bool = False,
        gpu_direct_rdma: bool = False,
    ) -> None:
        if not entries:
            raise ValueError("DenseWeightStream requires at least one linear entry")

        specs: List[DenseWeightSpec] = []
        dtypes: Dict[Tuple[int, str, str], torch.dtype] = {}
        mods_by_key: Dict[Tuple[int, str, str], torch.nn.Module] = {}
        device: Optional[torch.device] = None
        for entry in entries:
            if len(entry) == 4:
                layer_idx, stage, name, mod = entry
                w = mod.weight
                if w.ndim != 2 or not w.is_contiguous():
                    raise ValueError(
                        f"DenseWeightStream requires 2D contiguous weights, got "
                        f"{(layer_idx, stage, name)} shape={tuple(w.shape)} "
                        f"contiguous={w.is_contiguous()}"
                    )
                rows, cols = int(w.shape[0]), int(w.shape[1])
                dtype = w.dtype
                w_device = w.device
            elif len(entry) == 6:
                layer_idx, stage, name, mod, shape, dtype = entry
                if len(shape) != 2:
                    raise ValueError(
                        f"DenseWeightStream requires 2D weight shape, got "
                        f"{(layer_idx, stage, name)} shape={shape}"
                    )
                rows, cols = int(shape[0]), int(shape[1])
                w_device = mod.weight.device
            else:
                raise ValueError(
                    f"Expected 4-tuple or 6-tuple entry, got length {len(entry)}"
                )

            if device is None:
                device = w_device
            elif w_device != device:
                raise ValueError(
                    f"All DenseWeightStream weights must be on {device}, got {w_device}"
                )
            key = (layer_idx, stage, name)
            dtypes[key] = dtype
            mods_by_key[key] = mod
            specs.append(
                DenseWeightSpec(
                    layer_idx=layer_idx,
                    stage=stage,
                    name=name,
                    rows=rows,
                    cols=cols,
                    elem_size=torch.empty((), dtype=dtype).element_size(),
                )
            )

        assert device is not None and device.type == "cuda"
        device_id = (
            device.index if device.index is not None else torch.cuda.current_device()
        )

        self._rank = int(rank)
        self._world_size = int(world_size)
        self._device = device
        self._device_id = device_id
        self._num_entries = len(entries)
        self._plan = build_dense_layout_plan(specs, rank=rank, world_size=world_size)
        self._active_stages: FrozenSet[str] = frozenset(
            self._plan.stage_staging_bytes.keys()
        )
        self._stage_layer_slots = self._plan.stage_layer_slots
        self._spec_by_key: Dict[Tuple[int, str, str], DenseWeightSpec] = {
            (s.layer_idx, s.stage, s.name): s for s in specs
        }
        self._dtypes = dtypes
        self._loaded_ranges: Dict[Tuple[int, str, str], List[Tuple[int, int]]] = {
            key: [] for key in self._spec_by_key
        }
        self._finalized: bool = False
        self._copy_stream: Optional[torch.cuda.Stream] = None
        self._raw_plans: Dict[Tuple[str, int], List[tuple]] = {}
        self._graphs: Optional[Dict[Tuple[str, int], torch.cuda.CUDAGraph]] = None

        # 1) Allocate single per-rank VMM pool (only 1/W of total dense bytes).
        self._pool = FabricWeightPool(
            pool_bytes=self._plan.pool_bytes,
            device_id=device_id,
            cpu_group=cpu_group,
            rank=rank,
            world_size=world_size,
            gpu_direct_rdma=gpu_direct_rdma,
        )
        self._finalizer = weakref.finalize(self, self._pool.close)
        try:
            local_pool = self._pool.local_view
            self._pool_slices: Dict[Tuple[int, str, str], torch.Tensor] = {}

            # 2) Allocate fixed-address 2-slot ping-pong staging buffers per active stage.
            self._staging: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {
                stage: (
                    torch.empty(nbytes, dtype=torch.uint8, device=device),
                    torch.empty(nbytes, dtype=torch.uint8, device=device),
                )
                for stage, nbytes in self._plan.stage_staging_bytes.items()
            }

            # 3) Prepare local pool slices, rebind module.weight.data to fixed
            #    staging views, and either copy shards now or install load-time
            #    weight loaders that stream only this rank's 1/W row slice.
            for key, spec in self._spec_by_key.items():
                layer_idx, stage, _ = key
                mod = mods_by_key[key]
                dtype = dtypes[key]
                shard_rows = spec.rows // world_size
                shard_bytes = spec.nbytes // world_size

                p_off = self._plan.pool_offsets[key]
                pool_slice = (
                    local_pool[p_off : p_off + shard_bytes]
                    .view(dtype)
                    .view(shard_rows, spec.cols)
                )
                self._pool_slices[key] = pool_slice

                if not defer_load:
                    row_start = rank * shard_rows
                    pool_slice.copy_(
                        mod.weight.data[row_start : row_start + shard_rows]
                    )
                    self._loaded_ranges[key].append((0, shard_rows))

                slot_idx = self._stage_layer_slots[stage][layer_idx]
                buf_idx = slot_idx % 2
                s_off = self._plan.staging_offsets[key]
                stage_buf = self._staging[stage][buf_idx]
                mod.weight.data = (
                    stage_buf[s_off : s_off + spec.nbytes]
                    .view(dtype)
                    .view(spec.rows, spec.cols)
                )
                if defer_load:
                    self._install_weight_loader(key, mod)
                else:
                    self._install_remote_shard(key, mod)

            # Release any freed storages back to CUDA before loading / KV sizing.
            if not defer_load:
                torch.cuda.synchronize(device_id)
            torch.cuda.empty_cache()

            if not defer_load:
                self.finish_load(dummy_load=False)
        except Exception:
            self.close()
            raise

    @property
    def is_finalized(self) -> bool:
        return self._finalized

    def has_weight(self, layer_idx: int, stage: str, name: str) -> bool:
        return (layer_idx, stage, name) in self._spec_by_key

    def load_rows(
        self,
        key: Tuple[int, str, str],
        loaded_weight: torch.Tensor,
        *,
        row_offset: int = 0,
    ) -> None:
        """Load global rows ``[row_offset, row_offset + n)`` of ``key``, keeping
        only the slice intersecting this rank's ``1/world_size`` shard."""
        if self._finalized:
            raise RuntimeError(
                "Cannot load weights into DenseWeightStream after finish_load()."
            )
        spec = self._spec_by_key[key]
        if loaded_weight.ndim != 2 or loaded_weight.shape[1] != spec.cols:
            raise ValueError(
                f"DenseWeightStream {key}: loaded shape {tuple(loaded_weight.shape)} "
                f"does not match expected cols={spec.cols} (full={(spec.rows, spec.cols)})"
            )
        n = int(loaded_weight.shape[0])
        if row_offset < 0 or row_offset + n > spec.rows:
            raise ValueError(
                f"DenseWeightStream {key}: rows [{row_offset}, {row_offset + n}) "
                f"out of bounds for total rows={spec.rows}"
            )

        shard_rows = spec.rows // self._world_size
        own_lo = self._rank * shard_rows
        own_hi = own_lo + shard_rows
        lo = max(own_lo, row_offset)
        hi = min(own_hi, row_offset + n)
        if lo >= hi:
            return

        dst_lo = lo - own_lo
        dst_hi = hi - own_lo
        ranges = self._loaded_ranges[key]
        for a, b in ranges:
            if a < dst_hi and dst_lo < b:
                raise RuntimeError(
                    f"DenseWeightStream {key}: local rows "
                    f"[{max(a, dst_lo)}, {min(b, dst_hi)}) loaded twice"
                )
        self._pool_slices[key][dst_lo:dst_hi].copy_(
            loaded_weight[lo - row_offset : hi - row_offset]
        )
        ranges.append((dst_lo, dst_hi))

    def _install_weight_loader(
        self, key: Tuple[int, str, str], mod: torch.nn.Module
    ) -> None:
        """Bind a load-time shard loader onto ``mod.weight``."""
        spec = self._spec_by_key[key]
        shard_offsets: Optional[Dict[object, Tuple[int, int]]] = None
        if hasattr(mod, "output_sizes"):
            sizes = [int(s) for s in mod.output_sizes]
            cursor = 0
            shard_offsets = {}
            for idx, sz in enumerate(sizes):
                shard_offsets[idx] = (cursor, sz)
                cursor += sz
        elif (
            hasattr(mod, "num_heads")
            and hasattr(mod, "num_kv_heads")
            and hasattr(mod, "head_size")
        ):
            q_sz = int(mod.num_heads) * int(mod.head_size)
            k_sz = int(mod.num_kv_heads) * int(mod.head_size)
            v_sz = int(mod.num_kv_heads) * int(getattr(mod, "v_head_size", mod.head_size))
            shard_offsets = {
                "q": (0, q_sz),
                "k": (q_sz, k_sz),
                "v": (q_sz + k_sz, v_sz),
            }
        if shard_offsets is not None:
            total_rows = sum(sz for _, sz in shard_offsets.values())
            if total_rows != spec.rows:
                raise ValueError(
                    f"DenseWeightStream {key}: shard_offsets sum to {total_rows} "
                    f"rows, expected {spec.rows}"
                )

        def _load_rows(loaded_weight: torch.Tensor, *, row_offset: int = 0) -> None:
            self.load_rows(key, loaded_weight, row_offset=row_offset)

        def _weight_loader(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            loaded_shard_id=None,
            **kwargs,
        ) -> None:
            if loaded_shard_id is None:
                if loaded_weight.shape[0] != spec.rows:
                    raise ValueError(
                        f"DenseWeightStream {key}: expected {spec.rows} rows, "
                        f"got {tuple(loaded_weight.shape)}"
                    )
                _load_rows(loaded_weight, row_offset=0)
                return
            if shard_offsets is None:
                raise ValueError(
                    f"DenseWeightStream {key}: unexpected loaded_shard_id={loaded_shard_id!r}"
                )
            lookup_id = loaded_shard_id
            if lookup_id not in shard_offsets and not isinstance(lookup_id, str):
                lookup_id = int(lookup_id)
            if lookup_id not in shard_offsets:
                raise ValueError(
                    f"DenseWeightStream {key}: unknown loaded_shard_id={loaded_shard_id!r}"
                )
            row_offset, expected_rows = shard_offsets[lookup_id]
            if loaded_weight.shape[0] != expected_rows:
                raise ValueError(
                    f"DenseWeightStream {key} shard {loaded_shard_id!r}: "
                    f"expected {expected_rows} rows, got {tuple(loaded_weight.shape)}"
                )
            _load_rows(loaded_weight, row_offset=row_offset)

        mod.weight.weight_loader = _weight_loader
        mod.weight._dense_dwdp_load_rows = _load_rows
        self._install_remote_shard(key, mod)

    def _install_remote_shard(self, key, mod) -> None:
        from sglang.srt.model_loader.remote_instance_weight_loader_utils import (
            RemoteInstanceRowShard,
        )

        shard = self._pool_slices[key]

        def on_loaded():
            # TransferEngine writes directly into the pool. Only commit the
            # range after every rank has finished its reads and MR cleanup.
            if self._finalized or self._loaded_ranges[key]:
                raise RuntimeError(f"Dense DWDP shard {key} already loaded")
            self._loaded_ranges[key].append((0, shard.shape[0]))

        mod.weight._remote_instance_row_shard = RemoteInstanceRowShard(
            tensor=shard,
            rank=self._rank,
            world_size=self._world_size,
            on_loaded=on_loaded,
            materialize=lambda: self._materialize_remote_weight(key),
        )

    def _materialize_remote_weight(self, key) -> torch.Tensor:
        """Assemble one NCCL payload without touching either inference slot."""
        if not self._finalized:
            raise RuntimeError("Cannot export Dense DWDP weights before finish_load")
        shard = self._pool_slices[key]
        full = shard.new_empty((self._world_size * shard.shape[0], shard.shape[1]))
        offset = self._plan.pool_offsets[key]
        # The seed already maps all peers. Enqueue on the caller's stream so
        # broadcast waits for the copies without a collective on the serving TP.
        stream = torch.cuda.current_stream(shard.device).cuda_stream
        self._launch_raw(
            [
                (
                    full.data_ptr() + rank * shard.nbytes,
                    base + offset,
                    shard.nbytes,
                    _CUDA_MEMCPY_DEFAULT,
                    stream,
                )
                for rank, base in enumerate(self._pool.pool_ptrs)
            ]
        )
        return full

    def check_loaded(self) -> None:
        missing = []
        for key, spec in self._spec_by_key.items():
            expected = spec.rows // self._world_size
            got = sum(b - a for a, b in self._loaded_ranges[key])
            if got != expected:
                missing.append((key, got, expected))
        if missing:
            raise RuntimeError(
                "DenseWeightStream: local weight shards incomplete, "
                f"(key, rows_loaded, rows_expected): {missing[:8]}"
            )

    def finish_load(self, *, dummy_load: bool = False) -> None:
        """Finalize local shard loading, map peer VMM pools, and build copy graphs."""
        if self._finalized:
            raise RuntimeError("DenseWeightStream.finish_load() called more than once")

        try:
            if dummy_load and not any(self._loaded_ranges.values()):
                g = torch.Generator(device=self._device).manual_seed(
                    1234 + self._rank
                )
                for key, pool_slice in self._pool_slices.items():
                    pool_slice.uniform_(-1e-3, 1e-3, generator=g)
                    self._loaded_ranges[key].append((0, pool_slice.shape[0]))

            self.check_loaded()

            # 4) Exchange single VMM/FABRIC handle across all ranks and map peer pools.
            #    (Includes cuda.synchronize + dist.barrier so all peer writes are visible.)
            pool_ptrs = self._pool.exchange_and_map_peers()

            # 5) Single copy stream + prebuilt 1D cudaMemcpyAsync plans + Copy CUDA Graphs.
            self._lib = CudaRTLibrary()
            self._copy_stream = torch.cuda.Stream(device=self._device)
            stream_handle = self._copy_stream.cuda_stream
            self._raw_plans = {}
            for (stage, layer_idx), ops in self._plan.copy_plans.items():
                buf_idx = self._stage_layer_slots[stage][layer_idx] % 2
                dst_base = self._staging[stage][buf_idx].data_ptr()
                self._raw_plans[(stage, layer_idx)] = [
                    (
                        dst_base + op.dst_offset,
                        pool_ptrs[op.src_rank] + op.src_offset,
                        op.nbytes,
                        _CUDA_MEMCPY_DEFAULT,
                        stream_handle,
                    )
                    for op in ops
                ]

            self._memcpy_1d = self._lib.funcs["cudaMemcpyAsync"]
            self._stream_is_capturing = self._lib.funcs["cudaStreamIsCapturing"]
            self._capture_status = ctypes.c_int()
            self._capture_status_ref = ctypes.byref(self._capture_status)

            self._fork_event = torch.cuda.Event()
            self._ready_events: Dict[str, List[torch.cuda.Event]] = {
                stage: [torch.cuda.Event(), torch.cuda.Event()]
                for stage in self._active_stages
            }
            self._consumed_events: Dict[str, List[torch.cuda.Event]] = {
                stage: [torch.cuda.Event(), torch.cuda.Event()]
                for stage in self._active_stages
            }
            self._has_consumed: Dict[str, List[bool]] = {
                stage: [False, False] for stage in self._active_stages
            }
            self._pending_layer: Dict[str, List[Optional[int]]] = {
                stage: [None, None] for stage in self._active_stages
            }
            self._pending_replayed: Dict[str, List[bool]] = {
                stage: [False, False] for stage in self._active_stages
            }
            # Identifies which capture session (if any) queued the pending slot:
            #   - None: queued eagerly
            #   - ("breakable", weakref(capture), seg_idx): BreakableCUDAGraphCapture
            #   - ("full", capture_id): non-breakable full CUDA graph capture
            self._pending_capture_token: Dict[str, List[Optional[tuple]]] = {
                stage: [None, None] for stage in self._active_stages
            }

            self._graphs = self._capture_copy_graphs(self._device_id)
            self._finalized = True
        except Exception:
            self.close()
            raise

        total_staging = sum(2 * n for n in self._plan.stage_staging_bytes.values())
        logger.info(
            "K3 Dense DWDP (%s): %d weights across %d ranks via %s VMM, "
            "pool %.2f GiB/rank (phys %.2f GiB), ping-pong staging %.2f GiB, "
            "copy graphs %s",
            ",".join(sorted(self._active_stages)),
            self._num_entries,
            self._world_size,
            "FABRIC" if self._pool.use_fabric else "POSIX_FD",
            self._plan.pool_bytes / 2**30,
            self._pool.phys_size / 2**30,
            total_staging / 2**30,
            "on" if self._graphs is not None else "off",
        )

    @property
    def active_stages(self) -> FrozenSet[str]:
        return self._active_stages

    @property
    def copy_stream(self) -> torch.cuda.Stream:
        return self._copy_stream

    def has_stage(self, stage: str) -> bool:
        return stage in self._active_stages

    def _slot_buf(self, stage: str, layer_idx: int) -> Optional[int]:
        slots = self._stage_layer_slots.get(stage)
        if slots is None:
            return None
        slot = slots.get(layer_idx)
        return None if slot is None else (slot % 2)

    def prefetch_stage(self, stage: str, layer_idx: int) -> None:
        """Queue 1D copies for ``(stage, layer_idx)`` on the single copy stream."""
        if not self._finalized:
            raise RuntimeError("DenseWeightStream used before finish_load().")
        buf = self._slot_buf(stage, layer_idx)
        if buf is None:
            return

        current = torch.cuda.current_stream()
        key = (stage, layer_idx)
        if self._is_capturing(current):
            ctx = self._capture_context(current)
            if ctx is None:
                # Inside piecewise capture (or when no capture identity is
                # available), skip cross-call prefetch so a piece boundary
                # cannot leave _copy_stream unjoined; acquire_stage stages
                # synchronously in-segment.
                return
            if self._pending_layer[stage][buf] == layer_idx and _same_capture_session(
                self._pending_capture_token[stage][buf], ctx
            ):
                return
            # Record an async fork -> raw 1D cudaMemcpyAsync on _copy_stream
            # into the active CUDA graph segment. Under BreakableCUDAGraphCapture,
            # wait_stream registers _copy_stream as forked so any intervening
            # @eager_on_graph break auto-joins it before ending the segment.
            self._copy_stream.wait_stream(current)
            self._launch_raw(self._raw_plans[key])
            self._pending_layer[stage][buf] = layer_idx
            self._pending_replayed[stage][buf] = False
            self._pending_capture_token[stage][buf] = ctx
            return

        if (
            self._pending_layer[stage][buf] == layer_idx
            and self._pending_capture_token[stage][buf] is None
        ):
            return

        if self._graphs is None:
            # Raw fallback without copy graphs: wait_stream orders WAR after
            # prior readers on current stream and anchors against run-ahead.
            self._copy_stream.wait_stream(current)
            self._launch_raw(self._raw_plans[key])
            self._pending_replayed[stage][buf] = False
        else:
            # Anchor the copy stream to the caller's launch point on current
            # stream so CPU run-ahead cannot start pulling weights while the
            # GPU is still inside MegaMoE All-to-All (and also orders WAR after
            # any prior captured-graph replay on current stream).
            self._fork_event.record(current)
            self._copy_stream.wait_event(self._fork_event)
            if self._has_consumed[stage][buf]:
                self._copy_stream.wait_event(self._consumed_events[stage][buf])
            with torch.cuda.stream(self._copy_stream):
                self._graphs[key].replay()
            self._ready_events[stage][buf].record(self._copy_stream)
            self._pending_replayed[stage][buf] = True

        self._pending_layer[stage][buf] = layer_idx
        self._pending_capture_token[stage][buf] = None

    def acquire_stage(self, stage: str, layer_idx: int) -> None:
        """Block current stream until ``(stage, layer_idx)`` staging is ready."""
        if not self._finalized:
            raise RuntimeError("DenseWeightStream used before finish_load().")
        buf = self._slot_buf(stage, layer_idx)
        if buf is None:
            return

        current = torch.cuda.current_stream()
        if self._is_capturing(current):
            ctx = self._capture_context(current)
            tok = self._pending_capture_token[stage][buf]
            if (
                self._pending_layer[stage][buf] == layer_idx
                and _same_capture_session(tok, ctx)
            ):
                # Under BreakableCUDAGraphCapture, if a graph break occurred
                # between prefetch (segment tok[2]) and acquire (segment ctx[2]),
                # _end_current_segment() already auto-joined _copy_stream into
                # main_stream at the segment boundary, so no join is needed here.
                if ctx[0] != "breakable" or tok[2] == ctx[2]:
                    current.wait_stream(self._copy_stream)
            else:
                # Not prefetched in this capture session (e.g., eager prefetch
                # before capture started, aborted prior capture, or piecewise
                # capture): stage synchronously in-segment without ever waiting
                # on an external event (avoids cudaErrorStreamCaptureIsolation).
                self._copy_stream.wait_stream(current)
                self._launch_raw(self._raw_plans[(stage, layer_idx)])
                current.wait_stream(self._copy_stream)
            self._pending_layer[stage][buf] = None
            self._pending_replayed[stage][buf] = False
            self._pending_capture_token[stage][buf] = None
            return

        if (
            self._pending_layer[stage][buf] != layer_idx
            or self._pending_capture_token[stage][buf] is not None
        ):
            self.prefetch_stage(stage, layer_idx)

        if self._pending_replayed[stage][buf]:
            current.wait_event(self._ready_events[stage][buf])
        else:
            current.wait_stream(self._copy_stream)
        self._pending_layer[stage][buf] = None
        self._pending_replayed[stage][buf] = False
        self._pending_capture_token[stage][buf] = None

    def release_stage(self, stage: str, layer_idx: int) -> None:
        """Mark ``(stage, layer_idx)`` staging slot safe to overwrite (WAR)."""
        if not self._finalized:
            raise RuntimeError("DenseWeightStream used before finish_load().")
        buf = self._slot_buf(stage, layer_idx)
        if buf is None:
            return
        current = torch.cuda.current_stream()
        if self._is_capturing(current):
            # Never record an event inside capture that eager replay might wait
            # on later; clear stale pre-capture WAR state (the next eager
            # prefetch anchors to current stream via _fork_event).
            self._has_consumed[stage][buf] = False
            return
        if self._graphs is not None:
            self._consumed_events[stage][buf].record(current)
            self._has_consumed[stage][buf] = True

    def prefetch_attn(self, layer_idx: int) -> None:
        self.prefetch_stage(STAGE_ATTN, layer_idx)

    def acquire_attn(self, layer_idx: int) -> None:
        self.acquire_stage(STAGE_ATTN, layer_idx)

    def release_attn(self, layer_idx: int) -> None:
        self.release_stage(STAGE_ATTN, layer_idx)

    def prefetch_shared(self, layer_idx: int) -> None:
        self.prefetch_stage(STAGE_SHARED, layer_idx)

    def acquire_shared(self, layer_idx: int) -> None:
        self.acquire_stage(STAGE_SHARED, layer_idx)

    def release_shared(self, layer_idx: int) -> None:
        self.release_stage(STAGE_SHARED, layer_idx)

    def _launch_raw(self, plan: List[tuple]) -> None:
        memcpy_1d = self._memcpy_1d
        for args in plan:
            err = memcpy_1d(*args)
            if err:
                self._lib.CUDART_CHECK(err)

    def _is_capturing(self, stream: torch.cuda.Stream) -> bool:
        err = self._stream_is_capturing(stream.cuda_stream, self._capture_status_ref)
        if err:
            self._lib.CUDART_CHECK(err)
        return self._capture_status.value != _CUDA_STREAM_CAPTURE_STATUS_NONE

    def _stream_capture_id(self, stream: torch.cuda.Stream) -> Optional[int]:
        if _cuda_rt is None:
            return None
        stream_ptr = getattr(stream, "cuda_stream", None)
        if stream_ptr is None:
            return None
        res = _cuda_rt.cudaStreamGetCaptureInfo(stream_ptr)
        if len(res) < 3 or res[0] != _cuda_rt.cudaError_t.cudaSuccess:
            return None
        if res[1] == _cuda_rt.cudaStreamCaptureStatus.cudaStreamCaptureStatusNone:
            return None
        return int(res[2])

    def _capture_context(self, current: torch.cuda.Stream) -> Optional[tuple]:
        """Return an async-capture token for ``current``, or ``None`` to force
        conservative synchronous in-segment staging inside ``acquire_stage``."""
        bcg = get_current_capture()
        if bcg is not None:
            return ("breakable", weakref.ref(bcg), bcg.current_segment_idx)
        if is_in_tc_piecewise_cuda_graph():
            return None
        cap_id = self._stream_capture_id(current)
        if cap_id is None:
            return None
        return ("full", cap_id)

    def _capture_copy_graphs(
        self, device_id: int
    ) -> Optional[Dict[Tuple[str, int], torch.cuda.CUDAGraph]]:
        """Capture one Copy CUDA Graph per ``(stage, layer_idx)``."""
        graphs: Dict[Tuple[str, int], torch.cuda.CUDAGraph] = {}
        torch.cuda.synchronize(device_id)
        try:
            with torch.cuda.stream(self._copy_stream):
                for key, plan in self._raw_plans.items():
                    graph = torch.cuda.CUDAGraph()
                    graph.capture_begin(capture_error_mode="thread_local")
                    try:
                        self._launch_raw(plan)
                    finally:
                        graph.capture_end()
                    graphs[key] = graph
        except Exception as exc:
            if self._is_capturing(self._copy_stream):
                raise RuntimeError(
                    "K3 Dense DWDP copy-graph capture left copy stream capturing"
                ) from exc
            logger.warning(
                "K3 Dense DWDP: cannot capture per-layer copy graphs (%r); "
                "falling back to raw 1D cudaMemcpyAsync launches.",
                exc,
            )
            return None
        torch.cuda.synchronize(device_id)
        return graphs

    def close(self) -> None:
        if getattr(self, "_finalizer", None) is not None:
            self._finalizer()
        else:
            self._pool.close()
