# SPDX-License-Identifier: Apache-2.0

import enum
import importlib
import importlib.util
import logging
import time
from collections.abc import Callable
from typing import Any, Optional

import msgspec
import requests

from sglang.srt.environ import envs
from sglang.srt.utils.network import NetworkAddress
from sglang.srt.utils.nvlink_fabric_utils import NvlinkFabricIdentity

logger = logging.getLogger(__name__)

# Mooncake transport names. "nvlink" is MNNVL, reaching one fabric clique;
# "nvlink_intra" is CUDA IPC, reaching one host.
MNNVL_PROTOCOL = "nvlink"
INTRA_NVLINK_PROTOCOL = "nvlink_intra"
# Fastest first, which is also fewest peers first.
NVLINK_PROTOCOLS = (INTRA_NVLINK_PROTOCOL, MNNVL_PROTOCOL)

# Arbitrary; enough for the ranks unregistering concurrently to drain.
_DEREGISTER_MAX_ATTEMPTS = 5
_DEREGISTER_BACKOFF_S = 0.5
# mooncake's ERR_ADDRESS_NOT_REGISTERED. Its batch unregister returns the first
# error even after freeing most of the list, and the addresses it did free answer
# a retry with this -- they are done, not stuck.
_MOONCAKE_ERR_ADDRESS_NOT_REGISTERED = -3

# A sync timeout can leave DMA queued. Retain the destination storage and the
# native operation for the lifetime of the failed worker if it cannot drain.
# Dropping the last ticket can itself block in the native destructor.
_undrained_weight_reads = []
_RDMA_DRAIN_TIMEOUT_MS = 30_000
_RDMA_BATCH_BYTES = 256 << 20


class WeightRegistrationRollbackError(RuntimeError):
    """A partial registration could not be released before any read began."""


class UndrainedWeightRead(RuntimeError):
    """The worker must exit without unregistering or reusing the destination."""


def retain_reader_buffers(model, engine):
    """Keep a failed reader's registered storage alive until the worker exits."""
    _undrained_weight_reads.append((model, engine, None))


def read_rdma_weight_batch(
    model, engine, session, destinations, sources, sizes
) -> bool:
    """Only return when this batch can no longer touch the receive buffers."""
    read = getattr(engine, "scatter_transfer_sync_read_with_ticket", None)
    ticket = None
    try:
        if read is None:
            # Older engines have no completion handle after a sync failure.
            if (
                engine.batch_transfer_sync_read(session, destinations, sources, sizes)
                < 0
            ):
                raise RuntimeError("Legacy Mooncake read failed without a drain ticket")
            return True

        # One contiguous fragment per range. The pointers already include any
        # offset into a tensor split across consecutive batches.
        offsets = [[0] for _ in sizes]
        ticket = read(
            session,
            destinations,
            sizes,
            sources,
            sizes,
            offsets,
            offsets,
            [[size] for size in sizes],
        )
        if not ticket.drained:
            logger.warning(
                "RDMA weight read from %s still in flight (%d bytes). "
                "Waiting up to %d ms for DMA to drain.",
                session,
                sum(sizes),
                _RDMA_DRAIN_TIMEOUT_MS,
            )
            ticket.drain(_RDMA_DRAIN_TIMEOUT_MS)
        if not ticket.drained:
            raise RuntimeError("Mooncake still reports outstanding DMA after drain")
        return ticket.status.name == "COMPLETED"
    except Exception as exc:
        _undrained_weight_reads.append((model, engine, ticket))
        raise UndrainedWeightRead(
            f"Cannot confirm RDMA completion for {session}. Keeping weight buffers pinned."
        ) from exc


def try_register_rdma_staging_buffer(model, engine):
    """Allocate a single receive region on the parameter device."""
    import torch

    device = None
    total = 0
    for name, param in model.named_parameters():
        shard = getattr(param, "_remote_instance_row_shard", None)
        if shard is not None:
            param = shard.tensor
        if not param.numel():
            continue
        if device is None:
            device = param.device
        if param.device != device:
            logger.warning(
                "Skipping RDMA staging for mixed devices (%s on %s, expected %s).",
                name,
                param.device,
                device,
            )
            return None
        if not param.is_cuda:
            logger.warning("Skipping RDMA staging for %s on %s.", name, param.device)
            return None
        weight_transfer_layout(name, param)
        if not param.data_ptr():
            raise UnsupportedWeightLayout(f"Weight {name} has a null address")
        total += param.numel() * param.element_size()
    if not total:
        logger.info("Skipping RDMA staging because all parameters are empty.")
        return None

    size = min(total, _RDMA_BATCH_BYTES)
    try:
        buffer = torch.empty(size, dtype=torch.uint8, device=device)
        # A cached allocation can still have work queued on its owning stream.
        if buffer.is_cuda:
            torch.cuda.current_stream(device).synchronize()
        ret = engine.register_memory(buffer.data_ptr(), size)
        if ret != 0:
            raise RuntimeError(f"register_memory returned {ret}")
    except (RuntimeError, MemoryError) as exc:
        logger.warning(
            "RDMA staging unavailable (%s). Registering weight storage directly.",
            exc,
        )
        return None
    return buffer


def read_staged_rdma_weight_batch(buffer, engine, session, targets, sources, sizes):
    """Pack one RDMA read into the registered buffer, then scatter locally."""
    import torch

    ptr = buffer.data_ptr()
    packed = []
    for size in sizes:
        packed.append(ptr)
        ptr += size
    if ptr - buffer.data_ptr() > buffer.numel():
        raise ValueError("RDMA batch exceeds the registered staging buffer")
    # The receive buffer owns the in-flight bytes. Keep it alive on timeout.
    if not read_rdma_weight_batch(buffer, engine, session, packed, sources, sizes):
        return False
    offset = 0
    for target, size in zip(targets, sizes, strict=True):
        target.copy_(buffer[offset : offset + size], non_blocking=True)
        offset += size
    # The next RDMA write runs outside PyTorch's stream ordering.
    if buffer.is_cuda:
        torch.cuda.current_stream(buffer.device).synchronize()
    return True


def release_rdma_staging_buffer(buffer, engine):
    """Keep the allocation out of the caching allocator if its MR stays live."""
    blocks = [(buffer.data_ptr(), buffer.numel())]
    if deregister_memory_region(engine, blocks, protocol="rdma"):
        return True
    retain_reader_buffers(buffer, engine)
    return False


def iter_weight_read_batches(
    client_ptrs, seed_ptrs, lengths, protocol, *, staged=False
):
    """Bound the number of outstanding RDMA slices when a rail fails.

    Mooncake can log a redispatch failure per queued 64 KiB slice. Read the
    first slice of actual weights before queuing bulk data, then keep at most
    256 MiB in each synchronous submission. A tensor can span submissions.
    """
    bulk_bytes = _RDMA_BATCH_BYTES
    if protocol != "rdma":
        if lengths:
            yield client_ptrs, seed_ptrs, lengths
        return

    remaining = 64 << 10 if sum(lengths) > bulk_bytes else bulk_bytes
    destinations, sources, sizes = [], [], []
    for dst, src, length in zip(client_ptrs, seed_ptrs, lengths, strict=True):
        offset = 0
        while length > 0:
            size = min(length, remaining)
            # Staged destinations are byte views. Direct reads use addresses.
            destinations.append(dst[offset : offset + size] if staged else dst + offset)
            sources.append(src + offset)
            sizes.append(size)
            remaining -= size
            if remaining == 0:
                yield destinations, sources, sizes
                destinations, sources, sizes = [], [], []
                remaining = bulk_bytes
            offset += size
            length -= size
    if sizes:
        yield destinations, sources, sizes


class UnsupportedWeightLayout(ValueError):
    """A parameter cannot be read or written as a single byte range."""


def weight_transfer_layout(name, weight):
    """Describe the physical order only when the usual contiguous order differs."""
    import torch

    if not weight.numel():
        return None
    if weight.layout != torch.strided:
        raise UnsupportedWeightLayout(
            f"Weight {name} has unsupported layout {weight.layout}"
        )
    if weight.is_contiguous():
        return None
    if not torch.ops.aten.is_non_overlapping_and_dense(weight):
        raise UnsupportedWeightLayout(
            f"Weight {name} has gaps or overlapping elements "
            f"(shape={tuple(weight.shape)}, stride={weight.stride()})"
        )
    # Use lists on both sides of the JSON round trip. Offsets are already
    # included in data_ptr() and need not be identical on different hosts.
    return [list(weight.shape), list(weight.stride())]


def weight_layouts_match(seed, local) -> bool:
    """A size-one dimension never contributes to a tensor's address."""
    if seed is None or local is None:
        return seed is local
    shape, strides = local
    return (
        isinstance(seed, (tuple, list))
        and len(seed) == 2
        and isinstance(seed[0], (tuple, list))
        and tuple(seed[0]) == tuple(shape)
        and isinstance(seed[1], (tuple, list))
        and len(seed[1]) == len(strides)
        and all(
            size == 1 or src == dst
            for size, src, dst in zip(shape, seed[1], strides, strict=True)
        )
    )


class RemoteInstanceRowShard(msgspec.Struct, frozen=True):
    """Stable TP-local storage for a parameter whose full view is transient."""

    tensor: Any
    rank: int
    world_size: int
    on_loaded: Callable[[], None]
    materialize: Callable[[], Any]

    def metadata(self):
        rows, cols = self.tensor.shape
        return [
            "tp_rows_v1",
            self.rank,
            self.world_size,
            rows * self.world_size,
            cols,
            str(self.tensor.dtype),
        ]


# A fifth field identifies a contiguous row shard. Older readers reject it
# before submitting reads, even if the byte count happens to match.
WeightInfo = (
    tuple[int, int, int]
    | tuple[int, int, int, list[list[int]]]
    | tuple[int, int, int, None, list[int | str]]
)


def _weight_info(name, weight, *, cuda_only=False) -> WeightInfo:
    layout = weight_transfer_layout(name, weight)
    if weight.numel():
        if weight.device.type != "cuda" and (cuda_only or weight.device.type != "cpu"):
            raise UnsupportedWeightLayout(
                f"Weight {name} is on unsupported device {weight.device}"
            )
        if not weight.data_ptr():
            raise UnsupportedWeightLayout(f"Weight {name} has a null address")
    info = (weight.data_ptr(), weight.numel(), weight.element_size())
    # Keep the three-field wire format for contiguous weights. A dense
    # transpose needs the fourth field to rule out a different byte order.
    return info if layout is None else (*info, layout)


def _iter_manifest_parameters(model, *, protocol=None, cuda_only=False):
    """Every name a parameter answers to, not just the canonical one.

    post_load_weights aliases parameters onto their parent
    (`self._bfa_f_b_w = self.f_b_proj.weight` in kimi_k3), and
    named_parameters() de-duplicates by identity keeping the parent's name, so
    the child's vanishes. The client is a fresh skeleton that has run neither
    the aliasing nor post_load_weights, and looks the child name up.
    """
    for name, param in model.named_parameters(remove_duplicate=False):
        shard = getattr(param, "_remote_instance_row_shard", None)
        if shard is None:
            yield name, param, _weight_info(name, param, cuda_only=cuda_only)
            continue
        # Both the manifest and the registered ranges must refer to the
        # persistent pool. The Parameter may alias another layer's staging.
        if protocol == INTRA_NVLINK_PROTOCOL:
            raise UnsupportedWeightLayout(
                f"CUDA IPC cannot export the VMM row shard for {name}"
            )
        weight = shard.tensor
        if not weight.is_contiguous():
            raise UnsupportedWeightLayout(f"Non-contiguous row shard for {name}")
        info = _weight_info(name, weight, cuda_only=cuda_only)
        yield name, weight, (*info, None, shard.metadata())


class RemoteInstanceWeightLoaderBackend(str, enum.Enum):
    NCCL = "nccl"
    TRANSFER_ENGINE = "transfer_engine"
    MODELEXPRESS = "modelexpress"


def trigger_init_weights_send_group_for_remote_instance_request(
    remote_instance_weight_loader_seed_instance_ip: str,
    remote_instance_weight_loader_seed_instance_service_port: int,
    remote_instance_weight_loader_send_weights_group_ports: list[int],
    remote_instance_weight_loader_client_id: str,
):
    seed_instance_service_url = f"http://{remote_instance_weight_loader_seed_instance_ip}:{remote_instance_weight_loader_seed_instance_service_port}"
    # Only support loading weights from instance with same parallelism strategy.
    # Per TP rank pair between seed and dst instances will build a communication group for sending weights.
    # i.e. seed TP 0 <-> dst TP 0, seed TP 1 <-> dst TP 1, etc.
    # Each communication group will have a world size 2.
    try:
        requests.post(
            f"{seed_instance_service_url}/init_weights_send_group_for_remote_instance",
            json={
                "master_address": remote_instance_weight_loader_seed_instance_ip,
                "ports": (
                    ",".join(
                        str(p)
                        for p in remote_instance_weight_loader_send_weights_group_ports
                    )
                ),
                "group_rank": 0,
                "world_size": 2,
                "group_name": f"send_weights_{remote_instance_weight_loader_client_id}",
                "backend": "nccl",
            },
        )
    except Exception as e:
        logger.error(
            f"Failed to trigger init_weights_send_group_for_remote_instance_request to seed instance {seed_instance_service_url}: {e}."
        )
        raise


def trigger_transferring_weights_request(
    remote_instance_weight_loader_seed_instance_ip: str,
    remote_instance_weight_loader_seed_instance_service_port: int,
    remote_instance_weight_loader_send_weights_group_ports: list[int],
    remote_instance_weight_loader_client_id: str,
):
    seed_instance_service_url = f"http://{remote_instance_weight_loader_seed_instance_ip}:{remote_instance_weight_loader_seed_instance_service_port}"
    try:
        requests.post(
            f"{seed_instance_service_url}/send_weights_to_remote_instance",
            json={
                "master_address": remote_instance_weight_loader_seed_instance_ip,
                "ports": (
                    ",".join(
                        str(p)
                        for p in remote_instance_weight_loader_send_weights_group_ports
                    )
                ),
                "group_name": f"send_weights_{remote_instance_weight_loader_client_id}",
            },
        )
    except Exception as e:
        logger.error(f"Failed to trigger send weights to remote instance request: {e}")
        raise


class SeedTransferEngineInfo(msgspec.Struct, frozen=True):
    # protocol and fabric_identity are None when the seed predates them; the
    # client then assumes the seed matches its own configured transport.
    session_id: str
    weights_info_dict: dict
    protocol: Optional[str] = None
    fabric_identity: Optional[NvlinkFabricIdentity] = None
    # Other endpoints for the same weights. The primary above stays the NIC one,
    # which is where a client too old to read this field lands.
    alternates: tuple["SeedTransferEngineInfo", ...] = ()

    def endpoint_for(
        self,
        *,
        protocol: str,
        fabric: Optional[NvlinkFabricIdentity] = None,
        local_host: Optional[str] = None,
    ) -> Optional["SeedTransferEngineInfo"]:
        # Each NVLink transport is gated on a different thing: CUDA IPC on the
        # peer being on this host, a fabric handle on it being in this clique.
        # The NIC routes anywhere, so it is gated on neither.
        for endpoint in (self, *self.alternates):
            if endpoint.protocol is None:
                # A seed older than this field never offered NVLink.
                if protocol in NVLINK_PROTOCOLS:
                    continue
            elif endpoint.protocol != protocol:
                continue
            if protocol == MNNVL_PROTOCOL and endpoint.fabric_identity != fabric:
                continue
            if protocol == INTRA_NVLINK_PROTOCOL and not endpoint.is_on_host(
                local_host
            ):
                continue
            return endpoint
        return None

    def is_on_host(self, host: Optional[str]) -> bool:
        # The session id is the seed's own host:port, so no second round trip.
        if host is None:
            return False
        try:
            return NetworkAddress.parse(self.session_id).host == host
        except ValueError:
            logger.warning(
                "Cannot read a host out of seed session id %r.", self.session_id
            )
            return False

    def offered_protocols(self) -> tuple[str, ...]:
        return tuple(
            e.protocol for e in (self, *self.alternates) if e.protocol is not None
        )


def get_remote_instance_transfer_engine_info_per_rank(
    seed_url: str, rank: int
) -> Optional[SeedTransferEngineInfo]:
    try:
        response = requests.get(
            f"{seed_url}/get_remote_instance_transfer_engine_info",
            params={"rank": rank},
            timeout=(5, 10),
        )

        if response.status_code != 200:
            logger.error(f"request.get failed: {response.status_code}")
            return None

        data = response.json()
        if "remote_instance_transfer_engine_info" not in data:
            logger.error(
                "Failed to get `remote_instance_transfer_engine_info` in response."
            )
            return None

        return _parse_seed_transfer_engine_info(
            data["remote_instance_transfer_engine_info"]
        )
    except Exception as e:
        logger.error(
            "Cannot fetch weight info from %s for rank=%d: %s", seed_url, rank, e
        )
        return None


def _parse_seed_transfer_engine_info(raw) -> Optional[SeedTransferEngineInfo]:
    # A positional list, only ever appended to, so a client can be newer than
    # the seed it reads.
    if not isinstance(raw, (list, tuple)) or len(raw) < 2:
        logger.error("Malformed transfer engine info from the seed: %r", raw)
        return None
    session_id, weights_info_dict = raw[0], raw[1]
    if session_id is None or weights_info_dict is None:
        return None
    protocol = raw[2] if len(raw) > 2 else None
    fabric = raw[3] if len(raw) > 3 else None
    alternates = raw[4] if len(raw) > 4 else None
    return SeedTransferEngineInfo(
        session_id=session_id,
        weights_info_dict=weights_info_dict,
        protocol=protocol,
        fabric_identity=(
            msgspec.convert(fabric, NvlinkFabricIdentity) if fabric else None
        ),
        alternates=_parse_alternates(alternates),
    )


def _parse_alternates(raw) -> tuple[SeedTransferEngineInfo, ...]:
    if not isinstance(raw, (list, tuple)):
        return ()
    parsed = []
    for entry in raw:
        # Leaves only: nesting would let a malformed payload recurse.
        endpoint = _parse_seed_transfer_engine_info(entry[:4] if entry else entry)
        if endpoint is not None:
            parsed.append(endpoint)
    return tuple(parsed)


def _registration_frees_no_memory(protocol: Optional[str]) -> bool:
    # ibv_reg_mr pins pages; an NVLink registration is a metadata entry for
    # memory the model already owns.
    if protocol is None:
        protocol = (
            envs.SGLANG_REMOTE_INSTANCE_PROTOCOL.get() or envs.MOONCAKE_PROTOCOL.get()
        )
    return protocol in NVLINK_PROTOCOLS


def _registration_failure_hint() -> str:
    # The mooncake-side cause only reaches its stderr glog.
    protocol = (
        envs.SGLANG_REMOTE_INSTANCE_PROTOCOL.get() or envs.MOONCAKE_PROTOCOL.get()
    )
    if protocol not in NVLINK_PROTOCOLS:
        return ""
    return (
        f" The transport is mooncake protocol={protocol!r}, whose registration "
        "goes through the CUDA driver API and needs a current context on the "
        "calling thread; a mooncake log line reading "
        "'cuMemGetAddressRange failed ... (error 201)' means it had none."
    )


def _rollback_registration(engine, blocks, protocol=None):
    # No DMA was submitted. A reader must stop before disk fallback, whereas
    # a seed can withdraw this endpoint and let the engine tear down its MRs.
    if not deregister_memory_region(engine, blocks, protocol=protocol):
        raise WeightRegistrationRollbackError(
            f"Could not roll back {len(blocks)} weight region(s) on protocol={protocol}"
        )


def register_memory_region(model, transfer_engine, protocol: Optional[str] = None):
    if importlib.util.find_spec("torch") is None:
        return register_memory_region_v1(model, transfer_engine)
    # Keyed on where the weights live, not on the transport: the snapshot walk
    # would register nothing for a custom pool, for the NIC as much as for MNNVL.
    vmm = register_memory_region_vmm(model, transfer_engine, protocol=protocol)
    if vmm is not None:
        return vmm
    return register_memory_region_v2(model, transfer_engine, protocol=protocol)


def register_memory_region_vmm(model, transfer_engine, protocol: Optional[str] = None):
    """Register one region per VMM allocation the weights live in.

    Returns None only when no fabric pool was asked for, leaving the caller on
    the snapshot walk that suits the caching allocator. Once the pool is
    requested every weight has to have come from it, so anything else raises:
    the snapshot walk cannot see pool memory, and falling back to it would
    register a fraction of the weights while the manifest still covers all of
    them -- the client would then read addresses nobody registered.

    MNNVL also needs the deduplication: it registers the *enclosing* allocation
    (widening to ``cuMemGetAddressRange``) while ``addLocalMemoryBuffer`` appends
    without deduplicating, so every block inside one allocation would publish
    another identical descriptor, and all of them go over the wire.
    """
    from sglang.srt.model_loader.weight_mem_pool import weight_mem_pool_requested
    from sglang.srt.utils.cuda_vmm_utils import is_vmm_pointer

    # Probing costs a driver call per weight, which the common path never needs.
    if not weight_mem_pool_requested():
        return None

    start_tic = time.time()

    weight_mr_dict = {}
    spans = []
    for name, weight, info in _iter_manifest_parameters(
        model, protocol=protocol, cuda_only=True
    ):
        weight_mr_dict[name] = info
        nbytes = weight.numel() * weight.element_size()
        if nbytes:
            spans.append((weight.data_ptr(), nbytes))

    if not spans:
        return None

    # Every span, not just the first: a model only partly drawn from the pool
    # means some path allocated around ``use_mem_pool``.
    off_pool = sum(1 for ptr, _ in spans if not is_vmm_pointer(ptr))
    if off_pool:
        raise RuntimeError(
            f"{off_pool} of {len(spans)} weights are not backed by "
            f"cuMemCreate even though "
            f"SGLANG_REMOTE_INSTANCE_WEIGHT_MEM_POOL="
            f"{envs.SGLANG_REMOTE_INSTANCE_WEIGHT_MEM_POOL.get()!r} asked for "
            "a fabric pool. Registering only the pooled ones would publish a "
            "manifest the client reads in full, including addresses nobody "
            "registered. Unset the variable to load over the NIC instead."
        )

    # Deliberately uncaught: see the docstring on why falling back is worse.
    bases = _unique_allocation_bases(spans)

    # cuMemGetAddressRange resolves cudaMalloc allocations too, so it cannot
    # tell the allocators apart, and mooncake reports registering an
    # un-exportable one as success.
    if not all(is_vmm_pointer(base) for base, _ in bases):
        raise RuntimeError(
            "The weights' allocations span both a custom pool and the caching "
            "allocator; registering only part of them would publish bytes no "
            "client can read."
        )

    registered_blocks = []
    try:
        for base, size in bases:
            ret = transfer_engine.register_memory(base, size)
            if ret != 0:
                raise RuntimeError(
                    f"register memory failed for weight allocation at address "
                    f"{base} with size {size}, error: {ret}."
                    f"{_registration_failure_hint()}"
                )
            registered_blocks.append((base, size))
    except BaseException:
        _rollback_registration(transfer_engine, registered_blocks, protocol)
        raise

    logger.debug(
        "Register memory region vmm time: %.4fs over %d allocation(s) holding "
        "%d weight(s).",
        time.time() - start_tic,
        len(registered_blocks),
        len(weight_mr_dict),
    )
    return weight_mr_dict, registered_blocks


def _unique_allocation_bases(spans):
    """Map ``(ptr, nbytes)`` spans onto the allocations backing them.

    A weight can straddle allocations when the pool grew, so each span is walked
    until its bytes are covered, the same way the graph-capture path does it.
    """
    from sglang.srt.utils.cuda_vmm_utils import _get_cuda_driver

    drv = _get_cuda_driver()
    seen = set()
    bases = []
    for ptr, nbytes in spans:
        cursor, remaining = int(ptr), int(nbytes)
        while remaining > 0:
            err, base, size = drv.cuMemGetAddressRange(cursor)
            if err != drv.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuMemGetAddressRange({cursor}): {err}")
            base, size = int(base), int(size)
            offset = cursor - base
            if not 0 <= offset < size:
                raise RuntimeError(
                    f"weight at {ptr} is outside its allocation "
                    f"[base={base}, size={size}]"
                )
            if base not in seen:
                seen.add(base)
                bases.append((base, size))
            # Always at least 1, so the walk terminates.
            advance = min(remaining, size - offset)
            remaining -= advance
            cursor += advance
    return bases


def deregister_memory_region(
    transfer_engine, registered_blocks, protocol: Optional[str] = None
) -> bool:
    """Return whether the reader can safely free the given blocks.

    NVLink may retain descriptors even when freeing the storage is safe.
    A secondary seed uses a fresh NVLink session for this reason.
    """
    if not registered_blocks:
        return True
    addresses = [address for address, _ in registered_blocks]
    try:
        if transfer_engine.batch_unregister_memory(addresses) == 0:
            return True
    except Exception as e:
        # EAGAIN when the batch call fans out over too many blocks at once, and
        # AttributeError on mooncake builds without the batch entry point.
        logger.debug("Batch deregistration raised (%s).", e)

    if _registration_frees_no_memory(protocol):
        # NVLink tracks a registration by cudaMalloc segment base while these
        # blocks are per-tensor, so the retry below would fail for seconds.
        logger.debug(
            "Leaving %d NVLink weight registrations in place; they hold no "
            "memory to reclaim.",
            len(addresses),
        )
        return True

    # Retrying pays off only while it makes progress: a driver busy with the other
    # ranks clears, a permanent refusal does not.
    logger.debug(
        "Batch deregistration reported an error; sweeping the %d region(s).",
        len(addresses),
    )
    pending = addresses
    for attempt in range(_DEREGISTER_MAX_ATTEMPTS):
        if attempt:
            time.sleep(_DEREGISTER_BACKOFF_S * attempt)
        failed = []
        for address in pending:
            try:
                ret = transfer_engine.unregister_memory(address)
            except Exception:
                failed.append(address)
                continue
            if ret != 0 and ret != _MOONCAKE_ERR_ADDRESS_NOT_REGISTERED:
                failed.append(address)
        if not failed:
            return True
        stalled = len(failed) == len(pending)
        logger.warning(
            "%d of %d weight memory regions still pinned after attempt %d.",
            len(failed),
            len(addresses),
            attempt + 1,
        )
        pending = failed
        if stalled:
            logger.warning(
                "Attempt %d freed none of them, so the remaining addresses are "
                "being refused rather than deferred; not retrying.",
                attempt + 1,
            )
            break

    logger.error(
        "Failed to deregister %d of %d weight memory regions; that memory "
        "stays pinned for the life of the process, and the KV pool sizes "
        "itself around it.",
        len(pending),
        len(addresses),
    )
    return False


def register_memory_region_v1(model, transfer_engine):
    start_tic = time.time()

    weight_mr_dict = {}
    registered_blocks = []
    seen_blocks = set()
    try:
        for name, weight in model.named_parameters(remove_duplicate=False):
            # This legacy path is used when torch is unavailable.
            if getattr(weight, "_remote_instance_row_shard", None) is not None:
                raise UnsupportedWeightLayout(
                    f"Legacy registration cannot export the row shard for {name}"
                )
            weight_mr_dict[name] = (
                weight.data_ptr(),
                weight.numel(),
                weight.element_size(),
            )
            size = weight.numel() * weight.element_size()
            if not size:
                continue
            block = (weight.data_ptr(), size)
            # One registration per byte range; aliases would otherwise register
            # twice, and the second unregister_memory would fail.
            if block not in seen_blocks:
                ret = transfer_engine.register_memory(weight.data_ptr(), size)
                if ret != 0:
                    raise RuntimeError(
                        f"register memory failed for weight {name}, error: {ret}."
                        f"{_registration_failure_hint()}"
                    )
                seen_blocks.add(block)
                registered_blocks.append(block)
    except BaseException:
        _rollback_registration(transfer_engine, registered_blocks)
        raise

    end_tic = time.time()
    logger.debug(f"Register memory region time: {(end_tic - start_tic):.4f}s")
    return weight_mr_dict, registered_blocks


def _disjoint_weight_blocks(blocks):
    """A DLPack view may have its own storage inside a larger allocation."""
    result = []
    end = 0
    for base, size in sorted(blocks, key=lambda block: (block[0], -block[1])):
        if base < end:
            if base + size <= end:
                continue
            raise UnsupportedWeightLayout(
                f"Partially overlapping weight storage at {base:#x} crosses {end:#x}"
            )
        result.append((base, size))
        end = base + size
    return result


def register_memory_region_v2(model, transfer_engine, protocol: Optional[str] = None):
    start_tic = time.time()

    weight_mr_dict = {}
    # Keep the view pointers for reads, but register their backing storage once.
    # A fused weight may have no parameter at the start of its allocation.
    storages = {}
    for name, weight, info in _iter_manifest_parameters(
        model, protocol=protocol, cuda_only=protocol in NVLINK_PROTOCOLS
    ):
        weight_mr_dict[name] = info
        if weight.numel():
            storage = weight.untyped_storage()
            base = storage.data_ptr()
            size = storage.nbytes()
            if not base or not (
                base <= weight.data_ptr()
                and weight.data_ptr() + weight.nbytes <= base + size
            ):
                raise UnsupportedWeightLayout(f"Weight {name} is outside its storage")
            storages[base] = max(storages.get(base, 0), size)

    import torch

    memory_snapshot = torch.cuda.memory.memory_snapshot()
    weight_blocks_for_reg_mr = []
    # Merge adjacent weight blocks only within the same allocator segment.
    for segment in memory_snapshot:
        previous_end = None
        for block in segment.get("blocks", []):
            address = block.get("address")
            if block.get("state") != "active_allocated" or address not in storages:
                continue
            size = block["size"]
            if size < storages.pop(address):
                raise RuntimeError(
                    f"CUDA block at {address:#x} is smaller than its weight storage"
                )
            if address == previous_end:
                start, length = weight_blocks_for_reg_mr[-1]
                weight_blocks_for_reg_mr[-1] = (start, length + size)
            else:
                weight_blocks_for_reg_mr.append((address, size))
            previous_end = address + size

    # K3 shared experts use a raw cudaMalloc IPC pool, invisible to PyTorch.
    # Register each external storage separately in the same rollback scope.
    if storages:
        logger.info(
            "Registering %d weight storage(s) outside the PyTorch allocator "
            "snapshot (%.2f GiB).",
            len(storages),
            sum(storages.values()) / (1 << 30),
        )
        weight_blocks_for_reg_mr.extend(storages.items())

    # Check both snapshot and external ranges before the first registration.
    weight_blocks_for_reg_mr = _disjoint_weight_blocks(weight_blocks_for_reg_mr)
    registered_blocks = []
    try:
        for weight_block in weight_blocks_for_reg_mr:
            address, size = weight_block
            ret = transfer_engine.register_memory(address, size)
            if ret != 0:
                raise RuntimeError(
                    f"register memory failed for weight block at address "
                    f"{address} with size {size}, error: {ret}."
                    f"{_registration_failure_hint()}"
                )
            registered_blocks.append(weight_block)
    except BaseException:
        _rollback_registration(transfer_engine, registered_blocks, protocol)
        raise

    end_tic = time.time()
    logger.debug(f"Register memory region v2 time: {(end_tic - start_tic):.4f}s")
    return weight_mr_dict, registered_blocks
