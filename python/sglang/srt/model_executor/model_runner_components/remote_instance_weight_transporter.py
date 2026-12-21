from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Optional

import msgspec
import torch

from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
    get_ib_devices_for_gpu,
)
from sglang.srt.environ import envs
from sglang.srt.model_loader.remote_instance_weight_loader_utils import (
    INTRA_NVLINK_PROTOCOL,
    MNNVL_PROTOCOL,
    NVLINK_PROTOCOLS,
    RemoteInstanceWeightLoaderBackend,
    WeightInfo,
    WeightRegistrationRollbackError,
    get_remote_instance_transfer_engine_info_per_rank,
    register_memory_region,
)
from sglang.srt.model_loader.weight_mem_pool import weight_mem_pool_requested
from sglang.srt.runtime_context import get_model, get_parallel
from sglang.srt.utils.network import NetworkAddress, get_local_ip_auto
from sglang.srt.utils.nvlink_fabric_utils import (
    NvlinkFabricIdentity,
    get_nvlink_fabric_identity,
)
from sglang.srt.weight_cache.protocol import compute_global_rank

logger = logging.getLogger(__name__)

# Weights land in one allocator as a whole, so a handful answers for all of the
# tens of thousands a model has.
_VMM_PROBE_SAMPLE = 8


@dataclass(slots=True, kw_only=True)
class _TransportEndpoint:
    # One engine per transport: initialize() bakes it in.
    protocol: str
    engine: Any
    session_id: str
    fabric_identity: Optional[NvlinkFabricIdentity] = None
    weight_info: Optional[dict[str, WeightInfo]] = None

    def to_payload(self) -> dict:
        return {
            "session_id": self.session_id,
            "weights_info_dict": self.weight_info,
            "protocol": self.protocol,
            "fabric_identity": (
                msgspec.structs.asdict(self.fabric_identity)
                if self.fabric_identity is not None
                else None
            ),
        }


@dataclass(slots=True, kw_only=True)
class RemoteInstanceWeightTransporter:
    get_model: Callable[[], torch.nn.Module]
    gpu_id: int
    rank: int = field(init=False)
    is_draft_worker: bool = False
    endpoints: dict[str, _TransportEndpoint] = field(default_factory=dict)
    fabric_identity: Optional[NvlinkFabricIdentity] = None
    _nixl_manager: Optional[Any] = None

    def __post_init__(self):
        # Capture the shard before the runner's construction scope exits.
        # TP ranks repeat across pipeline stages, which own different weights.
        parallel = get_parallel()
        self.rank = compute_global_rank(
            parallel.tp_size, parallel.pp_rank, parallel.tp_rank
        )

    @property
    def engine(self) -> Optional[Any]:
        endpoint = self._primary_endpoint()
        return endpoint.engine if endpoint is not None else None

    @property
    def session_id(self) -> str:
        endpoint = self._primary_endpoint()
        return endpoint.session_id if endpoint is not None else ""

    @property
    def protocol(self) -> Optional[str]:
        endpoint = self._primary_endpoint()
        return endpoint.protocol if endpoint is not None else None

    @property
    def weight_info(self) -> Optional[dict[str, WeightInfo]]:
        endpoint = self._primary_endpoint()
        return endpoint.weight_info if endpoint is not None else None

    @weight_info.setter
    def weight_info(self, value) -> None:
        endpoint = self._primary_endpoint()
        if endpoint is not None:
            endpoint.weight_info = value

    def _primary_endpoint(self) -> Optional[_TransportEndpoint]:
        # A seed with several endpoints reports the NIC one, the endpoint every
        # peer can reach; a client has built exactly one.
        # Registration can replace the entire mapping in the background.
        endpoints = self.endpoints
        for protocol, endpoint in endpoints.items():
            if protocol not in NVLINK_PROTOCOLS:
                return endpoint
        return next(iter(endpoints.values()), None)

    @property
    def model(self) -> torch.nn.Module:
        return self.get_model()

    def init_engine(self):
        try:
            # Assigned by the driver at boot, so it is fixed for the process.
            self.fabric_identity = get_nvlink_fabric_identity(self.gpu_id)
            is_reader = (
                get_model().remote_instance_weight_loader_seed_instance_ip is not None
            )
            if is_reader:
                configured = envs.SGLANG_REMOTE_INSTANCE_PROTOCOL.get()
                protocols = (
                    (configured,) if configured else self._probe_seed_protocols()
                )
            else:
                protocols = self._protocols_to_serve()
        except (ImportError, OSError, RuntimeError, ValueError):
            # Leave the endpoint empty so the loader can vote for fallback.
            logger.warning(
                "Cannot initialize remote-instance transports for GPU %s.",
                self.gpu_id,
                exc_info=True,
            )
            return
        self._add_endpoints(protocols, first_only=is_reader)

    def _add_endpoints(self, protocols: tuple[str, ...], *, first_only=False) -> None:
        # A reader has at most one endpoint. Reuse its NIC for serving,
        # but start a fresh NVLink session as unregister is best effort.
        endpoints = {
            protocol: endpoint
            for protocol, endpoint in self.endpoints.items()
            if protocol not in NVLINK_PROTOCOLS
        }
        for protocol in protocols:
            if protocol not in endpoints:
                endpoint = self._build_endpoint(protocol)
                if endpoint is None:
                    continue
                endpoints[protocol] = endpoint
            # A reader uses the fastest reachable transport its build supports.
            if first_only:
                break
        self.endpoints = endpoints

    def _protocols_to_serve(self) -> tuple[str, ...]:
        configured = envs.SGLANG_REMOTE_INSTANCE_PROTOCOL.get()
        if configured:
            return (configured,)
        return (*self._servable_nvlink_protocols(), envs.MOONCAKE_PROTOCOL.get())

    def _servable_nvlink_protocols(self) -> tuple[str, ...]:
        # nvlink_intra is CUDA IPC, so only the client knows whether it landed on
        # this host. MNNVL needs a clique to publish.
        protocols = []
        # CUDA IPC cannot export the fabric pool's memory. Read off the knob, not
        # the weights: endpoints are built before load_model.
        if not weight_mem_pool_requested():
            protocols.append(INTRA_NVLINK_PROTOCOL)
        if self.fabric_identity is not None:
            protocols.append(MNNVL_PROTOCOL)
        return tuple(protocols)

    @staticmethod
    @contextmanager
    def _mooncake_transport_env(protocol: str):
        """Make mooncake install ``protocol`` for the engine built inside.

        initialize() takes a protocol but picks the transport from these two
        variables, so setting them per call is what lets one process hold
        engines on different transports.
        """
        # Mutually exclusive by mooncake's own rule.
        wanted = (
            (envs.MC_INTRANODE_NVLINK, protocol == INTRA_NVLINK_PROTOCOL),
            (envs.MC_FORCE_MNNVL, protocol == MNNVL_PROTOCOL),
        )
        saved = [(env, env.is_set(), env.get()) for env, _ in wanted]
        try:
            for env, enable in wanted:
                # Cleared, not set false: mooncake uses getenv, to which the
                # string "False" is as true as "1".
                env.set(True) if enable else env.clear()
            yield
        finally:
            for env, was_set, value in saved:
                env.set(value) if was_set else env.clear()

    def _build_endpoint(self, protocol: str) -> Optional[_TransportEndpoint]:
        # Resolved per rank: these accept a {gpu_id: devices} mapping mooncake
        # cannot parse, and it would take every NIC on every rank instead.
        configured_device = (
            envs.SGLANG_REMOTE_INSTANCE_IB_DEVICE.get() or envs.MOONCAKE_DEVICE.get()
        )
        try:
            ib_device = get_ib_devices_for_gpu(configured_device, self.gpu_id)
        except ValueError:
            logger.warning(
                "No IB device configured for GPU %s; letting mooncake select "
                "the HCA for remote-instance transfers.",
                self.gpu_id,
            )
            ib_device = None
        try:
            from mooncake.engine import TransferEngine

            local_ip = get_local_ip_auto()
            engine = TransferEngine()
            with self._mooncake_transport_env(protocol):
                result = engine.initialize(
                    local_ip, "P2PHANDSHAKE", protocol, ib_device or ""
                )
                if result not in (0, None):
                    raise RuntimeError(f"TransferEngine.initialize returned {result}")
            session_id = NetworkAddress(
                local_ip, engine.get_rpc_port()
            ).to_host_port_str()
        except Exception:
            # A build without this transport compiled in refuses it here.
            logger.warning(
                "Cannot initialize a mooncake TransferEngine on protocol=%s for "
                "GPU %s; that transport will not be offered.",
                protocol,
                self.gpu_id,
                exc_info=True,
            )
            return None
        logger.info(
            "Remote-instance TransferEngine on GPU %s using protocol=%s, "
            "ib_device=%r (empty means mooncake selects), fabric=%s.",
            self.gpu_id,
            protocol,
            ib_device or "",
            self.fabric_identity or "none",
        )
        return _TransportEndpoint(
            protocol=protocol,
            engine=engine,
            session_id=session_id,
            fabric_identity=(
                self.fabric_identity if protocol in NVLINK_PROTOCOLS else None
            ),
        )

    def _probe_seed_protocols(self) -> tuple[str, ...]:
        # Runs before any engine exists, so it asks over HTTP, not the fabric.
        seed_ip = get_model().remote_instance_weight_loader_seed_instance_ip
        seed_port = get_model().remote_instance_weight_loader_seed_instance_service_port
        if seed_ip is None or seed_port is None:
            return (envs.MOONCAKE_PROTOCOL.get(),)

        seed_info = get_remote_instance_transfer_engine_info_per_rank(
            f"http://{seed_ip}:{seed_port}", self.rank
        )
        if seed_info is None or seed_info.protocol is None:
            return (envs.MOONCAKE_PROTOCOL.get(),)

        offered = seed_info.offered_protocols()
        local_host = get_local_ip_auto() if INTRA_NVLINK_PROTOCOL in offered else None
        reachable = tuple(
            protocol
            for protocol in NVLINK_PROTOCOLS
            if protocol in offered
            and seed_info.endpoint_for(
                protocol=protocol,
                fabric=self.fabric_identity,
                local_host=local_host,
            )
            is not None
        )
        candidates = reachable + tuple(p for p in offered if p not in NVLINK_PROTOCOLS)
        if not candidates:
            logger.warning(
                "GPU %s cannot reach any transport offered by its seed (%s).",
                self.gpu_id,
                offered,
            )
        return candidates

    def maybe_register_and_publish_weight_info(self) -> None:
        config = get_model()
        if (
            # A reader also initializes an engine, but only explicit seeds
            # have a bootstrap server and need permanent registrations.
            config.remote_instance_weight_loader_start_seed_via_transfer_engine
            # The draft shares the target's rank, the bootstrap server's
            # key, so publishing here would replace the target's manifest.
            and not self.is_draft_worker
            # ModelExpress owns TransferEngine memory registration and metadata
            # publishing for backend=modelexpress. Re-registering here would
            # overlap the same weight buffers.
            and config.remote_instance_weight_loader_backend
            != RemoteInstanceWeightLoaderBackend.MODELEXPRESS
            and self.weight_info is None
        ):
            # Disk fallback can leave a complete model without a reader
            # engine. Build local seed transports on the runner thread since
            # Mooncake reads process-wide environment variables at init.
            if (
                not self.endpoints
                or config.remote_instance_weight_loader_seed_instance_ip is not None
            ):
                self._add_endpoints(self._protocols_to_serve())
                if not self.endpoints:
                    logger.error(
                        "No local transport could initialize for rank=%s. "
                        "This rank cannot publish seed weights.",
                        self.rank,
                    )
                    return
            # Off the startup path: ibv_reg_mr runs once per NIC per block,
            # ~90s over 16 NICs, and none of it is needed for this rank to
            # serve. A client arriving before it lands disk-loads.
            threading.Thread(
                target=self._register_and_publish_weight_info,
                name=f"weight-mr-register-{self.rank}",
                daemon=True,
            ).start()

    def _register_and_publish_weight_info(self) -> None:
        try:
            # A fresh thread carries no CUDA context, which the NVLink transports
            # need: they register through cuMemGetAddressRange and would fail
            # with CUDA_ERROR_INVALID_CONTEXT (201).
            torch.cuda.set_device(self.gpu_id)
            self._register_each_endpoint()
            if not self.endpoints:
                logger.error(
                    "No transport could register the weights for rank=%s; "
                    "this instance will not be usable as a remote-instance seed.",
                    self.rank,
                )
                return
            self._register_to_engine_info_bootstrap()
        except Exception:
            logger.exception(
                "Failed to register weight memory for rank=%s; this instance "
                "will not be usable as a remote-instance seed.",
                self.rank,
            )

    def _register_each_endpoint(self) -> None:
        """Register the weights with every endpoint, dropping those that refuse.

        One transport's refusal is not the others': CUDA IPC cannot export
        VMM-backed memory, so a seed on the fabric pool has nvlink_intra fail on
        the same buffers MNNVL and the NIC accept. Letting that out would leave
        the instance serving nothing over the transports that work.
        """
        # Keep the old endpoints and their manifests intact until all
        # transports have finished, without holding a lock during registration.
        registered = {}
        for protocol, endpoint in self.endpoints.items():
            try:
                # Never deregistered: the seed serves handles out of this for the
                # life of the process.
                weight_info, blocks = register_memory_region(
                    self.model, endpoint.engine, protocol=endpoint.protocol
                )
            except WeightRegistrationRollbackError:
                # Nothing has been published on this endpoint. Dropping it
                # permits native teardown while the runner still owns the model.
                logger.exception(
                    "Weight registration rollback failed for rank=%s, protocol=%s. "
                    "Withdrawing this endpoint. Some regions may remain registered.",
                    self.rank,
                    protocol,
                )
                continue
            except Exception:
                logger.warning(
                    "Not offering %s for rank=%s: registering the weights "
                    "with it failed.",
                    protocol,
                    self.rank,
                    exc_info=True,
                )
                continue
            if not blocks:
                # A model always has parameters, so registering none of them means
                # the walk could not see where they live.
                logger.error(
                    "Not offering %s for rank=%s: the weights registered as "
                    "zero regions, so nothing was published for a client to "
                    "read.",
                    protocol,
                    self.rank,
                )
                continue
            registered[protocol] = replace(endpoint, weight_info=weight_info)

        self._drop_endpoints_that_registered_nothing(registered)
        self.endpoints = registered

    def _drop_endpoints_that_registered_nothing(
        self, registered: dict[str, _TransportEndpoint]
    ) -> None:
        """Stop offering MNNVL when its registration cannot have taken.

        See weight_mem_pool.py for why mooncake reports success there without
        registering anything. Offering the endpoint anyway costs every client a
        full handshake, registration and transfer before it reads `Requested
        address ... not found!` and disk-loads.
        """
        if MNNVL_PROTOCOL not in registered:
            return
        if self._weights_are_vmm_backed() is not False:
            return
        del registered[MNNVL_PROTOCOL]
        logger.error(
            "Not offering %s for rank=%s: the weights are not "
            "cuMemCreate-backed, so mooncake registered no fabric handle for "
            "them (its own log says 'not allocated by cuMemCreate'). Serving "
            "%s instead. Set SGLANG_REMOTE_INSTANCE_WEIGHT_MEM_POOL=NVLINK to "
            "allocate the weights from a fabric-capable pool.",
            MNNVL_PROTOCOL,
            self.rank,
            tuple(registered) or "nothing",
        )

    def _weights_are_vmm_backed(self) -> Optional[bool]:
        """Whether the weights came from cuMemCreate. None when unprobeable.

        Unprobeable is not a failure: missing driver bindings say nothing about
        what mooncake's own registration managed, so the caller keeps the
        endpoint rather than dropping one that works.
        """
        try:
            from sglang.srt.utils.cuda_vmm_utils import is_vmm_pointer
        except ImportError:
            logger.debug("No CUDA VMM bindings; cannot probe the weight allocator.")
            return None

        probed = 0
        try:
            # remove_duplicate=False to match the set register_memory_region walks.
            for _, weight in self.model.named_parameters(remove_duplicate=False):
                if weight.numel() == 0:
                    continue
                if not is_vmm_pointer(weight.data_ptr()):
                    return False
                probed += 1
                if probed >= _VMM_PROBE_SAMPLE:
                    break
        except Exception:
            logger.debug("Weight allocator probe raised.", exc_info=True)
            return None
        return True if probed else None

    def _register_to_engine_info_bootstrap(self: RemoteInstanceWeightTransporter):
        """Register transfer engine info with the EngineInfoBootstrapServer via HTTP PUT.

        The bootstrap server runs on node_rank==0. For multi-node setups, the
        host is derived from dist_init_addr. For single-node, use 127.0.0.1.
        """
        import requests as http_requests

        if get_parallel().dist_init_addr:
            # Multi-node: bootstrap server is on the head node (node_rank==0).
            # Derive host from dist_init_addr (shared across all nodes).
            bootstrap_host = (
                NetworkAddress.parse(get_parallel().dist_init_addr).resolved().host
            )
        else:
            bootstrap_host = "127.0.0.1"

        bootstrap_port = get_model().engine_info_bootstrap_port
        bootstrap_na = NetworkAddress(bootstrap_host, bootstrap_port)
        url = f"{bootstrap_na.to_url()}/register_transfer_engine_info"

        # The NIC endpoint is primary, so a client too old to read "alternates"
        # still lands on one it can reach.
        primary = self._primary_endpoint()
        if primary is None:
            logger.error("No transfer engine to publish for rank=%s.", self.rank)
            return
        info = primary.to_payload()
        info["alternates"] = [
            endpoint.to_payload()
            for protocol, endpoint in self.endpoints.items()
            if protocol != primary.protocol
        ]
        # Keep the legacy wire key. For PP=1 the value is still the TP rank.
        payload = {"tp_rank": self.rank, "transfer_engine_info": info}

        try:
            resp = http_requests.put(url, json=payload, timeout=5)
            if resp.status_code == 200:
                logger.info(
                    f"Registered transfer engine info for rank={self.rank} "
                    f"with bootstrap server at {bootstrap_na}"
                )
            else:
                logger.error(
                    f"Failed to register transfer engine info for rank={self.rank}: "
                    f"{resp.status_code}, {resp.text}"
                )
        except Exception as e:
            logger.error(
                f"Failed to register transfer engine info for rank={self.rank}: {e}"
            )
