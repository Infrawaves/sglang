import contextlib
import ctypes
import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Dict, List, Optional, Tuple

import msgspec
import requests
import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
    SidecarPoolSpec,
    disabled_l3_layout,
    l3_page_span,
)
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import DevicePoolEntry
from sglang.srt.mem_cache.pool_host import HostKVCache, HostTensorAllocator
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.srt.mem_cache.storage_page_group import (
    GroupReadPlan,
    group_segments,
    plan_group_reads,
    regroup_layout,
    segment_suffix,
)
from sglang.srt.observability.metrics_collector import (
    StorageMetrics,
    hicache_diagnostic_metrics_enabled,
)

DEFAULT_LOCAL_BUFFER_SIZE = 16 * 1024 * 1024  # 16 MB
SETUP_TIMEOUT = 600  # 10min
DEFAULT_TENANT_ID = "default"

logger = logging.getLogger(__name__)


class _ObjectLayout(msgspec.Struct, frozen=True):
    """How one PoolTransfer's pages map onto Mooncake objects."""

    # Tagged object keys, page-major: page i owns keys[i * objects_per_page:].
    keys: List[str]
    objects_per_page: int
    # Zipped with keys; an entry is a list when one object spans several
    # host segments. None for existence-only layouts.
    buffer_ptrs: Optional[List[Any]] = None
    buffer_sizes: Optional[List[Any]] = None
    # This rank does no L3 IO for the pool; report every page present and done.
    skip_io: bool = False


def _object_nbytes(size: Any) -> int:
    return sum(size) if isinstance(size, Sequence) else size


def _as_list(value: Any) -> list:
    return list(value) if isinstance(value, Sequence) else [value]


class MooncakeHostTensorAllocator(HostTensorAllocator):
    def __init__(self):
        super().__init__()
        from mooncake.store import MooncakeHostMemAllocator

        self.allocator = MooncakeHostMemAllocator()
        self.ptr = None

    def allocate(
        self, dims: tuple, dtype: torch.dtype, device: str = "cpu"
    ) -> torch.Tensor:
        """
        Allocates memory using MooncakeHostMemAllocator and wraps it in a PyTorch tensor.
        """
        self.dims = dims
        self.dtype = dtype
        size = 1
        for d in dims:
            size *= d
        size *= torch.tensor([], dtype=self.dtype).element_size()
        ptr_int = self.allocator.alloc(size)
        if not ptr_int:
            raise RuntimeError(
                f"MooncakeHostMemAllocator.alloc returned a null pointer for "
                f"{size / 1024**3:.3f} GB ({size} bytes); the mooncake host memory "
                f"allocator could not map the segment (check host memory "
                f"availability and the mooncake allocator logs)."
            )
        self.ptr = ptr_int
        c_type = ctypes.c_byte * size
        c_array = c_type.from_address(ptr_int)

        tensor = torch.frombuffer(c_array, dtype=torch.uint8, count=size)

        if dtype != torch.uint8:
            element_size = torch.tensor([], dtype=dtype).element_size()
            assert size % element_size == 0, "Size must be divisible by element size"
            tensor = tensor.view(dtype)

        return tensor.view(dims)


def _parse_global_segment_size(value) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        s = value.strip().lower()
        if s.endswith("gb"):
            num = s[:-2].strip()
            if not num:
                raise ValueError(
                    "Invalid global_segment_size: missing number before 'gb'"
                )
            return int(num) * 1024 * 1024 * 1024
        return int(s)
    return int(value)


def _normalize_tenant_id(value) -> str:
    if value is None:
        return DEFAULT_TENANT_ID
    tenant_id = str(value).strip()
    return tenant_id if tenant_id else DEFAULT_TENANT_ID


@dataclass
class MooncakeStoreConfig:
    local_hostname: str
    metadata_server: str
    global_segment_size: int
    protocol: str
    device_name: str
    master_server_address: str
    master_metrics_port: int
    check_server: bool
    standalone_storage: bool
    client_server_address: str
    enable_ssd_offload: bool = False
    ssd_offload_path: Optional[str] = None
    tenant_id: str = DEFAULT_TENANT_ID
    # TCP and other staged GPU transports need space for in-flight transfers.
    local_buffer_size: int = DEFAULT_LOCAL_BUFFER_SIZE

    def __post_init__(self):
        self.local_buffer_size = int(self.local_buffer_size)
        if self.local_buffer_size < 0:
            raise ValueError("local_buffer_size must be non-negative")

    @staticmethod
    def load(extra_config: Optional[dict] = None) -> "MooncakeStoreConfig":
        if extra_config and (
            extra_config.get("master_server_address") is not None
            or extra_config.get("client_server_address") is not None
        ):
            config = MooncakeStoreConfig.load_from_extra_config(extra_config)
            logger.info("Mooncake Configuration loaded from extra_config successfully.")

        elif envs.SGLANG_HICACHE_MOONCAKE_CONFIG_PATH.is_set():
            config = MooncakeStoreConfig.from_file()
            logger.info("Mooncake Configuration loaded from file successfully.")

        else:
            config = MooncakeStoreConfig.load_from_env()
            logger.info("Mooncake Configuration loaded from env successfully.")

        return config

    @staticmethod
    def _resolve_local_hostname(overrides: Optional[dict] = None) -> str:
        """Resolve local_hostname for the current process.

        Process environment takes precedence over config overrides so multi-node
        runtime attach can broadcast shared extra_config while each node uses its
        own MOONCAKE_LOCAL_HOSTNAME / LOCAL_HOSTNAME.
        """
        if envs.MOONCAKE_LOCAL_HOSTNAME.is_set():
            return envs.MOONCAKE_LOCAL_HOSTNAME.get()
        local_hostname = os.getenv("LOCAL_HOSTNAME")
        if local_hostname:
            return local_hostname
        if overrides is not None:
            value = overrides.get("local_hostname")
            if value:
                return value
        return envs.MOONCAKE_LOCAL_HOSTNAME.default

    @staticmethod
    def from_file() -> "MooncakeStoreConfig":
        """Load the config from a JSON file."""
        if not envs.SGLANG_HICACHE_MOONCAKE_CONFIG_PATH.is_set():
            raise RuntimeError(
                f"Config file path not set. Please set {envs.SGLANG_HICACHE_MOONCAKE_CONFIG_PATH.name}"
            )
        file_path = envs.SGLANG_HICACHE_MOONCAKE_CONFIG_PATH.get()
        try:
            with open(file_path) as fin:
                config = json.load(fin)
        except Exception as e:
            raise RuntimeError(f"Failed to load config from {file_path}: {str(e)}")

        if (
            "master_server_address" not in config
            and "client_server_address" not in config
        ):
            raise ValueError(
                "Either master_server_address or client_server_address is required in config file"
            )

        return MooncakeStoreConfig(
            local_hostname=MooncakeStoreConfig._resolve_local_hostname(config),
            metadata_server=config.get(
                "metadata_server", envs.MOONCAKE_TE_META_DATA_SERVER.default
            ),
            global_segment_size=_parse_global_segment_size(
                config.get(
                    "global_segment_size", envs.MOONCAKE_GLOBAL_SEGMENT_SIZE.default
                )
            ),
            # Fall back to MOONCAKE_PROTOCOL (not its default) so an image or
            # deployment that sets it, e.g. MOONCAKE_PROTOCOL=efa, is honored
            # when the config file omits "protocol".
            protocol=config.get("protocol", envs.MOONCAKE_PROTOCOL.get()),
            device_name=config.get("device_name", envs.MOONCAKE_DEVICE.default),
            master_server_address=config.get(
                "master_server_address", envs.MOONCAKE_MASTER.default
            ),
            master_metrics_port=config.get(
                "master_metrics_port", envs.MOONCAKE_MASTER_METRICS_PORT.default
            ),
            check_server=config.get("check_server", envs.MOONCAKE_CHECK_SERVER.default),
            standalone_storage=config.get(
                "standalone_storage", envs.MOONCAKE_STANDALONE_STORAGE.default
            ),
            client_server_address=config.get(
                "client_server_address", envs.MOONCAKE_CLIENT.default
            ),
            enable_ssd_offload=config.get(
                "enable_ssd_offload", envs.MOONCAKE_ENABLE_SSD_OFFLOAD.default
            ),
            ssd_offload_path=config.get(
                "ssd_offload_path", envs.MOONCAKE_OFFLOAD_FILE_STORAGE_PATH.default
            ),
            tenant_id=_normalize_tenant_id(
                config.get("tenant_id", envs.MOONCAKE_TENANT_ID.default)
            ),
            local_buffer_size=config.get(
                "local_buffer_size", DEFAULT_LOCAL_BUFFER_SIZE
            ),
        )

    @staticmethod
    def load_from_env() -> "MooncakeStoreConfig":
        """Load config from a file specified in the environment variable.
        export MOONCAKE_MASTER=10.13.3.232:50051
        export MOONCAKE_PROTOCOL="rdma"
        export MOONCAKE_DEVICE=""
        export MOONCAKE_TE_META_DATA_SERVER="P2PHANDSHAKE"
        """
        # other required environment variables...
        if not envs.MOONCAKE_MASTER.is_set() and not envs.MOONCAKE_CLIENT.is_set():
            raise ValueError(
                "Either the environment variable 'MOONCAKE_MASTER' or 'MOONCAKE_CLIENT' is not set."
            )

        return MooncakeStoreConfig(
            local_hostname=MooncakeStoreConfig._resolve_local_hostname(),
            metadata_server=envs.MOONCAKE_TE_META_DATA_SERVER.get(),
            global_segment_size=_parse_global_segment_size(
                envs.MOONCAKE_GLOBAL_SEGMENT_SIZE.get()
            ),
            protocol=envs.MOONCAKE_PROTOCOL.get(),
            device_name=envs.MOONCAKE_DEVICE.get(),
            master_server_address=envs.MOONCAKE_MASTER.get(),
            master_metrics_port=envs.MOONCAKE_MASTER_METRICS_PORT.get(),
            check_server=envs.MOONCAKE_CHECK_SERVER.get(),
            standalone_storage=envs.MOONCAKE_STANDALONE_STORAGE.get(),
            client_server_address=envs.MOONCAKE_CLIENT.get(),
            enable_ssd_offload=envs.MOONCAKE_ENABLE_SSD_OFFLOAD.get(),
            ssd_offload_path=envs.MOONCAKE_OFFLOAD_FILE_STORAGE_PATH.get(),
            tenant_id=_normalize_tenant_id(envs.MOONCAKE_TENANT_ID.get()),
        )

    @staticmethod
    def load_from_extra_config(extra_config: dict) -> "MooncakeStoreConfig":
        """Load config from extra_config dictionary."""
        if (
            "master_server_address" not in extra_config
            and "client_server_address" not in extra_config
        ):
            raise ValueError(
                "Either master_server_address or client_server_address is required in extra_config"
            )

        return MooncakeStoreConfig(
            local_hostname=MooncakeStoreConfig._resolve_local_hostname(extra_config),
            metadata_server=extra_config.get(
                "metadata_server", envs.MOONCAKE_TE_META_DATA_SERVER.default
            ),
            global_segment_size=_parse_global_segment_size(
                extra_config.get(
                    "global_segment_size", envs.MOONCAKE_GLOBAL_SEGMENT_SIZE.default
                )
            ),
            # See from_file(): honor MOONCAKE_PROTOCOL when "protocol" is omitted.
            protocol=extra_config.get("protocol", envs.MOONCAKE_PROTOCOL.get()),
            device_name=extra_config.get("device_name", envs.MOONCAKE_DEVICE.default),
            master_server_address=extra_config.get(
                "master_server_address", envs.MOONCAKE_MASTER.default
            ),
            master_metrics_port=extra_config.get(
                "master_metrics_port", envs.MOONCAKE_MASTER_METRICS_PORT.default
            ),
            check_server=extra_config.get(
                "check_server", envs.MOONCAKE_CHECK_SERVER.default
            ),
            standalone_storage=extra_config.get(
                "standalone_storage", envs.MOONCAKE_STANDALONE_STORAGE.default
            ),
            client_server_address=extra_config.get(
                "client_server_address", envs.MOONCAKE_CLIENT.default
            ),
            enable_ssd_offload=extra_config.get(
                "enable_ssd_offload", envs.MOONCAKE_ENABLE_SSD_OFFLOAD.default
            ),
            ssd_offload_path=extra_config.get(
                "ssd_offload_path", envs.MOONCAKE_OFFLOAD_FILE_STORAGE_PATH.default
            ),
            tenant_id=_normalize_tenant_id(
                extra_config.get("tenant_id", envs.MOONCAKE_TENANT_ID.default)
            ),
            local_buffer_size=extra_config.get(
                "local_buffer_size", DEFAULT_LOCAL_BUFFER_SIZE
            ),
        )


class MooncakeBaseStore:
    def __init__(self):
        self.store = None
        self.config = None

    def _import_mooncake_store(self):
        try:
            from mooncake.store import MooncakeDistributedStore

            return MooncakeDistributedStore
        except ImportError as e:
            raise ImportError(
                "Please install mooncake by following the instructions at "
                "https://kvcache-ai.github.io/Mooncake/getting_started/build.html "
                "to run SGLang with MooncakeConnector."
            ) from e

    def _replicate_config_supports(self, field: str) -> bool:
        cls = getattr(self, "_replicate_config_cls", None)
        if cls is None:
            return False
        if hasattr(cls, field):
            return True
        try:
            return hasattr(cls(), field)
        except Exception:
            return False

    def _import_mooncake_group_semantics(self):
        try:
            from mooncake.store import ReplicateConfig
        except ImportError:
            return None, False

        supports_group_ids = hasattr(ReplicateConfig, "group_ids")
        if not supports_group_ids:
            try:
                supports_group_ids = hasattr(ReplicateConfig(), "group_ids")
            except Exception:
                supports_group_ids = False
        return ReplicateConfig, supports_group_ids

    def _load_config(self, storage_config: Any = None):
        extra_config = (
            getattr(storage_config, "extra_config", None) if storage_config else None
        )
        return MooncakeStoreConfig.load(extra_config)

    def register_buffer(self, tensor: torch.Tensor):
        if self.store is None:
            raise RuntimeError("Mooncake store is not initialized.")
        ptr = tensor.data_ptr()
        size = tensor.numel() * tensor.element_size()
        if size == 0:
            # conv-only models have a 0-element ssm state; nothing to register
            return
        ret_code = self.store.register_buffer(ptr, size)
        if ret_code != 0:
            logger.error(f"Failed to register buffer, error code: {ret_code}")
            raise RuntimeError(
                f"Failed to register buffer to Mooncake Store, error code: {ret_code}"
            )

    def unregister_buffer(self, tensor: torch.Tensor) -> None:
        if self.store is None:
            return
        size = tensor.numel() * tensor.element_size()
        if size == 0:
            return
        unregister = getattr(self.store, "unregister_buffer", None)
        if unregister is None:
            return
        try:
            ret_code = unregister(tensor.data_ptr())
        except Exception:
            logger.exception("Failed to unregister buffer from Mooncake Store")
            return
        if ret_code not in (0, None):
            logger.warning(
                "Failed to unregister buffer from Mooncake Store, error code: %s",
                ret_code,
            )

    @cached_property
    def _has_request_context_support(self) -> bool:
        """Check if the installed MooncakeDistributedStore supports request context propagation.

        Result is cached on first access since the installed Mooncake
        version is fixed for the lifetime of the process. Storage methods are
        sometimes exercised on partially built instances in unit tests, so a
        missing ``store`` is treated as *no support* rather than an error.
        """
        store = getattr(self, "store", None)
        return store is not None and hasattr(type(store), "set_request_context")

    def set_request_context(
        self,
        request_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        span_id: Optional[str] = None,
        parent_span_id: Optional[str] = None,
        caller_id: Optional[str] = None,
        caller_role: Optional[str] = None,
    ):
        """Set per-request context on the calling thread.

        The context is propagated as an out-of-band attachment on subsequent
        store RPC calls (put, get, batch operations, etc.) and logged by the
        Mooncake master.  Fields left as None keep their previous value (or
        remain empty on the first call).

        Args:
            request_id: Application-level correlation id.
            trace_id: Distributed trace id.
            span_id: Current span id.
            parent_span_id: Parent span id.
            caller_id: Which dummy-client / TP rank issued the RPC (which
                client). always-on, independent of tracing.
            caller_role: Caller's thread role, e.g. prefetch / backup. Which
                thread within the client. always-on, independent of tracing.
        """
        store = getattr(self, "store", None)
        if store is None:
            return
        if not self._has_request_context_support:
            return
        store.set_request_context(
            request_id=request_id,
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            caller_id=caller_id,
            caller_role=caller_role,
        )

    def clear_request_context(self):
        """Clear the per-request context on the calling thread."""
        store = getattr(self, "store", None)
        if store is None:
            return
        if not self._has_request_context_support:
            return
        store.clear_request_context()

    @contextlib.contextmanager
    def request_context(
        self,
        request_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        span_id: Optional[str] = None,
        parent_span_id: Optional[str] = None,
        caller_id: Optional[str] = None,
        caller_role: Optional[str] = None,
    ):
        """Context manager that sets request context for the duration of the block.

        Usage::

            with store.request_context(request_id="req-001", trace_id="trace-abc"):
                store.put(key, value)
            # context is automatically cleared after the block
        """
        self.set_request_context(
            request_id=request_id,
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            caller_id=caller_id,
            caller_role=caller_role,
        )
        try:
            yield
        finally:
            self.clear_request_context()


class MooncakeStore(HiCacheStorage, MooncakeBaseStore):
    # Pages per KV/draft object; __init__ sets it from the storage config.
    storage_page_group = 1
    # Pools stored inside the KV object; set by on_host_pools_registered().
    bundled_pools: tuple = ()
    kda_node_aggregate = None
    mla_dcp_node_aggregate = None
    refresh_disk_on_put_exists = False

    @staticmethod
    def _standalone_required_bytes(mem_pool: Any) -> int:
        """Compute total bytes of host buffers that must be visible to the real client.

        In standalone (dummy client) mode, the real mooncake_client process needs
        to map any host buffers we will later pass by pointer via register_buffer().
        For hybrid models, that includes KV + sidecar pools (e.g. Mamba temporal/conv).
        """
        # Prefer a generic "hybrid pool" accessor when present.
        total = 0
        seen_ptrs: set[int] = set()

        def _add_tensor(t: Optional[torch.Tensor]):
            nonlocal total
            if t is None:
                return
            try:
                ptr = int(t.data_ptr())
            except Exception:
                return
            if ptr in seen_ptrs:
                return
            seen_ptrs.add(ptr)
            total += int(t.numel() * t.element_size())

        # Always include the anchor KV buffer if present.
        _add_tensor(getattr(mem_pool, "kv_buffer", None))

        # HostPoolGroup: include each pool's hybrid buffers when available.
        entries = getattr(mem_pool, "entries", None)
        if entries:
            for entry in entries:
                host_pool = getattr(entry, "host_pool", None)
                if host_pool is None:
                    continue
                # KV pool anchor memory is already covered, but harmless if added twice.
                _add_tensor(getattr(host_pool, "kv_buffer", None))
                for buf in getattr(host_pool, "get_hybrid_pool_buffer", lambda: [])():
                    _add_tensor(buf)
            return total

        # Single HostKVCache-like pool: add its sidecar buffers if any.
        for buf in getattr(mem_pool, "get_hybrid_pool_buffer", lambda: [])():
            _add_tensor(buf)
        return total

    def __init__(
        self, storage_config: HiCacheStorageConfig = None, mem_pool: HostKVCache = None
    ):
        MooncakeBaseStore.__init__(self)
        self.dcp_size = storage_config.dcp_size if storage_config is not None else 1
        self.mem_pool_host: Optional[HostKVCache] = None
        MooncakeDistributedStore = self._import_mooncake_store()
        self._replicate_config_cls, self._supports_group_ids = (
            self._import_mooncake_group_semantics()
        )
        # Mooncake builds with ReplicateConfig.session_ids publish the writing
        # session on their stored KV events.
        self._supports_session_ids = self._replicate_config_supports("session_ids")
        try:
            self.store = MooncakeDistributedStore()

            self.config = self._load_config(storage_config)
            extra_config = (
                getattr(storage_config, "extra_config", None)
                if storage_config
                else None
            )
            self.refresh_disk_on_put_exists = bool(
                (extra_config or {}).get("refresh_disk_on_put_exists", False)
            )
            self._refresh_disk_unsupported_warned = False
            self._refresh_disk_warning_lock = threading.Lock()
            self.enable_group_semantics = bool(
                extra_config.get("enable_group_semantics", False)
                if extra_config
                else False
            )
            self._use_group_semantics = (
                self.enable_group_semantics
                and self._supports_group_ids
                and self._replicate_config_cls is not None
            )
            if self.enable_group_semantics and not self._supports_group_ids:
                logger.warning(
                    "Mooncake group semantics is enabled, but the installed "
                    "Mooncake package does not support ReplicateConfig.group_ids. "
                    "Falling back to the existing batch_put_from path."
                )
            rank_scale_factor = (
                1
                if storage_config is None
                else (storage_config.tp_size * storage_config.pp_size)
            )

            per_rank_global_segment_size = (
                self.config.global_segment_size // rank_scale_factor
            )

            # Use the backend tag and model name as a prefix to isolate tenants
            # and models sharing one store.
            self.config_prefix = None
            config_prefix_parts = []
            if extra_config and extra_config.get("extra_backend_tag") is not None:
                config_prefix_parts.append(str(extra_config["extra_backend_tag"]))
            if storage_config is not None and storage_config.model_name:
                model_name = "-".join(storage_config.model_name.split("/"))
                config_prefix_parts.append(model_name)
            if self.dcp_size > 1:
                # DCP reuse is limited to matching topologies and logical pages.
                config_prefix_parts.append(
                    f"tp{storage_config.tp_size}_dcp{self.dcp_size}"
                    f"_page{storage_config.logical_page_size}"
                    f"_pp{storage_config.pp_size}"
                    f"_cp{storage_config.key_attn_cp_size}"
                )
            if config_prefix_parts:
                self.config_prefix = "_".join(config_prefix_parts)
                logger.info(f"Using Mooncake config prefix: {self.config_prefix}")

            # Check server status
            if self.config.check_server:
                self.check_server()

            # Handle JSON device_name configuration
            device_name = self.config.device_name
            if device_name and device_name.strip().startswith("{"):
                try:
                    device_config = json.loads(device_name)
                    if storage_config and hasattr(storage_config, "tp_rank"):
                        tp_rank = storage_config.tp_rank
                        # Try both integer and string keys since JSON parsing may convert keys
                        device_name = device_config.get(tp_rank, "")
                        if not device_name:
                            device_name = device_config.get(str(tp_rank), "")
                    else:
                        device_name = ""
                except (json.JSONDecodeError, AttributeError):
                    logger.warning(
                        f"Failed to parse device_name as JSON: {device_name}"
                    )
                    device_name = ""
            if self.config.standalone_storage:
                if not isinstance(mem_pool.allocator, MooncakeHostTensorAllocator):
                    raise RuntimeError(
                        "MooncakeStore with standalone_storage=True requires MooncakeHostTensorAllocator. "
                        "Please set standalone_storage=False "
                        "or upgrade Mooncake by 'pip install mooncake-transfer-engine --upgrade'."
                    )
                required_bytes = self._standalone_required_bytes(mem_pool)
                ret_code = self.store.setup_dummy(
                    required_bytes,
                    self.config.local_buffer_size,
                    self.config.client_server_address,
                )
            else:
                try:
                    from sglang.srt.distributed.parallel_state import (
                        get_mooncake_transfer_engine,
                    )

                    self._shared_mooncake_transfer_engine = (
                        get_mooncake_transfer_engine()
                    )
                except Exception:
                    self._shared_mooncake_transfer_engine = None
                    logger.debug("Failed to reuse initialized mooncake transfer engine")

                # Only reuse the shared MooncakeTransferEngine when its
                # configuration matches the one used by MooncakeStore.
                # PD may already have created an NVLink engine even when
                # storage opted out of sharing in order to use RDMA.
                if (
                    envs.SGLANG_HICACHE_MOONCAKE_REUSE_TE.get()
                    and self._shared_mooncake_transfer_engine is not None
                    and device_name
                    == self._shared_mooncake_transfer_engine.get_ib_device()
                    and self.config.metadata_server == "P2PHANDSHAKE"
                    and self.config.protocol == "rdma"
                ):
                    client_hostname = (
                        self._shared_mooncake_transfer_engine.get_session_id()
                    )
                    transfer_engine = self._shared_mooncake_transfer_engine.get_engine()
                    logger.info(
                        f"Reuse initialized mooncake transfer engine: {self._shared_mooncake_transfer_engine}"
                    )
                else:
                    client_hostname = self.config.local_hostname
                    transfer_engine = None

                setup_kwargs = {}
                if self.config.enable_ssd_offload:
                    setup_kwargs["enable_ssd_offload"] = True
                if self.config.ssd_offload_path is not None:
                    # Each rank embeds its own Mooncake client. Sharing one
                    # offload directory corrupts silently: bucket ids are
                    # generated per process and resumed from the same startup
                    # scan after a restart, and bucket files are opened with
                    # O_CREAT|O_TRUNC, so a filename collision truncates
                    # another rank's bucket. Give every rank a private subdir.
                    ssd_offload_path = self.config.ssd_offload_path
                    if storage_config is not None:
                        ssd_offload_path = os.path.join(
                            ssd_offload_path,
                            f"rank_{storage_config.dp_rank}"
                            f"_{storage_config.tp_rank}_{storage_config.pp_rank}"
                            f"_{storage_config.attn_cp_rank}",
                        )
                    os.makedirs(ssd_offload_path, exist_ok=True)
                    setup_kwargs["ssd_offload_path"] = ssd_offload_path
                if self.config.tenant_id != DEFAULT_TENANT_ID:
                    setup_kwargs["tenant_id"] = self.config.tenant_id

                while True:
                    try:
                        ret_code = self.store.setup(
                            client_hostname,
                            self.config.metadata_server,
                            per_rank_global_segment_size,
                            self.config.local_buffer_size,
                            self.config.protocol,
                            device_name,
                            self.config.master_server_address,
                            transfer_engine,
                            **setup_kwargs,
                        )
                        break
                    except TypeError as e:
                        unsupported_kwargs = [
                            key for key in list(setup_kwargs) if key in str(e)
                        ]
                        if not unsupported_kwargs:
                            raise
                        if "tenant_id" in unsupported_kwargs:
                            raise RuntimeError(
                                "The installed Mooncake version does not support "
                                "tenant_id in MooncakeDistributedStore.setup(). "
                                "Please upgrade Mooncake to use non-default "
                                "Mooncake tenants with SGLang."
                            ) from e
                        logger.warning(
                            "The installed Mooncake version does not support the "
                            f"{', '.join(unsupported_kwargs)} parameter(s) in setup(). "
                            f"Retrying without {', '.join(unsupported_kwargs)}. "
                            "Please upgrade Mooncake to enable SSD offload support."
                        )
                        for key in unsupported_kwargs:
                            setup_kwargs.pop(key, None)
            if ret_code:
                raise RuntimeError(
                    f"Failed to setup Mooncake store, error code: {ret_code}"
                )
            logger.info("Mooncake store setup successfully.")

            self.local_rank = (
                storage_config.tp_rank if storage_config is not None else 0
            )
            self.warmup()
            logger.info("Mooncake store warmup successfully.")

            self.enable_storage_metrics = False
            if storage_config is not None:
                self.is_mla_backend = storage_config.is_mla_model
                self.pp_rank = storage_config.pp_rank
                self.pp_size = storage_config.pp_size
                self.attn_cp_rank = storage_config.attn_cp_rank
                self.attn_cp_size = storage_config.attn_cp_size
                self.enable_storage_metrics = storage_config.enable_storage_metrics
            else:
                self.is_mla_backend = False
                self.local_rank = 0
                self.pp_rank = 0
                self.pp_size = 1
                self.attn_cp_rank = 0
                self.attn_cp_size = 1
            self.enable_diagnostic_metrics = (
                self.enable_storage_metrics and hicache_diagnostic_metrics_enabled()
            )

            self.enable_pp = self.pp_size > 1
            if self.enable_pp:
                self.mha_suffix = f"{self.local_rank}_{self.pp_rank}"
                self.mla_suffix = f"{self.pp_rank}"
            else:
                self.mha_suffix = f"{self.local_rank}"
                self.mla_suffix = ""

            if self.dcp_size > 1:
                # Equivalent MLA replicas share one object per DCP/CP shard.
                # Keep PP last for cross-stage queries in _batch_exist().
                self.mla_suffix = (
                    f"dcp{storage_config.dcp_rank}"
                    f"_cp{storage_config.key_attn_cp_rank}"
                    + (f"_{self.pp_rank}" if self.enable_pp else "")
                )

            self.storage_config = storage_config
            self.should_split_heads = storage_config.should_split_heads
            self.split_factor = 0
            if self.should_split_heads:
                self.split_factor = (
                    self.storage_config.tp_lcm_size // self.storage_config.tp_size
                )
                base_rank = self.local_rank * self.split_factor
                target_ranks = [base_rank + i for i in range(self.split_factor)]
                if self.enable_pp:
                    self.mha_suffix = [
                        f"{rank}_{self.pp_rank}" for rank in target_ranks
                    ]
                else:
                    self.mha_suffix = [f"{rank}" for rank in target_ranks]

            self.registered_pools = {}
            # KDANodeAggregateContext of the registered Mamba pool, if any.
            self.kda_node_aggregate = None
            # MLADCPNodeAggregateContext of the registered MLA KV pool, if any.
            self.mla_dcp_node_aggregate = None

            self.gb_per_page = None
            self.prefetch_pgs = []
            self.backup_pgs = []
            self.prefetch_bandwidth = []
            self.backup_bandwidth = []
            # (pool, raw return value) -> failed key count, drained by get_stats().
            # The lock is only taken when a batch read had a failure.
            self._read_failed_keys = {}
            self._read_failed_keys_lock = threading.Lock()
            self._read_codes_logged = set()
            # Backup and prefetch threads both record; drained by get_stats().
            self._io_stats_lock = threading.Lock()
            self._storage_io = {}
            self._storage_io_durations = []
            self._storage_hit_limited = {}
            # Set at registration and resent on every flush (a gauge).
            self._host_pool_bytes = {}
            # Set when the DRAFT pool is a node share (hicache_draft_node_merge).
            self.draft_node_merge = None
            # Pages per object for the KV and draft pools (storage_page_group.py).
            self.storage_page_group = (
                1 if storage_config is None else storage_config.storage_page_group
            )
            if self.storage_page_group > 1 and (
                self.config.standalone_storage or self.should_split_heads
            ):
                raise ValueError(
                    "--hicache-storage-page-size > --page-size does not support "
                    "Mooncake standalone_storage or heterogeneous-TP head splits."
                )
            # Pool name -> registered scratch for pages read before a query start.
            self._group_scratch: dict = {}
            # --hicache-storage-bundle-pools: KV-derived pools stored inside the
            # KV object, in this order after the KV buffers; set once the host
            # pools are registered (on_host_pools_registered).
            self.storage_bundle_pools = bool(
                storage_config is not None and storage_config.storage_bundle_pools
            )
            self.bundled_pools: tuple = ()

        except ValueError as e:
            logger.error("Configuration loading failed: %s", e)
            raise
        except Exception as exc:
            logger.error("An error occurred while loading the configuration: %s", exc)
            raise

    @staticmethod
    def _iter_host_pool_buffers(host_pool: HostKVCache):
        get_buffers = getattr(
            host_pool,
            "get_hybrid_pool_buffer",
            lambda: [getattr(host_pool, "kv_buffer", None)],
        )
        for buf in get_buffers():
            if buf is not None:
                yield buf

    def check_server(self):
        master_server_ip = self.config.master_server_address.split(":")[0]
        segments_url = f"http://{master_server_ip}:{self.config.master_metrics_port}/get_all_segments"
        start_time = time.perf_counter()

        check_result = False
        while time.perf_counter() - start_time < SETUP_TIMEOUT:
            try:
                check_segments_resp = requests.get(segments_url, timeout=3)
            except Exception:
                logger.info(
                    "waiting mooncake store server started, cost_time: %.2f seconds.",
                    time.perf_counter() - start_time,
                )
                time.sleep(3)
                continue

            if check_segments_resp.text == "":
                logger.info(
                    "waiting mooncake store server started, cost_time: %.2f seconds.",
                    time.perf_counter() - start_time,
                )
                time.sleep(3)
                continue

            logger.info("Mooncake store server started successfully.")
            check_result = True
            break

        if not check_result:
            logger.error("Launch mooncake store server timeout")
            raise ValueError("Launch mooncake store server timeout")

    def warmup(self):
        warmup_key = "sglang_mooncake_store_warmup_key" + uuid.uuid4().hex
        warmup_value = bytes(4 * 1024)  # 4 KB

        # Retry logic to handle Transfer Engine startup race condition
        max_retries = 10
        retry_delay = 1.0  # seconds

        for attempt in range(max_retries):
            ret = self.store.put(warmup_key, warmup_value)
            if ret == 0:
                break
            logger.warning(
                f"[TP{self.local_rank}] Warmup put failed (attempt {attempt + 1}/{max_retries}), "
                f"ret={ret}, retrying in {retry_delay}s..."
            )
            time.sleep(retry_delay)
        else:
            raise RuntimeError(
                f"[TP{self.local_rank}] Warmup put failed after {max_retries} attempts, "
                "Transfer Engine might not be ready"
            )

        assert self.store.is_exist(warmup_key) == 1
        assert self.store.get(warmup_key) == warmup_value

    def register_mem_pool_host(self, mem_pool_host: HostKVCache):
        super().register_mem_pool_host(mem_pool_host)
        self._record_host_pool_bytes(str(PoolName.KV), mem_pool_host)
        if getattr(self.mem_pool_host, "kv_buffer", None) is None:
            # Hybrid logical anchors only own allocation indices. Their physical
            # tensors are registered through register_mem_host_pool_v2().
            return
        if (
            isinstance(self.mem_pool_host, MLATokenToKVPoolHost)
            and self.mem_pool_host.host_buffer_read_only
        ):
            # Only the rank that owns the shared MLA host copy reads L3 into it.
            return
        node = getattr(self.mem_pool_host, "dcp_node_aggregate", None)
        self.mla_dcp_node_aggregate = node
        if node is not None:
            self._register_node_aggregate_buffers(
                node, wrap_type_error=True
            )
            if not node.is_leader:
                # The node leader moves this rank's shard inside the node objects.
                return
        else:
            try:
                self._register_buffers_atomic(
                    list(self._iter_host_pool_buffers(self.mem_pool_host))
                )
            except TypeError as err:
                logger.error("Failed to register buffer to Mooncake Store: %s", err)
                raise TypeError("Mooncake Store Register Buffer Error.") from err

        bytes_per_page = (
            mem_pool_host.get_ksize_per_token()
            * mem_pool_host.page_size
            * (1 if node is None else node.node_size)
        )
        self.gb_per_page = bytes_per_page / (1 << 30)

    def _register_buffers_atomic(
        self, buffers: Sequence[torch.Tensor]
    ) -> List[torch.Tensor]:
        """Register ``buffers`` in order and roll back earlier ones on failure."""
        registered: List[torch.Tensor] = []
        try:
            for buffer in buffers:
                super().register_buffer(buffer)
                registered.append(buffer)
        except Exception:
            for prev in reversed(registered):
                self.unregister_buffer(prev)
            raise
        return registered

    def _register_node_aggregate_buffers(
        self, node: Any, *, wrap_type_error: bool = False
    ) -> None:
        """Register ``node.allocator.full_buffers()`` on the node leader and
        propagate any leader failure across ``tp_cache_group`` so followers do
        not hang in downstream collectives."""
        registered: List[torch.Tensor] = []
        reg_error: Optional[Exception] = None
        if node.is_leader:
            try:
                registered = self._register_buffers_atomic(
                    node.allocator.full_buffers()
                )
            except TypeError as err:
                if wrap_type_error:
                    logger.error(
                        "Failed to register buffer to Mooncake Store: %s", err
                    )
                    reg_error = TypeError("Mooncake Store Register Buffer Error.")
                    reg_error.__cause__ = err
                else:
                    reg_error = err
            except Exception as err:
                reg_error = err
        sync_group = getattr(getattr(node, "allocator", None), "tp_cache_group", None)
        if sync_group is not None:
            from sglang.srt.mem_cache.mla_host_node_leader import (
                synchronize_shared_host_error,
            )

            try:
                synchronize_shared_host_error(
                    sync_group,
                    reg_error,
                    operation="Mooncake buffer registration",
                )
            except Exception:
                for prev in reversed(registered):
                    self.unregister_buffer(prev)
                raise
        elif reg_error is not None:
            raise reg_error

    def register_mem_host_pool_v2(self, host_pool: HostKVCache, host_pool_name):
        # KV anchor memory is already registered via register_mem_pool_host().
        # v2 here only registers additional hybrid pools.
        if host_pool_name == PoolName.KV:
            return
        self._record_host_pool_bytes(str(host_pool_name), host_pool)
        if host_pool_name == PoolName.DRAFT:
            self.registered_pools[host_pool_name] = host_pool
            self.draft_node_merge = self._resolve_draft_node_merge(host_pool)
            if self.draft_node_merge is None:
                super().register_buffer(host_pool.kv_buffer)
            elif self.draft_node_merge.is_leader:
                # The leader scatter-gathers every rank's slice of the node.
                super().register_buffer(host_pool.allocator.node_buffer)
            return

        # Keep a name->pool mapping so batch v2 can resolve PoolTransfer.name to
        # the corresponding host pool implementation at runtime.
        self.registered_pools[host_pool_name] = host_pool
        if getattr(host_pool, "host_buffer_read_only", False):
            # Node-leader follower: no host mapping to register; the leader reads
            # and writes this pool's L3 objects (see _object_layout).
            return
        if self._is_dcp_node_aggregated(host_pool):
            # The KV registration covered the node buffers (a bundled indexer).
            return

        node_aggregate = (
            getattr(host_pool, "node_aggregate", None)
            if host_pool_name == PoolName.MAMBA
            else None
        )
        if node_aggregate is not None:
            self.kda_node_aggregate = node_aggregate
            # Only the leader does Mamba L3 IO, over the whole node's shares.
            self._register_node_aggregate_buffers(node_aggregate)
            return

        # Non-anchor pools are either sidecar-specific pools with their own
        # accessor, or ordinary KV-like host pools used as SWA side pools.
        self._register_buffers_atomic(list(self._iter_host_pool_buffers(host_pool)))

    def _tag_keys(self, keys: List[str]) -> List[str]:
        if self.config_prefix is None:
            return keys
        return [f"{self.config_prefix}_{key}" for key in keys]

    def _can_use_group_semantics(self) -> bool:
        return self._use_group_semantics

    def _make_group_id(self, logical_key: str) -> str:
        return f"sglang-hicache:{logical_key}"

    def _expand_group_ids(
        self, logical_keys: List[str], key_multiplier: int
    ) -> List[str]:
        group_ids = []
        for key in logical_keys:
            group_ids.extend([self._make_group_id(key)] * key_multiplier)
        return group_ids

    def _filter_group_ids(
        self, group_ids: Optional[List[str]], indices: List[int]
    ) -> Optional[List[str]]:
        if group_ids is None:
            return None
        return [group_ids[i] for i in indices]

    def describe_l3_object_layout(
        self,
        *,
        sidecar_pool_specs: Sequence[SidecarPoolSpec],
        swa_trailing_pages: Optional[int],
        page_size: int,
    ) -> dict:
        """Describe physical objects using the same key builders as writes.

        Args:
            sidecar_pool_specs: Sidecar hit policies and their index-source pools.
            swa_trailing_pages: The SWA component's full_window_pages, or None
                when no SWA component exists. Mamba uses one trailing page.
            page_size: Resolved engine page size in tokens.

        Returns:
            The availability envelope with backend, page_size and
            hicache_object_layout (pools, key prefix and parallelism metadata).
            Unsupported rank-sharded layouts return enabled=False with a reason.
        """
        from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool

        pools = []
        layout = {
            "enabled": True,
            "backend": "mooncake",
            "page_size": page_size,
            "hicache_object_layout": {
                "pools": pools,
                # _tag_keys() prepends this to every object key.
                "key_prefix": self.config_prefix,
                "is_mla_backend": self.is_mla_backend,
                "pp_rank": self.pp_rank,
                "pp_size": self.pp_size,
            },
        }
        # MHA keys embed the tp rank, which one scheduler cannot enumerate. MLA keys
        # only embed the pp stage; merge_l3_layouts joins the stages.
        if not self.is_mla_backend:
            layout.update(
                enabled=False,
                reason="External L3 lookup requires rank-replicated/MLA pools",
            )
            return layout
        if self.mla_dcp_node_aggregate is not None:
            layout.update(
                enabled=False,
                reason="External L3 lookup does not support "
                "--enable-mla-hicache-dcp-node-aggregate",
            )
            return layout
        if self.storage_page_group > 1:
            # Grouped KV/draft objects are keyed per segment (storage_page_group.py),
            # so no per-page key exists for an external lookup.
            layout.update(
                enabled=False,
                reason="External L3 lookup does not support "
                "--hicache-storage-page-size larger than --page-size",
            )
            return layout

        if self.mem_pool_host.kv_buffer is not None:
            suffixes, _, _ = self._batch_preprocess(
                [""],
                torch.arange(
                    l3_page_span(self.mem_pool_host), dtype=torch.int64, device="cpu"
                ),
            )
            pools.append(
                {
                    "pool": str(PoolName.KV),
                    "suffixes": suffixes,
                    "hit_policy": "all_pages",
                }
            )

        specs = {spec.pool_name: spec for spec in sidecar_pool_specs}
        trailing_pages = {PoolName.MAMBA: 1, PoolName.SWA: swa_trailing_pages}
        for pool_name in self.registered_pools:
            # A bundled pool has no objects of its own; the KV suffix covers it.
            if pool_name == PoolName.KV or pool_name in self.bundled_pools:
                continue
            spec = specs.get(pool_name)
            policy = (
                spec.hit_policy
                if spec is not None
                else (
                    PoolHitPolicy.TRAILING_PAGES
                    if pool_name in trailing_pages
                    else PoolHitPolicy.ALL_PAGES
                )
            )
            suffixes, _ = self._get_hybrid_page_component_keys(
                [""], PoolTransfer(name=pool_name)
            )
            entry = {
                "pool": str(pool_name),
                "suffixes": suffixes,
                "hit_policy": policy.value,
            }
            if policy == PoolHitPolicy.TRAILING_PAGES:
                source = spec.indices_from_pool if spec is not None else pool_name
                window = trailing_pages.get(source)
                if window is None or window <= 0:
                    return disabled_l3_layout(
                        f"Unknown or non-positive trailing-page window for pool {pool_name}",
                        backend="mooncake",
                        page_size=page_size,
                    )
                entry["trailing_pages"] = window
            pools.append(entry)
        draft_pool = self.registered_pools.get(PoolName.DRAFT)
        draft_swa_pool = self.registered_pools.get(PoolName.DRAFT_SWA)
        # These auxiliary pools use TP-rank suffixes even with an MLA primary.
        if (
            PoolName.MAMBA in self.registered_pools
            or (
                draft_pool is not None
                and not isinstance(draft_pool, MLATokenToKVPoolHost)
            )
            or (
                draft_swa_pool is not None
                and not isinstance(
                    draft_swa_pool, (DeepSeekV4PagedHostPool, MLATokenToKVPoolHost)
                )
            )
        ):
            layout.update(
                enabled=False,
                reason="Auxiliary L3 pools are not rank-replicated/MLA",
            )
        elif not pools:
            layout.update(enabled=False, reason="No physical L3 pools are registered")
        return layout

    # Format version for --enable-mla-hicache-dcp-node-aggregate object keys.
    _DCP_NODE_KEY_VERSION = "v1"

    def _mla_kv_object_suffix(self) -> str:
        """Suffix of a page's MLA KV object: `_{shard}_k`, plus the names of the
        pools bundled into it, so bundle layouts never share keys. A DCP node
        object names the node, resolved host layout, and format version instead
        of this rank's DCP shard; per-rank DCP keys and separate unbundled pools
        (e.g. an unbundled MLA draft) do not encode host layout and still need a
        distinct extra_backend_tag when changing layouts."""
        node = self.mla_dcp_node_aggregate
        if node is None:
            shard = self.mla_suffix
        else:
            layout = self.mem_pool_host.layout
            cp_rank = (
                self.storage_config.key_attn_cp_rank
                if self.storage_config is not None
                else self.attn_cp_rank
            )
            shard = (
                f"dcpnode{node.node_index}of{node.num_nodes}"
                f"_cp{cp_rank}_{layout}_{self._DCP_NODE_KEY_VERSION}"
            )
        if not self.bundled_pools:
            return f"_{shard}_k"
        names = "_".join(name.value for name in self.bundled_pools)
        return f"_{shard}_kb_{names}"

    # KV-derived pools that MLA writers store per page under mla_suffix.
    _BUNDLE_CANDIDATES = (PoolName.INDEXER, PoolName.DRAFT, PoolName.DRAFT_INDEXER)

    def _resolve_bundled_pools(self) -> Tuple[tuple, Dict[str, str]]:
        """Pools that can live in the KV object: same host page as the KV
        (one page per logical page, same span), written by the same ranks (MLA
        keys) and required on every page. Anything else keeps its own object.

        Returns the bundled pools and why each registered candidate was left
        out (keyed "kv" when the KV object itself cannot carry a bundle)."""
        if not self.storage_bundle_pools:
            return (), {}
        if not self.is_mla_backend:
            return (), {"kv": "the model is not MLA"}
        host = self.mem_pool_host
        if host is None or not isinstance(host, MLATokenToKVPoolHost):
            return (), {"kv": "the KV host pool is not an MLA host pool"}
        kv_node_shared = self._is_node_shared_host_pool(host)
        kv_dcp_node = self.mla_dcp_node_aggregate is not None
        if not kv_node_shared and host.kv_buffer is None:
            return (), {"kv": "the KV host pool has no buffer"}
        span = l3_page_span(host)
        bundled = []
        skipped = {}
        for name in self._BUNDLE_CANDIDATES:
            pool = self.registered_pools.get(name)
            if pool is None:
                continue
            if isinstance(pool, DevicePoolEntry):
                skipped[name.value] = "it is a direct device pool"
                continue
            if l3_page_span(pool) != span:
                skipped[name.value] = "its L3 page span differs from the KV"
                continue
            if self._is_node_shared_host_pool(pool) != kv_node_shared:
                # Per-node MLA: the node leader alone reads the shared KV and a
                # follower skips it, so only a pool shared the same way (the DSA
                # indexer) can ride in it; a per-rank pool keeps its own objects.
                # Rank-independent, so every rank of the node decides alike.
                skipped[name.value] = "its per-node sharing differs from the KV"
                continue
            if self._is_dcp_node_aggregated(pool) != kv_dcp_node:
                # A DCP node object carries every node rank's share, so only a
                # pool laid out in the same node buffers can ride in it.
                skipped[name.value] = "its DCP node aggregation differs from the KV"
                continue
            if name == PoolName.DRAFT and (
                not isinstance(pool, MLATokenToKVPoolHost)
                or pool.kv_buffer is None
                or self.draft_node_merge is not None
            ):
                # An MHA draft is written by every rank; a node-merged one by
                # the node leader. Neither matches the MLA KV writer.
                skipped[name.value] = "an MHA or node-merged draft has its own writer"
                continue
            bundled.append(name)
        return tuple(bundled), skipped

    def _is_dcp_node_aggregated(self, pool: Any) -> bool:
        node = self.mla_dcp_node_aggregate
        return node is not None and getattr(pool, "allocator", None) is node.allocator

    @staticmethod
    def _is_node_shared_host_pool(pool: Any) -> bool:
        """One host copy per node, owned by the node leader (per-node MLA
        HiCache): a follower's read-only view or the leader's buffer. A draft
        node-merge buffer is not one: every rank owns a slice of it."""
        # Lazy: these modules pull in distributed state.
        from sglang.srt.mem_cache.hicache_draft_node_merge import (
            DraftNodeShareAllocator,
        )
        from sglang.srt.mem_cache.mla_host_node_leader import (
            NodeSharedHostTensorAllocator,
        )

        if getattr(pool, "host_buffer_read_only", False):
            return True
        allocator = getattr(pool, "allocator", None)
        return isinstance(allocator, NodeSharedHostTensorAllocator) and not isinstance(
            allocator, DraftNodeShareAllocator
        )

    def on_host_pools_registered(self) -> None:
        self.bundled_pools, skipped = self._resolve_bundled_pools()
        orphaned = [
            name.value
            for name, pool in self.registered_pools.items()
            if self._is_dcp_node_aggregated(pool) and name not in self.bundled_pools
        ]
        if orphaned:
            # Its buffers are node shares with no per-rank registration.
            raise ValueError(
                "--enable-mla-hicache-dcp-node-aggregate laid out "
                f"{', '.join(orphaned)} for the KV object, but it cannot join it: "
                + "; ".join(skipped.get(name, "not bundled") for name in orphaned)
                + "."
            )
        reasons = "; ".join(f"{name}: {why}" for name, why in skipped.items())
        if self.bundled_pools:
            logger.info(
                "Mooncake L3 stores %s inside the KV object (one object per page "
                "instead of %d).%s",
                ", ".join(name.value for name in self.bundled_pools),
                1 + len(self.bundled_pools),
                f" Kept separate: {reasons}." if reasons else "",
            )
        elif self.storage_bundle_pools:
            logger.warning(
                "--hicache-storage-bundle-pools has no effect: %s.",
                reasons or "no indexer or draft host pool is registered",
            )

    def _get_hybrid_page_component_keys(
        self, page_keys: List[str], transfer: PoolTransfer
    ) -> Tuple[List[str], int]:
        host_pool = getattr(self, "registered_pools", {}).get(transfer.name)
        if host_pool is None:
            raise ValueError(f"Unregistered Mooncake hybrid pool: {transfer.name}")

        if isinstance(host_pool, DevicePoolEntry):
            # A direct-linker entry packs every buffer of a page into one object.
            object_name = "k" if transfer.name == PoolName.KV else transfer.name
            pool_suffix = getattr(self, "pool_suffixes", {}).get(
                transfer.name, self.mla_suffix
            )
            suffix = f"_{pool_suffix}_{object_name}"
            return [f"{page_key}{suffix}" for page_key in page_keys], 1

        # Suffix order must match get_page_buffer_meta() for one page, because
        # Mooncake zips object keys with registered buffer pointers.
        pool_name = transfer.name
        suffixes = []
        if pool_name == PoolName.KV:
            suffixes = [self._mla_kv_object_suffix()]
        elif pool_name == PoolName.MAMBA and self.kda_node_aggregate is not None:
            # One object per node; get_node_page_buffer_meta orders its buffers.
            ctx = self.kda_node_aggregate
            suffixes = [
                f"_kdanode{ctx.node_index}of{ctx.num_nodes}"
                f"_tp{self.storage_config.tp_size}_v1"
            ]
        elif pool_name == PoolName.MAMBA:
            # Mamba stores one temporal object plus one object per conv state.
            # conv-only models have no ssm state; drop the 0-element temporal
            # object (mooncake rejects 0-size puts). get_page_buffer_meta drops
            # its temporal pointer under the same condition to stay aligned.
            conv_num = len(getattr(host_pool, "conv_buffer", None) or [])
            suffixes = [f"_{self.mha_suffix}_conv_{i}" for i in range(conv_num)]
            if getattr(host_pool, "temporal_state_elem_size", 1) > 0:
                suffixes = [f"_{self.mha_suffix}_temporal"] + suffixes
        elif pool_name == PoolName.DRAFT:
            # Draft pool's MLA/MHA layout is independent from the target
            # (e.g. EAGLE-MHA draft on top of an MLA target), so pick the
            # suffix scheme from the draft pool's own class. The `_draft`
            # tag is what keeps these keys from colliding with target's
            # `{rank}_k` / `{rank}_k` + `{rank}_v` keys.
            draft_pool = self.registered_pools.get(PoolName.DRAFT)
            if self.draft_node_merge is not None:
                # One object per node: every rank's K and V for the page.
                suffixes = [f"_{PoolName.DRAFT}_{self.draft_node_merge.key_suffix}"]
            elif isinstance(draft_pool, MLATokenToKVPoolHost):
                suffixes = [f"_{self.mla_suffix}_{PoolName.DRAFT}_k"]
            else:
                suffixes = [
                    f"_{self.mha_suffix}_{PoolName.DRAFT}_k",
                    f"_{self.mha_suffix}_{PoolName.DRAFT}_v",
                ]
        elif pool_name == PoolName.DRAFT_SWA:
            from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool
            from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost

            if isinstance(
                host_pool,
                (DeepSeekV4PagedHostPool, MLATokenToKVPoolHost),
            ):
                suffixes = [f"_{self.mla_suffix}_{pool_name}"]
            elif isinstance(host_pool, MHATokenToKVPoolHost):
                suffixes = [
                    f"_{self.mha_suffix}_{pool_name}_k",
                    f"_{self.mha_suffix}_{pool_name}_v",
                ]
        elif pool_name in (
            PoolName.INDEXER,
            PoolName.DRAFT_INDEXER,
            PoolName.DEEPSEEK_V4_C1,
            PoolName.DEEPSEEK_V4_C1_INDEXER,
            PoolName.DEEPSEEK_V4_C1_INDEXER_SCALE,
            PoolName.DEEPSEEK_V4_C2,
            PoolName.DEEPSEEK_V4_C2_INDEXER,
            PoolName.DEEPSEEK_V4_C2_INDEXER_SCALE,
            PoolName.DEEPSEEK_V4_C4,
            PoolName.DEEPSEEK_V4_C4_ROPE,
            PoolName.DEEPSEEK_V4_C4_INDEXER,
            PoolName.DEEPSEEK_V4_C4_INDEXER_SCALE,
            PoolName.DEEPSEEK_V4_C128,
            PoolName.DEEPSEEK_V4_C128_ROPE,
            PoolName.DEEPSEEK_V4_C4_STATE,
            PoolName.DEEPSEEK_V4_C4_INDEXER_STATE,
            PoolName.DEEPSEEK_V4_C128_STATE,
        ):
            # DSA indexer and DeepSeek V4 side pools are page-packed
            # single-object pools.
            suffixes = [f"_{self.mla_suffix}_{pool_name}"]
        elif pool_name == PoolName.SWA:
            if not self.is_mla_backend and hasattr(host_pool, "v_buffer"):
                # Ordinary MHA SWA mirrors a K/V pool.
                suffixes = [
                    f"_{self.mha_suffix}_{pool_name}_k",
                    f"_{self.mha_suffix}_{pool_name}_v",
                ]
            elif self.is_mla_backend:
                suffixes = [f"_{self.mla_suffix}_{pool_name}"]

        if not suffixes:
            raise ValueError(
                f"Unsupported Mooncake hybrid pool name: {pool_name}, "
                f"host_pool={type(host_pool)}"
            )
        key_multiplier = len(suffixes)
        component_keys = [
            f"{page_key}{suffix}" for page_key in page_keys for suffix in suffixes
        ]
        return component_keys, key_multiplier

    @staticmethod
    def _request_context_from_extra_info(
        extra_info: Optional[HiCacheStorageExtraInfo],
    ) -> dict:
        """Pull request-context fields out of HiCacheStorageExtraInfo.extra_info.

        The controller carries per-request metadata (request_id, trace_id, ...)
        in the ``extra_info`` dict of :class:`HiCacheStorageExtraInfo`; this
        returns them as a kwargs dict for :meth:`request_context`.
        """
        if extra_info is None:
            return {}
        ed = getattr(extra_info, "extra_info", None)
        if not isinstance(ed, dict):
            return {}
        # caller_id / caller_role are always-on (independent of tracing); the
        # trace_* fields are filled only when the controller exported a hicache
        # root span (tracing on + 'hicache' in --trace-modules). None values are
        # filtered so absent fields keep their previous per-thread state.
        keys = (
            "request_id",
            "trace_id",
            "span_id",
            "parent_span_id",
            "caller_id",
            "caller_role",
        )
        return {k: ed[k] for k in keys if ed.get(k) is not None}

    def batch_exists_v2(
        self,
        keys: List[str],
        pool_transfers: Optional[List[PoolTransfer]] = None,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> PoolTransferResult:
        start_page = 0 if extra_info is None else extra_info.start_page
        plans: dict = {}
        if self.mem_pool_host.kv_buffer is None:
            # Logical anchor (or an MLA node-leader follower): no physical KV
            # object is read here, so required sidecar objects decide the prefix.
            kv_pages = len(keys)
            restorable = list(range(1, kv_pages + 1))
        elif self._is_grouped(PoolName.KV):
            plans[PoolName.KV] = self._grouped_exists(
                keys, PoolName.KV, start_page, extra_info
            )
            restorable = plans[PoolName.KV].restorable(start_page)
            kv_pages = restorable[-1] if restorable else 0
        else:
            kv_pages = self.batch_exists(keys, extra_info)
            restorable = list(range(1, kv_pages + 1))

        hit_count: dict = {PoolName.KV: kv_pages} if kv_pages else {}
        # Start from every KV prefix and let each pool remove the stop points it
        # cannot serve. Collect the whole set, not just its maximum: a
        # TRAILING_PAGES pool leaves holes (see PoolTransferResult), and the
        # caller has to intersect these sets across ranks.

        if not restorable:
            return PoolTransferResult(0, hit_count, [])

        transfers = list(pool_transfers or [])
        # Per-page pools share one exists RPC; grouped pools probe segments.
        with self.request_context(**self._request_context_from_extra_info(extra_info)):
            flat_exists = iter(
                self._pools_page_exists(
                    keys[:kv_pages],
                    [t for t in transfers if not self._is_grouped(t.name)],
                    kv_pages,
                )
            )
        for transfer in transfers:
            if not restorable:
                break
            boundary = 0
            pool_restorable = []
            if self._is_grouped(transfer.name):
                plan = self._grouped_exists(
                    keys[:kv_pages], transfer.name, start_page, extra_info
                )
                if plan is None:
                    # Draft node-merge follower: the node leader's result wins.
                    pool_restorable = restorable
                else:
                    plans[transfer.name] = plan
                    pool_restorable = plan.restorable(start_page)
                boundary = pool_restorable[-1] if pool_restorable else 0
            else:
                page_exists = next(flat_exists)
                boundary, pool_restorable = self._pool_restorable(
                    transfer, page_exists, kv_pages
                )
            if boundary:
                hit_count[transfer.name] = boundary
            pool_restorable_set = set(pool_restorable)
            pool_final_before = restorable[-1]
            restorable = [p for p in restorable if p in pool_restorable_set]
            if (restorable[-1] if restorable else 0) < pool_final_before:
                self._record_hit_limited(str(transfer.name))

        final_pages = restorable[-1] if restorable else 0
        return PoolTransferResult(
            final_pages, hit_count, restorable, storage_plans=plans or None
        )

    @staticmethod
    def _pool_restorable(
        transfer: PoolTransfer, page_exists: List[bool], kv_pages: int
    ) -> Tuple[int, List[int]]:
        """(longest hit, every restorable prefix length) for a per-page pool."""
        if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
            try:
                boundary = page_exists.index(False)
            except ValueError:
                boundary = kv_pages
            return boundary, list(range(1, boundary + 1))
        if transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
            # A stop point works when the window ending there is complete,
            # so scan every one instead of stopping at the longest.
            trailing = max(1, len(transfer.keys) if transfer.keys else 1)
            restorable = [
                prefix_len
                for prefix_len in range(kv_pages, 0, -1)
                if all(
                    page_exists[i]
                    for i in range(max(0, prefix_len - trailing), prefix_len)
                )
            ]
            return (restorable[0] if restorable else 0), restorable
        raise ValueError(f"Unsupported pool hit policy: {transfer.hit_policy}")

    def _object_layout(
        self,
        page_keys: List[str],
        transfer: PoolTransfer,
        host_indices: Optional[torch.Tensor] = None,
    ) -> _ObjectLayout:
        """Expand logical pages into Mooncake objects for one pool.

        Object keys and buffer pointers must stay zipped one-to-one; without
        ``host_indices`` only the keys are built (existence queries).
        """
        component_keys, objects_per_page = self._get_hybrid_page_component_keys(
            page_keys, transfer
        )
        keys = self._tag_keys(component_keys)
        if transfer.name in self.bundled_pools:
            # Read and written with the KV object (_get_mla_buffer_meta).
            return _ObjectLayout(
                keys=keys, objects_per_page=objects_per_page, skip_io=True
            )
        merge = self.draft_node_merge if transfer.name == PoolName.DRAFT else None
        if merge is not None and not merge.is_leader:
            return _ObjectLayout(
                keys=keys, objects_per_page=objects_per_page, skip_io=True
            )
        registered = self.registered_pools.get(transfer.name)
        if getattr(
            registered, "host_buffer_read_only", False
        ) or self._is_kda_node_follower(transfer):
            # A follower of a node-shared pool (the DSA indexer under per-node
            # MLA, or node-aggregated KDA): the node leader does its L3 IO, and
            # the cache-group MIN takes the leader's result.
            return _ObjectLayout(
                keys=keys, objects_per_page=objects_per_page, skip_io=True
            )
        if host_indices is None:
            return _ObjectLayout(keys=keys, objects_per_page=objects_per_page)
        host_pool = self.registered_pools[transfer.name]
        if merge is not None:
            from sglang.srt.mem_cache.hicache_draft_node_merge import (
                node_page_buffer_meta,
            )

            ptr_list, size_list = node_page_buffer_meta(host_pool, merge, host_indices)
        else:
            ptr_list, size_list = host_pool.get_page_buffer_meta(host_indices)
        ptr_list, size_list = self._pack_multi_buffer_meta(keys, ptr_list, size_list)
        return _ObjectLayout(
            keys=keys,
            objects_per_page=objects_per_page,
            buffer_ptrs=ptr_list,
            buffer_sizes=size_list,
        )

    def _is_kda_node_follower(self, transfer: PoolTransfer) -> bool:
        return (
            transfer.name == PoolName.MAMBA
            and self.kda_node_aggregate is not None
            and not self.kda_node_aggregate.is_leader
        )

    def batch_io_node_aggregated_mamba(
        self,
        transfer: PoolTransfer,
        node_slots_per_page: List[List[int]],
        *,
        is_set: bool,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        """Leader-only: one object per page spanning every node rank's slot."""
        assert self.kda_node_aggregate is not None and self.kda_node_aggregate.is_leader
        assert len(transfer.keys) == len(node_slots_per_page)
        host_pool = self.registered_pools[PoolName.MAMBA]
        pool = str(transfer.name)
        layout = self._object_layout(transfer.keys, transfer)
        assert layout.objects_per_page == 1
        key_strs = layout.keys
        ptr_list, size_list = [], []
        for slots in node_slots_per_page:
            ptrs, sizes = host_pool.get_node_page_buffer_meta(slots)
            ptr_list.append(ptrs)
            size_list.append(sizes)
        expected = [_object_nbytes(size) for size in size_list]
        num_pages = len(key_strs)

        with self.request_context(**self._request_context_from_extra_info(extra_info)):
            if not is_set:
                start = time.perf_counter()
                io_results = self._get_batch_zero_copy_impl(
                    key_strs, ptr_list, size_list, pool=pool
                )
                self._record_io(
                    pool,
                    "get",
                    objects=num_pages,
                    pages=num_pages,
                    nbytes=sum(res for res in io_results if res > 0),
                    seconds=time.perf_counter() - start,
                )
                # A short object leaves part of the node's shares untouched.
                return [res == size for res, size in zip(io_results, expected)]

            session_id = (
                (extra_info.extra_info or {}).get("session_id") if extra_info else None
            )
            group_ids = (
                self._expand_group_ids(self._tag_keys(transfer.keys), 1)
                if self._can_use_group_semantics()
                else None
            )
            exist_result = self._batch_exist_for_write(key_strs)
            self._record_io(pool, "exists", objects=num_pages, pages=num_pages)
            io_results = [0 if state == 1 else -1 for state in exist_result]
            missing_idx = [i for i, state in enumerate(exist_result) if state != 1]
            if missing_idx:
                start = time.perf_counter()
                put_results = self._put_batch_zero_copy_impl(
                    [key_strs[i] for i in missing_idx],
                    [ptr_list[i] for i in missing_idx],
                    [size_list[i] for i in missing_idx],
                    self._filter_group_ids(group_ids, missing_idx),
                    session_ids=(
                        [session_id] * len(missing_idx)
                        if session_id and self._supports_session_ids
                        else None
                    ),
                )
                self._record_io(
                    pool,
                    "put",
                    objects=len(missing_idx),
                    pages=len(missing_idx),
                    nbytes=sum(expected[i] for i in missing_idx),
                    seconds=time.perf_counter() - start,
                )
                for i, res in zip(missing_idx, put_results):
                    io_results[i] = res
            # SGLANG_KDA_L3_STATS: one object per page on this path.
            self._record_kda_put_outcomes(transfer.keys, exist_result, io_results, 1)
        return [res == 0 for res in io_results]

    def _pools_page_exists(
        self,
        page_keys: List[str],
        transfers: List[PoolTransfer],
        num_pages: int,
    ) -> List[List[bool]]:
        """Per-pool page existence, queried with one Mooncake RPC for all pools."""
        layouts = [self._object_layout(page_keys, t) for t in transfers]
        query_keys = []
        spans = []
        for transfer, layout in zip(transfers, layouts):
            start = len(query_keys)
            if not layout.skip_io and layout.objects_per_page > 0:
                query_keys.extend(layout.keys)
                self._record_io(
                    str(transfer.name),
                    "exists",
                    objects=len(layout.keys),
                    pages=num_pages,
                )
            spans.append((start, len(query_keys)))

        all_exists = self._batch_exist(query_keys) if query_keys else []
        results = []
        for layout, (start, end) in zip(layouts, spans):
            if layout.skip_io:
                # Node-merge follower: the node leader owns this pool's objects.
                results.append([True] * num_pages)
                continue
            per_page = layout.objects_per_page
            if per_page <= 0:
                results.append([False] * num_pages)
                continue
            ex = all_exists[start:end]
            results.append(
                [
                    all(r == 1 for r in ex[i * per_page : (i + 1) * per_page])
                    for i in range(num_pages)
                ]
            )
        return results

    def _batch_io_v2(
        self,
        transfers: List[PoolTransfer],
        is_set: bool,
        session_id: Optional[str] = None,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ):
        # Expand every pool first so one logical operation becomes one Mooncake
        # RPC rather than one RPC per hybrid-cache component.
        results: dict = {}
        prepared = []
        # SGLANG_KDA_L3_STATS: logical page keys of the Mamba pool, by span start.
        mamba_page_keys: dict = {}
        all_key_strs = []
        all_ptrs = []
        all_sizes = []
        all_group_ids = []
        buffer_requests = []
        for transfer in transfers:
            if transfer.name == PoolName.MAMBA and self.kda_node_aggregate is not None:
                raise RuntimeError(
                    "Node-aggregated KDA state must go through "
                    "batch_io_node_aggregated_mamba on the node leader."
                )
            host_pool = self.registered_pools.get(transfer.name)
            keys = transfer.keys
            if host_pool is None:
                raise ValueError(f"Unregistered Mooncake hybrid pool: {transfer.name}")
            page_size = l3_page_span(host_pool)
            host_indices = transfer.host_indices
            assert len(keys) > 0
            assert len(keys) == len(host_indices) // page_size

            if self._is_grouped(transfer.name):
                start_page = 0 if extra_info is None else extra_info.start_page
                results[transfer.name] = (
                    self._grouped_set(
                        keys,
                        transfer.name,
                        host_indices,
                        start_page,
                        session_id=session_id,
                    )
                    if is_set
                    else self._grouped_get(
                        keys, transfer.name, host_indices, extra_info
                    )
                )
                continue

            # Keys only: buffer metadata is built after the exists query so
            # stored pages are skipped.
            layout = self._object_layout(keys, transfer)
            if layout.skip_io:
                # Node-merge follower: the node leader does this pool's L3 IO.
                results[transfer.name] = [True] * len(keys)
                continue
            key_strs, key_multiplier = layout.keys, layout.objects_per_page
            start = len(all_key_strs)
            all_key_strs.extend(key_strs)
            buffer_requests.append(
                (transfer.name, host_pool, host_indices, key_strs, key_multiplier, start)
            )
            if is_set and self._can_use_group_semantics():
                all_group_ids.extend(
                    self._expand_group_ids(self._tag_keys(keys), key_multiplier)
                )
            prepared.append(
                (transfer.name, key_multiplier, start, len(all_key_strs), len(keys))
            )
            if is_set and transfer.name == PoolName.MAMBA:
                mamba_page_keys[start] = keys

        if not prepared:
            return results

        exist_result = self._batch_exist_for_write(all_key_strs) if is_set else None
        if is_set:
            for name, _, start, end, num_pages in prepared:
                self._record_io(
                    str(name), "exists", objects=end - start, pages=num_pages
                )
        for (
            name,
            host_pool,
            host_indices,
            key_strs,
            key_multiplier,
            start,
        ) in buffer_requests:
            pool_ptrs, pool_sizes = self._build_pool_buffer_meta(
                host_pool=host_pool,
                host_indices=host_indices,
                key_strs=key_strs,
                key_multiplier=key_multiplier,
                exist_states=(
                    exist_result[start : start + len(key_strs)]
                    if exist_result is not None
                    else None
                ),
                merge=self.draft_node_merge if name == PoolName.DRAFT else None,
            )
            all_ptrs.extend(pool_ptrs)
            all_sizes.extend(pool_sizes)

        if any(isinstance(ptr, Sequence) for ptr in all_ptrs):
            all_ptrs = [
                list(ptr) if isinstance(ptr, Sequence) else [ptr] for ptr in all_ptrs
            ]
            all_sizes = [
                list(size) if isinstance(size, Sequence) else [size]
                for size in all_sizes
            ]

        io_start = time.perf_counter()
        if is_set:
            assert exist_result is not None
            io_results = [0 if state == 1 else -1 for state in exist_result]
            missing_idx = [i for i, state in enumerate(exist_result) if state != 1]
            if missing_idx:
                put_results = self._put_batch_zero_copy_impl(
                    [all_key_strs[i] for i in missing_idx],
                    [all_ptrs[i] for i in missing_idx],
                    [all_sizes[i] for i in missing_idx],
                    self._filter_group_ids(
                        all_group_ids if all_group_ids else None, missing_idx
                    ),
                    session_ids=(
                        [session_id] * len(missing_idx)
                        if session_id and self._supports_session_ids
                        else None
                    ),
                )
                for i, res in zip(missing_idx, put_results):
                    io_results[i] = res
        else:
            io_results = self._get_batch_zero_copy_impl(
                all_key_strs, all_ptrs, all_sizes, pool=None
            )
        # One RPC serves every pool, so each pool records the shared wall time.
        io_seconds = time.perf_counter() - io_start

        for name, key_multiplier, start, end, num_pages in prepared:
            pool_results = io_results[start:end]
            if is_set and start in mamba_page_keys:
                self._record_kda_put_outcomes(
                    mamba_page_keys[start],
                    exist_result[start:end],
                    pool_results,
                    key_multiplier,
                )
            if self.enable_storage_metrics:
                if is_set:
                    missing = [i for i in range(start, end) if exist_result[i] != 1]
                    self._record_io(
                        str(name),
                        "put",
                        objects=len(missing),
                        pages=len({(i - start) // key_multiplier for i in missing}),
                        nbytes=sum(_object_nbytes(all_sizes[i]) for i in missing),
                        seconds=io_seconds,
                    )
                else:
                    self._record_io(
                        str(name),
                        "get",
                        objects=end - start,
                        pages=num_pages,
                        nbytes=sum(res for res in pool_results if res > 0),
                        seconds=io_seconds,
                    )
            if (
                not is_set
                and self.enable_diagnostic_metrics
                and pool_results
                and min(pool_results) <= 0
            ):
                self._record_read_failures(str(name), pool_results)
            if is_set:
                results[name] = self._batch_postprocess(
                    pool_results,
                    is_set_operate=True,
                    key_multiplier=key_multiplier,
                )
            else:
                # A short object leaves part of its buffers untouched, so a page
                # hits only when every component read exactly its expected bytes.
                expected = [_object_nbytes(all_sizes[i]) for i in range(start, end)]
                results[name] = [
                    pool_results[i : i + key_multiplier]
                    == expected[i : i + key_multiplier]
                    for i in range(0, end - start, key_multiplier)
                ]
        return results

    @staticmethod
    def _record_kda_put_outcomes(
        page_keys: List[str],
        exist_states: List[int],
        put_results: List[int],
        objects_per_page: int,
    ) -> None:
        """SGLANG_KDA_L3_STATS: whether each Mamba state was stored by this put
        or was already present (the put skips objects that exist)."""
        from sglang.srt.mem_cache import kda_l3_stats

        if not kda_l3_stats.put_outcome_recording_active() or objects_per_page <= 0:
            return
        for page, key in enumerate(page_keys):
            lo, hi = page * objects_per_page, (page + 1) * objects_per_page
            existed = [state == 1 for state in exist_states[lo:hi]]
            if not existed:
                continue
            if any(res != 0 for res in put_results[lo:hi]):
                outcome = "failed"
            elif all(existed):
                outcome = "exists"
            elif any(existed):
                outcome = "partial"
            else:
                outcome = "new"
            kda_l3_stats.record_put_outcome(key, outcome)

    def _put_missing_objects(
        self,
        layout: _ObjectLayout,
        tagged_page_keys: List[str],
        *,
        pool: str,
        entry_pages: Optional[List[int]] = None,
        session_id: Optional[str] = None,
    ) -> List[int]:
        """Write the layout's objects the store does not hold yet (grouped pools).

        An entry is a page, or a page segment with ``entry_pages`` pages.
        """
        per_page = layout.objects_per_page
        group_ids = (
            self._expand_group_ids(tagged_page_keys, per_page)
            if self._can_use_group_semantics()
            else None
        )
        exist_result = self._batch_exist_for_write(layout.keys)
        self._record_io(
            pool,
            "exists",
            objects=len(layout.keys),
            pages=sum(entry_pages) if entry_pages else len(tagged_page_keys),
        )
        io_results = [0 if state == 1 else -1 for state in exist_result]
        missing_idx = [i for i, state in enumerate(exist_result) if state != 1]
        if not missing_idx:
            return io_results
        start = time.perf_counter()
        put_results = self._put_batch_zero_copy_impl(
            [layout.keys[i] for i in missing_idx],
            [layout.buffer_ptrs[i] for i in missing_idx],
            [layout.buffer_sizes[i] for i in missing_idx],
            self._filter_group_ids(group_ids, missing_idx),
            session_ids=(
                [session_id] * len(missing_idx)
                if session_id and self._supports_session_ids
                else None
            ),
        )
        if self.enable_storage_metrics:
            self._record_io(
                pool,
                "put",
                objects=len(missing_idx),
                pages=sum(
                    entry_pages[e] if entry_pages else 1
                    for e in {i // per_page for i in missing_idx}
                ),
                nbytes=sum(
                    _object_nbytes(layout.buffer_sizes[i]) for i in missing_idx
                ),
                seconds=time.perf_counter() - start,
            )
        for i, res in zip(missing_idx, put_results):
            io_results[i] = res
        return io_results

    def _get_objects(
        self, layout: _ObjectLayout, *, num_pages: int, pool: str
    ) -> List[bool]:
        """Report a page or segment only when every component was filled."""
        start = time.perf_counter()
        io_results = self._get_batch_zero_copy_impl(
            layout.keys, layout.buffer_ptrs, layout.buffer_sizes, pool=pool
        )
        if self.enable_storage_metrics:
            self._record_io(
                pool,
                "get",
                objects=len(layout.keys),
                pages=num_pages,
                nbytes=sum(res for res in io_results if res > 0),
                seconds=time.perf_counter() - start,
            )
        # A successful read of a shorter disk object leaves part of the supplied
        # buffers untouched. Include any leading scratch buffers in the size.
        expected = [_object_nbytes(size) for size in layout.buffer_sizes]
        width = layout.objects_per_page
        return [
            io_results[i : i + width] == expected[i : i + width]
            for i in range(0, len(expected), width)
        ]

    def _build_pool_buffer_meta(
        self,
        host_pool: HostKVCache,
        host_indices: torch.Tensor,
        key_strs: List[str],
        key_multiplier: int,
        exist_states: Optional[List[int]],
        merge: Optional[Any] = None,
    ) -> Tuple[List[Any], List[Any]]:
        # Only pages the store is missing need per-layer addresses. Zero
        # placeholders keep result and group offsets aligned for the rest.
        object_indices = list(range(len(key_strs)))
        if exist_states is not None:
            missing_pages = [
                page
                for page in range(len(key_strs) // key_multiplier)
                if any(
                    state != 1
                    for state in exist_states[
                        page * key_multiplier : (page + 1) * key_multiplier
                    ]
                )
            ]
            if not missing_pages:
                return [0] * len(key_strs), [0] * len(key_strs)
            if len(missing_pages) * key_multiplier < len(key_strs):
                # Metadata generation consumes CPU indices anyway, so select
                # the logical pages there rather than uploading a new index.
                page_size = l3_page_span(host_pool)
                host_indices = host_indices.detach().to(device="cpu")
                host_indices = host_indices.reshape(-1, page_size)[
                    missing_pages
                ].reshape(-1)
                object_indices = [
                    page * key_multiplier + component
                    for page in missing_pages
                    for component in range(key_multiplier)
                ]

        selected_keys = [key_strs[i] for i in object_indices]
        if merge is not None:
            # Draft node merge: one object spans every rank's slice of the node.
            from sglang.srt.mem_cache.hicache_draft_node_merge import (
                node_page_buffer_meta,
            )

            ptr_list, element_size_list = node_page_buffer_meta(
                host_pool, merge, host_indices
            )
        else:
            ptr_list, element_size_list = host_pool.get_page_buffer_meta(host_indices)
        if len(ptr_list) != len(selected_keys):
            ptr_list, element_size_list = self._pack_multi_buffer_meta(
                selected_keys, ptr_list, element_size_list
            )
        pool_ptrs = [0] * len(key_strs)
        pool_sizes = [0] * len(key_strs)
        for index, ptr, size in zip(object_indices, ptr_list, element_size_list):
            pool_ptrs[index] = ptr
            pool_sizes[index] = size
        return pool_ptrs, pool_sizes

    def batch_get_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict:
        with self.request_context(**self._request_context_from_extra_info(extra_info)):
            return self._batch_io_v2(transfers, is_set=False, extra_info=extra_info)

    def batch_set_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict:
        # Write path carries both the request context and the writing session.
        # Mooncake publishes ``session_id`` on stored KV events, while the backup
        # op's caller/trace ids correlate spans to their root.
        with self.request_context(**self._request_context_from_extra_info(extra_info)):
            session_id = (
                (extra_info.extra_info or {}).get("session_id") if extra_info else None
            )
            return self._batch_io_v2(
                transfers, is_set=True, session_id=session_id, extra_info=extra_info
            )

    # ===== Grouped pages (--hicache-storage-page-size) =====

    def _is_grouped(self, pool_name) -> bool:
        return self.storage_page_group > 1 and pool_name in (
            PoolName.KV,
            PoolName.DRAFT,
        )

    def _page_layout(
        self, page_keys: List[str], pool_name, host_indices=None
    ) -> _ObjectLayout:
        """Per-page objects of a grouped pool, page-major; tagged keys."""
        if pool_name != PoolName.KV:
            return self._object_layout(
                page_keys, PoolTransfer(name=pool_name), host_indices
            )
        tagged = self._tag_keys(page_keys)
        if host_indices is None:
            suffixes = (
                [self._mla_kv_object_suffix()]
                if self.is_mla_backend
                else [f"_{self.mha_suffix}_k", f"_{self.mha_suffix}_v"]
            )
            keys = [f"{key}{suffix}" for key in tagged for suffix in suffixes]
            return _ObjectLayout(keys=keys, objects_per_page=len(suffixes))
        keys, ptrs, sizes = self._batch_preprocess(tagged, host_indices)
        return _ObjectLayout(
            keys=keys,
            objects_per_page=len(keys) // len(page_keys),
            buffer_ptrs=ptrs,
            buffer_sizes=sizes,
        )

    def _grouped_layout(
        self,
        base: _ObjectLayout,
        *,
        base_page: int,
        segments: List[Tuple[int, int]],
        pool: str,
    ) -> _ObjectLayout:
        """One object per segment and component; leading pages go to scratch."""
        per_page = base.objects_per_page
        keys, ptrs, sizes = regroup_layout(
            base.keys,
            base.buffer_ptrs,
            base.buffer_sizes,
            per_page=per_page,
            base_page=base_page,
            segments=segments,
            group=self.storage_page_group,
            lead=lambda count: self._lead_scratch(pool, base, count),
        )
        return _ObjectLayout(
            keys=keys, objects_per_page=per_page, buffer_ptrs=ptrs, buffer_sizes=sizes
        )

    def _lead_scratch(
        self, pool: str, base: _ObjectLayout, count: int
    ) -> tuple[list[list[int]], list[list[int]]]:
        """Scratch segments for ``count`` pages that precede a read's start."""
        per_page = base.objects_per_page
        comp_sizes = [
            [int(s) for s in _as_list(base.buffer_sizes[c])]
            for c in range(per_page)
        ]
        page_bytes = sum(sum(sizes) for sizes in comp_sizes)
        scratch = self._group_scratch.get(pool)
        need = (self.storage_page_group - 1) * page_bytes
        if scratch is None or scratch.numel() < need:
            # Fixed per pool; registered once with the transfer engine.
            scratch = torch.empty(need, dtype=torch.uint8)
            self.register_buffer(scratch)
            self._group_scratch[pool] = scratch
        base_ptr = scratch.data_ptr()
        ptrs = [[] for _ in range(per_page)]
        sizes = [[] for _ in range(per_page)]
        offset = 0
        for _ in range(count):
            for comp in range(per_page):
                for size in comp_sizes[comp]:
                    ptrs[comp].append(base_ptr + offset)
                    sizes[comp].append(size)
                    offset += size
        return ptrs, sizes

    def _grouped_set(
        self,
        page_keys: List[str],
        pool_name,
        host_indices,
        start_page: int,
        session_id: Optional[str] = None,
    ) -> List[bool]:
        """Write one object per node segment and component; page results."""
        base = self._page_layout(page_keys, pool_name, host_indices)
        if base.skip_io:
            return [True] * len(page_keys)
        segments = group_segments(start_page, len(page_keys), self.storage_page_group)
        layout = self._grouped_layout(
            base, base_page=start_page, segments=segments, pool=str(pool_name)
        )
        segment_keys = self._tag_keys(
            [page_keys[hi - 1 - start_page] for _, hi in segments]
        )
        io_results = self._put_missing_objects(
            layout,
            segment_keys,
            pool=str(pool_name),
            entry_pages=[hi - lo for lo, hi in segments],
            session_id=session_id,
        )
        ok = self._batch_postprocess(
            io_results, is_set_operate=True, key_multiplier=base.objects_per_page
        )
        return [ok[i] for i, (lo, hi) in enumerate(segments) for _ in range(hi - lo)]

    def _grouped_exists(
        self,
        page_keys: List[str],
        pool_name,
        start_page: int,
        extra_info: Optional[HiCacheStorageExtraInfo],
    ) -> Optional[GroupReadPlan]:
        """Segment chain of a grouped pool; None when this rank reads nothing."""
        base = self._page_layout(page_keys, pool_name)
        if base.skip_io:
            return None
        per_page = base.objects_per_page
        group = self.storage_page_group

        def probe(segments: List[Tuple[int, int]]) -> List[bool]:
            keys = []
            for lo, hi in segments:
                suffix = segment_suffix((lo, hi), group)
                last = (hi - 1 - start_page) * per_page
                keys.extend(base.keys[last + comp] + suffix for comp in range(per_page))
            ex = self._batch_exist(keys)
            self._record_io(
                str(pool_name),
                "exists",
                objects=len(keys),
                pages=sum(hi - max(lo, start_page) for lo, hi in segments),
            )
            return [
                all(r == 1 for r in ex[i * per_page : (i + 1) * per_page])
                for i in range(len(segments))
            ]

        with self.request_context(**self._request_context_from_extra_info(extra_info)):
            return plan_group_reads(start_page, len(page_keys), group, probe)

    def _grouped_get(
        self,
        page_keys: List[str],
        pool_name,
        host_indices,
        extra_info: Optional[HiCacheStorageExtraInfo],
    ) -> List[bool]:
        """Read the segment chain found by the existence query; page results."""
        num_pages = len(page_keys)
        base = self._page_layout(page_keys, pool_name, host_indices)
        if base.skip_io:
            return [True] * num_pages
        plans = None if extra_info is None else extra_info.storage_plans
        plan = None if plans is None else plans.get(pool_name)
        if plan is None:
            # No query ran for this span (e.g. it was assumed stored).
            return [False] * num_pages
        start_page = extra_info.start_page
        segments, end = plan.chain(start_page, start_page + num_pages)
        if not segments:
            return [False] * num_pages
        layout = self._grouped_layout(
            base, base_page=start_page, segments=segments, pool=str(pool_name)
        )
        ok = self._get_objects(layout, num_pages=end - start_page, pool=str(pool_name))
        results = [False] * num_pages
        for (lo, hi), segment_ok in zip(segments, ok):
            if not segment_ok:
                break
            for page in range(max(lo, start_page), hi):
                results[page - start_page] = True
        return results

    def _get_mha_split_heads_buffer_meta(self, keys, indices):
        ptr_list, element_size_list = (
            self.mem_pool_host.get_split_heads_page_buffer_meta(
                indices, self.split_factor
            )
        )
        key_list = []
        for key_ in keys:
            for suffix in self.mha_suffix:
                key_list.append(f"{key_}_{suffix}_k")
                key_list.append(f"{key_}_{suffix}_v")
        assert len(key_list) == len(ptr_list)
        return key_list, ptr_list, element_size_list

    @staticmethod
    def _uses_multi_buffer(buffer_ptrs: List[Any]) -> bool:
        return bool(buffer_ptrs) and isinstance(buffer_ptrs[0], Sequence)

    @staticmethod
    def _pack_multi_buffer_meta(
        key_strs: List[str],
        ptr_list: List[int],
        element_size_list: List[int],
    ) -> Tuple[List[Any], List[Any]]:
        if len(ptr_list) == len(key_strs):
            return ptr_list, element_size_list

        assert len(key_strs) > 0
        assert len(ptr_list) == len(element_size_list)
        assert len(ptr_list) % len(key_strs) == 0

        nbuf = len(ptr_list) // len(key_strs)
        return [ptr_list[i : i + nbuf] for i in range(0, len(ptr_list), nbuf)], [
            element_size_list[i : i + nbuf]
            for i in range(0, len(element_size_list), nbuf)
        ]

    def _get_mha_buffer_meta(self, keys, indices):
        ptr_list, element_size_list = self.mem_pool_host.get_page_buffer_meta(indices)
        key_list = []
        for key_ in keys:
            key_list.append(f"{key_}_{self.mha_suffix}_k")
            key_list.append(f"{key_}_{self.mha_suffix}_v")
        if len(key_list) != len(ptr_list):
            raise RuntimeError(
                "Mooncake layer_first multi-buffer is only supported for MLA "
                "host KV pool. Use page_first/page_first_direct for MHA."
            )
        return key_list, ptr_list, element_size_list

    def _get_mla_buffer_meta(self, keys, indices, node_host_indices=None):
        suffix = self._mla_kv_object_suffix()
        key_list = [f"{key_}{suffix}" for key_ in keys]
        if node_host_indices is None:
            return key_list, *self._mla_page_buffer_meta(key_list, indices)
        # A node object is every node rank's page, in node-rank order; each rank's
        # page sits at its own host indices in that rank's node share.
        allocator = self.mla_dcp_node_aggregate.allocator
        page_ptrs = [[] for _ in key_list]
        page_sizes = [[] for _ in key_list]
        for node_rank, rank_indices in enumerate(node_host_indices):
            ptrs, sizes = self._mla_page_buffer_meta(key_list, rank_indices)
            for page, (ptr, size) in enumerate(zip(ptrs, sizes)):
                page_ptrs[page].extend(
                    allocator.peer_ptr(p, node_rank) for p in _as_list(ptr)
                )
                page_sizes[page].extend(_as_list(size))
        return key_list, page_ptrs, page_sizes

    def _mla_page_buffer_meta(self, key_list, indices):
        """One object's buffers per key, in this rank's host view."""
        ptr_list, element_size_list = self.mem_pool_host.get_page_buffer_meta(indices)
        if self.bundled_pools:
            return self._bundle_buffer_meta(
                indices, len(key_list), ptr_list, element_size_list
            )
        ptr_list, element_size_list = self._pack_multi_buffer_meta(
            key_list, ptr_list, element_size_list
        )
        assert len(key_list) == len(ptr_list)
        return ptr_list, element_size_list

    def _bundle_buffer_meta(self, indices, num_pages, kv_ptrs, kv_sizes):
        """Per page: the KV segments, then each bundled pool's segments for
        the same host page, as one multi-buffer object."""
        parts = [(kv_ptrs, kv_sizes)] + [
            self.registered_pools[name].get_page_buffer_meta(indices)
            for name in self.bundled_pools
        ]
        page_ptrs = [[] for _ in range(num_pages)]
        page_sizes = [[] for _ in range(num_pages)]
        for ptrs, sizes in parts:
            if len(ptrs) % num_pages or len(ptrs) != len(sizes):
                raise ValueError("Bundled pool page metadata does not match the KV")
            per_page = len(ptrs) // num_pages
            for page in range(num_pages):
                page_ptrs[page].extend(ptrs[page * per_page : (page + 1) * per_page])
                page_sizes[page].extend(sizes[page * per_page : (page + 1) * per_page])
        return page_ptrs, page_sizes

    def _batch_preprocess(self, keys, host_indices, node_host_indices=None):
        assert len(keys) > 0
        page_size = (
            self.storage_config.logical_page_size
            if self.dcp_size > 1
            else self.mem_pool_host.page_size
        )
        assert len(keys) == len(host_indices) // page_size
        if self.is_mla_backend:
            return self._get_mla_buffer_meta(keys, host_indices, node_host_indices)
        else:
            if self.should_split_heads:
                return self._get_mha_split_heads_buffer_meta(keys, host_indices)
            else:
                return self._get_mha_buffer_meta(keys, host_indices)

    def _batch_postprocess(
        self, results: List[int], is_set_operate=False, key_multiplier=None
    ):
        """
        refer to https://github.com/kvcache-ai/Mooncake/blob/main/mooncake-store/include/pybind_client.h
        for batch_get_into, results is Vector of integers,
            where each element is the number of bytes read on success, or a negative value on error
        for batch_put_from, results is Vector of integers,
            where each element is 0 on success, or a negative value on error
        """
        if key_multiplier is None:
            if self.is_mla_backend:
                key_multiplier = 1
            else:
                key_multiplier = 2
                if self.should_split_heads:
                    key_multiplier *= self.split_factor

        result_groups = [
            results[i : i + key_multiplier]
            for i in range(0, len(results), key_multiplier)
        ]
        return [
            (
                all(res == 0 for res in group)
                if is_set_operate
                else all(res > 0 for res in group)
            )
            for group in result_groups
        ]

    def _node_host_indices(
        self, extra_info: Optional[HiCacheStorageExtraInfo]
    ) -> Optional[List[torch.Tensor]]:
        """Every node rank's host indices for a DCP node object's KV IO."""
        if self.mla_dcp_node_aggregate is None:
            return None
        indices = None if extra_info is None else extra_info.node_host_indices
        if indices is None or len(indices) != self.mla_dcp_node_aggregate.node_size:
            # Moving only this rank's share would write or fill a partial node
            # object under the node key.
            raise ValueError(
                "DCP node-aggregated KV IO needs every node rank's host indices."
            )
        return indices

    def batch_get_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        if self.mem_pool_host.kv_buffer is None:
            # DeepSeek V4's KV anchor is logical only; v2 side pools carry data.
            return [True] * len(keys)
        if self._is_grouped(PoolName.KV):
            return self._grouped_get(keys, PoolName.KV, host_indices, extra_info)

        # Apply config prefix if available.
        keys = self._tag_keys(keys)

        node_host_indices = self._node_host_indices(extra_info)
        key_strs, buffer_ptrs, buffer_sizes = (
            self._batch_preprocess(keys, host_indices)
            if node_host_indices is None
            else self._batch_preprocess(keys, host_indices, node_host_indices)
        )

        start_time = time.perf_counter()
        with self.request_context(**self._request_context_from_extra_info(extra_info)):
            get_results = self._get_batch_zero_copy_impl(
                key_strs, buffer_ptrs, buffer_sizes
            )
        end_time = time.perf_counter()

        if self.enable_storage_metrics:
            nbytes = sum(res for res in get_results if res > 0)
            elapsed = end_time - start_time
            self._record_io(
                str(PoolName.KV),
                "get",
                objects=len(key_strs),
                pages=len(keys),
                nbytes=nbytes,
                seconds=elapsed,
            )
            self.prefetch_pgs.append(len(keys))
            self.prefetch_bandwidth.append(
                (nbytes / (1 << 30)) / elapsed if elapsed > 0 else 0.0
            )

        # A short object leaves part of its buffers untouched (for a bundled
        # object, the indexer/draft rows), so a page hits only when every
        # component read exactly its expected bytes, as in _get_objects.
        results = list(get_results)
        expected = [_object_nbytes(size) for size in buffer_sizes]
        width = len(key_strs) // len(keys)
        return [
            results[i : i + width] == expected[i : i + width]
            for i in range(0, len(expected), width)
        ]

    def batch_set_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        if self.mem_pool_host.kv_buffer is None:
            # DeepSeek V4's KV anchor is logical only; v2 side pools carry data.
            return [True] * len(keys)
        if self._is_grouped(PoolName.KV):
            start_page = 0 if extra_info is None else extra_info.start_page
            return self._grouped_set(keys, PoolName.KV, host_indices, start_page)

        # Write path carries the request context: the backup op's
        # caller_id/caller_role and -- when the hicache span was exported --
        # its trace_id/span_id reach the bridge so backup spans correlate to
        # the (real or virtual) root.
        with self.request_context(**self._request_context_from_extra_info(extra_info)):
            # Apply config prefix if available.
            keys = self._tag_keys(keys)

            node_host_indices = self._node_host_indices(extra_info)
            key_strs, buffer_ptrs, buffer_sizes = (
                self._batch_preprocess(keys, host_indices)
                if node_host_indices is None
                else self._batch_preprocess(keys, host_indices, node_host_indices)
            )
            key_multiplier = len(key_strs) // len(keys)
            group_ids = (
                self._expand_group_ids(keys, key_multiplier)
                if self._can_use_group_semantics()
                else None
            )
            exist_result = self._batch_exist_for_write(key_strs)
            self._record_io(
                str(PoolName.KV), "exists", objects=len(key_strs), pages=len(keys)
            )

            set_keys = []
            set_buffer_ptrs = []
            set_buffer_sizes = []
            set_indices = []
            set_results = [-1] * len(key_strs)
            for i in range(len(key_strs)):
                if exist_result[i] != 1:
                    set_keys.append(key_strs[i])
                    set_buffer_ptrs.append(buffer_ptrs[i])
                    set_buffer_sizes.append(buffer_sizes[i])
                    set_indices.append(i)
                else:
                    set_results[i] = 0

            # Only set non-existing keys to storage
            if len(set_keys) > 0:
                start_time = time.perf_counter()
                put_results = self._put_batch_zero_copy_impl(
                    set_keys,
                    set_buffer_ptrs,
                    set_buffer_sizes,
                    self._filter_group_ids(group_ids, set_indices),
                )
                end_time = time.perf_counter()

                if self.enable_storage_metrics:
                    nbytes = sum(
                        _object_nbytes(size)
                        for size, res in zip(set_buffer_sizes, put_results)
                        if res == 0
                    )
                    elapsed = end_time - start_time
                    self._record_io(
                        str(PoolName.KV),
                        "put",
                        objects=len(set_keys),
                        pages=len({i // key_multiplier for i in set_indices}),
                        nbytes=nbytes,
                        seconds=elapsed,
                    )
                    self.backup_pgs.append(len(set_keys))
                    self.backup_bandwidth.append(
                        (nbytes / (1 << 30)) / elapsed if elapsed > 0 else 0.0
                    )

                for i in range(len(set_indices)):
                    set_results[set_indices[i]] = put_results[i]

            return self._batch_postprocess(set_results, is_set_operate=True)

    def set(
        self,
        key,
        value: Optional[Any] = None,
        target_location: Optional[List[int]] = None,
        target_sizes: Optional[List[int]] = None,
    ) -> bool:
        # Only support zero copy set for now
        assert target_location is not None and target_sizes is not None
        exist_result = self._batch_exist_for_write([key])
        if exist_result[0] == 1:
            return True
        put_result = self._put_batch_zero_copy_impl(
            [key], [target_location], [target_sizes]
        )
        return put_result[0] == 0

    def batch_set(
        self,
        keys: List[str],
        values: Optional[List[torch.Tensor]] = None,
        target_locations: Optional[List[int]] = None,
        target_sizes: Optional[List[int]] = None,
    ) -> bool:
        # Only support zero copy set for now
        assert target_locations is not None and target_sizes is not None
        assert len(keys) == len(target_locations) == len(target_sizes)

        if len(keys) == 0:
            return False

        for i in range(len(keys)):
            if (
                keys[i] is None
                or target_locations[i] is None
                or target_sizes[i] is None
            ):
                return False

        exist_result = self._batch_exist_for_write(keys)
        set_keys = []
        set_target_locations = []
        set_target_sizes = []
        set_indices = []
        for i in range(len(keys)):
            if exist_result[i] != 1:
                set_keys.append(keys[i])
                set_target_locations.append(target_locations[i])
                set_target_sizes.append(target_sizes[i])
                set_indices.append(i)
        # Only set non-existing keys to storage
        start_time = time.perf_counter()
        put_result = self._put_batch_zero_copy_impl(
            set_keys, set_target_locations, set_target_sizes
        )
        end_time = time.perf_counter()

        if self.enable_storage_metrics:
            elapsed = end_time - start_time
            self.backup_pgs.append(len(set_keys))
            self.backup_bandwidth.append(
                len(set_keys) / elapsed * self.gb_per_page if elapsed > 0 else 0.0
            )

        for i in range(len(set_indices)):
            if put_result[i] == 0:
                exist_result[set_indices[i]] = 1

        success_count = 0
        for i in range(len(keys)):
            if exist_result[i] != 1:
                break
            success_count += 1
        # TODO: return the number of consecutive successful operations from the start.
        return success_count == len(keys)

    def get(
        self,
        key,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        assert target_location is not None and target_sizes is not None
        get_result = self._get_batch_zero_copy_impl(
            [key], [target_location], [target_sizes]
        )
        return get_result[0] >= 0

    def batch_get(
        self,
        keys: List[str],
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> int:
        assert len(keys) == len(target_locations) == len(target_sizes)
        if len(keys) == 0:
            return 0

        start_time = time.perf_counter()
        get_result = self._get_batch_zero_copy_impl(
            keys, target_locations, target_sizes
        )
        end_time = time.perf_counter()

        if self.is_mla_backend:
            key_multiplier = 1
        else:
            key_multiplier = 2

        if self.enable_storage_metrics:
            elapsed = end_time - start_time
            self.prefetch_pgs.append(len(keys))
            self.prefetch_bandwidth.append(
                len(keys) / elapsed * self.gb_per_page if elapsed > 0 else 0.0
            )

        for i in range(len(keys)):
            if get_result[i] < 0:
                return i // key_multiplier
        return len(keys) // key_multiplier

    def exists(self, key) -> bool:
        exist_result = self._batch_exist([key])
        return exist_result[0] == 1

    def batch_exists(
        self, keys, extra_info: Optional[HiCacheStorageExtraInfo] = None
    ) -> int:
        if (
            isinstance(self.mem_pool_host, MLATokenToKVPoolHost)
            and self.mem_pool_host.host_buffer_read_only
        ):
            # Follower: the leader's real hit count wins the cache-group
            # all_reduce(MIN).
            return len(keys)
        # Apply config prefix if available.
        keys = self._tag_keys(keys)

        if self.is_mla_backend:
            suffix = self._mla_kv_object_suffix()
            query_keys = [f"{key}{suffix}" for key in keys]
            key_multiplier = 1
        else:
            query_keys = []
            if self.should_split_heads:
                for key in keys:
                    for suffix in self.mha_suffix:
                        query_keys.append(f"{key}_{suffix}_k")
                        query_keys.append(f"{key}_{suffix}_v")
                key_multiplier = 2 * self.split_factor
            else:
                for key in keys:
                    query_keys.append(f"{key}_{self.mha_suffix}_k")
                    query_keys.append(f"{key}_{self.mha_suffix}_v")
                key_multiplier = 2

        with self.request_context(**self._request_context_from_extra_info(extra_info)):
            exist_result = self._batch_exist(query_keys)
        self._record_io(
            str(PoolName.KV), "exists", objects=len(query_keys), pages=len(keys)
        )
        for i in range(len(query_keys)):
            if exist_result[i] != 1:
                return i // key_multiplier
        return len(query_keys) // key_multiplier

    def close(self):
        # MooncakeDistributedStore will automatically call the destructor, so
        # it is unnecessary to close it manually.
        pass

    def clear(self) -> None:
        self.store.remove_all()

    def _put_batch_zero_copy_impl(
        self,
        key_strs: List[str],
        buffer_ptrs: List[Any],
        buffer_sizes: List[Any],
        group_ids: Optional[List[str]] = None,
        session_ids: Optional[List[str]] = None,
    ) -> List[int]:
        config = None
        if self._can_use_group_semantics() and group_ids is not None:
            if len(group_ids) != len(key_strs):
                raise ValueError(
                    "Mooncake group_ids length must match key_strs length: "
                    f"{len(group_ids)} != {len(key_strs)}"
                )
            config = self._replicate_config_cls()
            config.group_ids = group_ids
        if session_ids is not None:
            config = config or self._replicate_config_cls()
            config.session_ids = session_ids

        if self._uses_multi_buffer(buffer_ptrs):
            config = config or self._replicate_config_cls()
            return self.store.batch_put_from_multi_buffers(
                key_strs, buffer_ptrs, buffer_sizes, config
            )
        elif config is not None:
            return self.store.batch_put_from(
                key_strs, buffer_ptrs, buffer_sizes, config
            )
        else:
            return self.store.batch_put_from(key_strs, buffer_ptrs, buffer_sizes)

    def _get_batch_zero_copy_impl(
        self,
        key_strs: List[str],
        buffer_ptrs: List[Any],
        buffer_sizes: List[Any],
        # None: the caller spans several pools and attributes failures itself.
        pool: Optional[str] = "kv",
    ) -> List[int]:
        if self._uses_multi_buffer(buffer_ptrs):
            results = self.store.batch_get_into_multi_buffers(
                key_strs, buffer_ptrs, buffer_sizes
            )
        else:
            results = self.store.batch_get_into(key_strs, buffer_ptrs, buffer_sizes)
        # Fast path: one min() over the batch; per-key counting only on failure.
        if (
            pool is not None
            and self.enable_diagnostic_metrics
            and results
            and min(results) <= 0
        ):
            self._record_read_failures(pool, results)
        return results

    def _record_read_failures(self, pool: str, results: List[int]) -> None:
        failed = {}
        for res in results:
            if res <= 0:
                failed[res] = failed.get(res, 0) + 1
        with self._read_failed_keys_lock:
            for code, count in failed.items():
                key = (pool, code)
                self._read_failed_keys[key] = self._read_failed_keys.get(key, 0) + count
                if key not in self._read_codes_logged:
                    # Once per (pool, raw value): shows which values batch_get
                    # actually returns, to map them onto Mooncake error codes.
                    self._read_codes_logged.add(key)
                    logger.warning(
                        "Mooncake batch read first saw value %d for pool=%s "
                        "(%d keys in this batch)",
                        code,
                        pool,
                        count,
                    )

    def _batch_exist(self, key_strs: List[str]) -> List[int]:
        return self.store.batch_is_exist(key_strs)

    def _batch_exist_for_write(self, key_strs: List[str]) -> List[int]:
        if not key_strs:
            return []
        if self.refresh_disk_on_put_exists:
            try:
                probe = self.store.batch_probe_key
            except AttributeError as error:
                unsupported_reason = str(error)
            else:
                try:
                    return probe(key_strs, "RefreshDisk")
                except ValueError as error:
                    if str(error) != "Unknown batch_probe_key policy: RefreshDisk":
                        raise
                    unsupported_reason = str(error)
            if not self._refresh_disk_unsupported_warned:
                with self._refresh_disk_warning_lock:
                    if not self._refresh_disk_unsupported_warned:
                        self._refresh_disk_unsupported_warned = True
                        logger.warning(
                            "Mooncake binding does not support RefreshDisk; falling "
                            "back to ordinary exists for writes. Upgrade Mooncake "
                            "to enable SSD refresh: %s",
                            unsupported_reason,
                        )
        return self._batch_exist(key_strs)

    def get_stats(self):
        storage_metrics = StorageMetrics()
        storage_metrics.prefetch_pgs.extend(self.prefetch_pgs)
        storage_metrics.backup_pgs.extend(self.backup_pgs)
        storage_metrics.prefetch_bandwidth.extend(self.prefetch_bandwidth)
        storage_metrics.backup_bandwidth.extend(self.backup_bandwidth)
        self.prefetch_pgs.clear()
        self.backup_pgs.clear()
        self.prefetch_bandwidth.clear()
        self.backup_bandwidth.clear()
        with self._read_failed_keys_lock:
            storage_metrics.read_failed_keys = self._read_failed_keys
            self._read_failed_keys = {}
        with self._io_stats_lock:
            storage_metrics.storage_io = self._storage_io
            storage_metrics.storage_io_durations = self._storage_io_durations
            storage_metrics.storage_hit_limited = self._storage_hit_limited
            self._storage_io = {}
            self._storage_io_durations = []
            self._storage_hit_limited = {}
        storage_metrics.host_pool_bytes = dict(self._host_pool_bytes)
        return storage_metrics

    def _record_io(
        self,
        pool: str,
        op: str,
        *,
        objects: int,
        pages: int,
        nbytes: int = 0,
        seconds: Optional[float] = None,
    ) -> None:
        if not self.enable_storage_metrics or objects == 0:
            return
        with self._io_stats_lock:
            totals = self._storage_io.setdefault((pool, op), [0, 0, 0])
            totals[0] += objects
            totals[1] += pages
            totals[2] += nbytes
            if seconds is not None and self.enable_diagnostic_metrics:
                self._storage_io_durations.append((pool, op, seconds))

    def _record_hit_limited(self, pool: str) -> None:
        if not self.enable_storage_metrics:
            return
        with self._io_stats_lock:
            self._storage_hit_limited[pool] = self._storage_hit_limited.get(pool, 0) + 1

    def _record_host_pool_bytes(self, pool: str, host_pool: HostKVCache) -> None:
        if not isinstance(host_pool, HostKVCache):
            return
        # Lazy: the node-leader module pulls in distributed state.
        from sglang.srt.mem_cache.mla_host_node_leader import (
            NodeSharedHostTensorAllocator,
            NodeShardedHostTensorAllocator,
        )

        nbytes = sum(
            buffer.nbytes for buffer in self._iter_host_pool_buffers(host_pool)
        )
        if nbytes == 0 or host_pool.host_buffer_read_only:
            # Logical anchors and node-leader followers own no host copy.
            return
        # The MLA leader buffer holds the whole node's copy; a draft node-merge
        # or DCP node-sharded rank holds its slice of one node buffer. Either
        # way, sum over ranks.
        allocator = getattr(host_pool, "allocator", None)
        sharing = (
            "node"
            if isinstance(
                allocator,
                (NodeSharedHostTensorAllocator, NodeShardedHostTensorAllocator),
            )
            else "rank"
        )
        self._host_pool_bytes[(pool, sharing)] = nbytes

    @staticmethod
    def _resolve_draft_node_merge(host_pool: Any):
        if not isinstance(host_pool, HostKVCache):
            return None
        # Lazy: the node-leader module pulls in distributed state.
        from sglang.srt.mem_cache.hicache_draft_node_merge import (
            DraftNodeShareAllocator,
        )

        if not isinstance(
            getattr(host_pool, "allocator", None), DraftNodeShareAllocator
        ):
            return None
        return host_pool.allocator.merge
