import asyncio
import base64
import contextlib
import errno
import itertools
import json
import logging
import random
import threading
import time
import uuid
import weakref
from abc import ABC, abstractmethod
from array import array
from collections import OrderedDict, defaultdict, deque
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import IntEnum
from functools import cached_property
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

import aiohttp
import numpy as np
import torch
import uvicorn
import zmq
import zmq.asyncio
from aiohttp import ClientSession, ClientTimeout
from fastapi import FastAPI
from fastapi.responses import Response
from transformers import PretrainedConfig

from sglang.srt.disaggregation.encoder import stage_metrics
from sglang.srt.disaggregation.encoder.flow_control import (
    OVERLOAD_HEADER,
    DispatchBudget,
    MediaWindow,
    WindowFull,
)
from sglang.srt.disaggregation.encoder.wire import (
    ENCODE_BIN_CONTENT_TYPE,
    pack_encode_bin,
)
from sglang.srt.distributed.parallel_state import get_mooncake_transfer_engine
from sglang.srt.environ import envs
from sglang.srt.hf_transformers import get_processor
from sglang.srt.managers.io_struct import (
    AbortReq,
    EncoderDispatchErrorReq,
    GenerateReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.multimodal_processor import get_mm_processor, import_processors
from sglang.srt.mem_cache.events import attach_mm_routing_labels
from sglang.srt.multimodal.cache import media_preprocess_kwargs
from sglang.srt.multimodal.media_io import ImageData, VideoData
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.token_space_mm_process.registry import (
    register_token_space_models,
)
from sglang.srt.multimodal.transport import determine_tensor_transport_mode
from sglang.srt.observability.trace import fastapi_telemetry_disabled_kwargs
from sglang.srt.runtime_context import (
    get_device,
    get_disagg,
    get_exec,
    get_mm,
    get_model,
    get_parallel,
    get_serving,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.json_response import ORJSONResponse
from sglang.srt.utils.network import (
    NetworkAddress,
    get_local_ip_auto,
    get_zmq_socket_on_host,
)
from sglang.srt.utils.serialization import safe_pickle_loads

logger = logging.getLogger(__name__)

_LEGACY_ATTEMPT_STATE: ContextVar[Optional[Dict[str, Any]]] = ContextVar(
    "sglang_legacy_attempt_state", default=None
)

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler


def is_epd_accelerator(device: torch.device | str) -> bool:
    """Whether EPD copies tensors on ``device`` to CPU and syncs its stream."""
    # Not an allowlist: on NPU, torch_npu's transfer_to_npu made the old is_cuda
    # checks true as well, so naming devices would drop NPU's syncs.
    return torch.device(device).type != "cpu"


class _ReceiveRegistrationRunner:
    """Run encoder receive-URL registration off the scheduler thread."""

    def __init__(self, name: str):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run, daemon=True, name=name)
        self.thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def submit(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop)


def _mark_keep_device_embedding(mm_inputs) -> None:
    """Tell general_mm_embed_routine not to copy embeddings back to CPU."""
    if mm_inputs is None:
        return
    for item in mm_inputs.mm_items:
        item.keep_device_embedding = True


class EncoderBootstrapServer:
    """Lightweight bootstrap server for dynamic encoder discovery.

    Built on FastAPI + uvicorn to match the style of
    :mod:`sglang.srt.entrypoints.http_server`.  Runs in a daemon thread so
    the language-only tokenizer manager's main loop is unblocked.

    The set of registered URLs is exposed as the ``urls`` list passed in at
    construction time.  Callers that want to observe registrations without
    going through HTTP -- typically a co-located :class:`MMReceiver` -- share
    that list by reference: register/unregister mutate it in place under an
    internal lock, and the receiver simply reads ``self.encode_urls`` (the
    same list).  When ``urls`` is ``None`` the server allocates its own list,
    accessible through :meth:`list_urls`.

    Health-check tuning is controlled by env vars
    ``SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_INTERVAL`` (seconds; 0 disables),
    ``SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_TIMEOUT`` (seconds), and
    ``SGLANG_ENCODER_BOOTSTRAP_EVICTED_TTL`` (seconds; 0 keeps probing
    forever). Explicit constructor args take precedence over the env vars.
    """

    def __init__(
        self,
        host: str,
        port: int,
        urls: Optional[List[str]] = None,
        health_check_interval: Optional[float] = None,
        health_check_timeout: Optional[float] = None,
        evicted_ttl: Optional[float] = None,
    ):
        self.host = host
        self.port = port
        if urls is not None:
            for i in range(len(urls)):
                urls[i] = self._normalize_url(urls[i])
            self._urls: List[str] = urls
        else:
            self._urls = []
        # Static URLs (e.g. from --encoder-urls) are never permanently dropped
        # by _evicted_ttl so fixed-address encoders always revive on recovery.
        self._static_urls: set[str] = set(self._urls)
        self._lock = threading.Lock()
        self._server: Optional[uvicorn.Server] = None  # set in _run_server
        self._health_check_interval = (
            health_check_interval
            if health_check_interval is not None
            else envs.SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_INTERVAL.get()
        )
        self._health_check_timeout = (
            health_check_timeout
            if health_check_timeout is not None
            else envs.SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_TIMEOUT.get()
        )
        self._evicted_ttl = (
            evicted_ttl
            if evicted_ttl is not None
            else envs.SGLANG_ENCODER_BOOTSTRAP_EVICTED_TTL.get()
        )
        # Evict only after this many consecutive probe failures (a busy
        # encoder can miss a single short-timeout probe under load), and keep
        # probing evicted URLs so they re-register automatically once healthy.
        # Values are eviction timestamps; URLs older than ``_evicted_ttl``
        # (when > 0) are permanently dropped.
        self._health_fail_threshold = 3
        self._health_fail_counts: Dict[str, int] = {}
        self._evicted_urls: Dict[str, float] = {}
        # Sliding-window request-level failure timestamps per encoder URL
        # (excludes client 400/422).
        self._req_fail_timestamps: Dict[str, deque] = {}

        @asynccontextmanager
        async def lifespan(fast_api_app: FastAPI):
            tasks = [
                asyncio.create_task(coro) for coro in self._background_coroutines()
            ]
            try:
                yield
            finally:
                for task in tasks:
                    task.cancel()
                for task in tasks:
                    try:
                        await task
                    except (asyncio.CancelledError, Exception):
                        pass

        self.app = FastAPI(
            lifespan=lifespan, openapi_url=None, **fastapi_telemetry_disabled_kwargs()
        )

        @self.app.get("/health")
        async def _health() -> Response:
            return Response("OK")

        @self.app.post("/register_encoder_url")
        async def _register(data: dict):
            url = data.get("url") if isinstance(data, dict) else None
            if not url:
                return ORJSONResponse(
                    {"error": "Missing or empty 'url' field"}, status_code=400
                )
            heartbeat = (
                bool(data.get("heartbeat", False)) if isinstance(data, dict) else False
            )
            self.register(url, heartbeat=heartbeat)
            return Response("OK")

        @self.app.delete("/unregister_encoder_url")
        async def _unregister(data: dict):
            url = data.get("url") if isinstance(data, dict) else None
            if not url:
                return ORJSONResponse(
                    {"error": "Missing or empty 'url' field"}, status_code=400
                )
            self.unregister(url)
            return Response("OK")

        @self.app.get("/list_encoder_urls")
        async def _list():
            return {"encoder_urls": self.list_urls()}

        self._install_routes(self.app)

        self.thread = threading.Thread(
            target=self._run_server, daemon=True, name="EncoderBootstrap"
        )
        self.thread.start()

    def _background_coroutines(self) -> list:
        """Coroutines run on the server's event loop for its lifetime."""
        if self._health_check_interval > 0:
            return [self._health_check_loop()]
        return []

    def _install_routes(self, app: FastAPI) -> None:
        """Hook for subclasses to add routes before the server thread starts."""

    # ------------------------------------------------------------------ #
    # In-process API (thread-safe; safe to call from any thread)         #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _normalize_url(url: str) -> str:
        return url.rstrip("/")

    def register(self, url: str, *, heartbeat: bool = False) -> bool:
        """Add *url* if not already present.  Returns True if added.

        When *heartbeat* is True (periodic keepalive from a running encoder),
        an already health-evicted URL is NOT revived here — it must pass
        the bootstrap server's ``/health`` probe loop first.  Unknown URLs
        (e.g. after a P restart) are admitted normally.
        """
        url = self._normalize_url(url)
        with self._lock:
            if heartbeat and url in self._evicted_urls:
                logger.debug(
                    f"Ignoring heartbeat registration for evicted encoder URL: {url}"
                )
                return False
            if heartbeat and url in self._urls:
                logger.debug(
                    f"Heartbeat confirmed active encoder URL without resetting failures: {url}"
                )
                return False
            self._health_fail_counts.pop(url, None)
            self._evicted_urls.pop(url, None)
            if hasattr(self, "_req_fail_timestamps"):
                self._req_fail_timestamps.pop(url, None)
            if url not in self._urls:
                self._urls.append(url)
                logger.info(f"Registered encoder URL: {url}")
                return True
            logger.debug(f"Encoder URL already registered: {url}")
            return False

    def unregister(self, url: str) -> bool:
        """Remove *url* if present.  Returns True if removed.

        An explicit unregister also drops the URL from the health-check
        revival set so it does not come back automatically.
        """
        url = self._normalize_url(url)
        with self._lock:
            removed = url in self._urls or url in self._evicted_urls
            if url in self._urls:
                self._urls.remove(url)
            self._evicted_urls.pop(url, None)
            self._health_fail_counts.pop(url, None)
            if hasattr(self, "_static_urls"):
                self._static_urls.discard(url)
            if hasattr(self, "_req_fail_timestamps"):
                self._req_fail_timestamps.pop(url, None)
            if removed:
                logger.info(f"Unregistered encoder URL: {url}")
            return removed

    def list_urls(self) -> List[str]:
        """Return a snapshot of all registered encoder URLs."""
        with self._lock:
            return list(self._urls)

    def record_request_failure(
        self, url: str, *, now: Optional[float] = None
    ) -> bool:
        """Record a transport/5xx/timeout failure and evict ``url`` on threshold breach.

        Returns True if this call evicted ``url`` from active rotation (the
        existing health-check loop keeps probing ``_evicted_urls`` for revival).
        When health checking is disabled (``_health_check_interval <= 0``),
        never evict because nothing could revive the URL later.
        """
        url = self._normalize_url(url)
        if getattr(self, "_health_check_interval", 1.0) <= 0:
            return False
        threshold = max(1, int(envs.SGLANG_ENCODER_FAIL_EVICT_THRESHOLD.get()))
        window_s = max(0.0, float(envs.SGLANG_ENCODER_FAIL_EVICT_WINDOW_S.get()))
        ts = time.monotonic() if now is None else float(now)
        evicted = False
        with self._lock:
            if not hasattr(self, "_req_fail_timestamps"):
                self._req_fail_timestamps = {}
            if url not in self._urls:
                return False
            dq = self._req_fail_timestamps.setdefault(url, deque())
            cutoff = ts - window_s
            while dq and dq[0] < cutoff:
                dq.popleft()
            dq.append(ts)
            if len(dq) >= threshold:
                self._urls.remove(url)
                self._evicted_urls[url] = ts
                self._health_fail_counts.pop(url, None)
                self._req_fail_timestamps.pop(url, None)
                evicted = True
        if evicted:
            logger.warning(
                "Circuit-breaker evicted encoder %s after %d request failures "
                "within %.1fs (will revive via /health)",
                url,
                threshold,
                window_s,
            )
        return evicted

    def record_request_success(self, url: str) -> None:
        """Clear sliding-window request failures after a healthy response."""
        url = self._normalize_url(url)
        with self._lock:
            if hasattr(self, "_req_fail_timestamps"):
                self._req_fail_timestamps.pop(url, None)

    # ------------------------------------------------------------------ #
    # Health check                                                       #
    # ------------------------------------------------------------------ #
    async def _probe(self, session, url: str) -> bool:
        try:
            async with session.get(f"{url}/health") as resp:
                return resp.status == 200
        except Exception:
            return False

    async def _health_check_loop(self):
        """Probe registered (and previously evicted) encoders periodically.

        A URL is evicted only after ``_health_fail_threshold`` consecutive
        probe failures — a busy encoder may miss a single short-timeout probe
        under load. Evicted URLs keep being probed and re-register
        automatically once they respond again. After ``_evicted_ttl`` seconds
        without a successful probe (when > 0), they are permanently dropped
        so a dead encoder does not get probed forever.
        """

        timeout = ClientTimeout(total=self._health_check_timeout)
        self._health_wake_loop = asyncio.get_running_loop()
        self._health_wake = asyncio.Event()
        # Stagger initial probes across P nodes so startup doesn't trigger a
        # synchronized thundering herd of /health checks on the same millisecond.
        first_delay = random.uniform(0.0, self._health_check_interval)
        first_iteration = True
        # Reuse one persistent ClientSession across probe intervals so TCP
        # keep-alive connections to E /health are preserved instead of opening
        # and closing fresh sockets every tick.
        async with ClientSession(timeout=timeout) as session:
            while True:
                try:
                    if first_iteration:
                        first_iteration = False
                        if first_delay > 0:
                            with contextlib.suppress(asyncio.TimeoutError):
                                await asyncio.wait_for(
                                    self._health_wake.wait(), timeout=first_delay
                                )
                            self._health_wake.clear()
                    else:
                        with contextlib.suppress(asyncio.TimeoutError):
                            await asyncio.wait_for(
                                self._health_wake.wait(),
                                timeout=self._health_check_interval,
                            )
                        self._health_wake.clear()
                    now = time.monotonic()
                    with self._lock:
                        expired = []
                        if self._evicted_ttl > 0:
                            static_urls = getattr(self, "_static_urls", ())
                            k8s_urls = getattr(self, "_k8s_urls", ())
                            expired = [
                                url
                                for url, ts in self._evicted_urls.items()
                                if url not in static_urls
                                and url not in k8s_urls
                                and now - ts >= self._evicted_ttl
                            ]
                            for url in expired:
                                self._evicted_urls.pop(url, None)
                                self._health_fail_counts.pop(url, None)
                                if hasattr(self, "_req_fail_timestamps"):
                                    self._req_fail_timestamps.pop(url, None)
                        candidates = list(
                            dict.fromkeys(self._urls + list(self._evicted_urls))
                        )
                    if expired:
                        logger.warning(
                            f"Health check permanently dropped {len(expired)} "
                            f"encoder(s) after {self._evicted_ttl}s unhealthy: "
                            f"{expired}"
                        )
                    if not candidates:
                        continue
                    results = await asyncio.gather(
                        *(self._probe(session, url) for url in candidates),
                        return_exceptions=True,
                    )
                    evicted, revived = [], []
                    with self._lock:
                        for url, ok in zip(candidates, results):
                            if ok is True:
                                self._health_fail_counts.pop(url, None)
                                if url in self._evicted_urls:
                                    self._evicted_urls.pop(url, None)
                                    if hasattr(self, "_req_fail_timestamps"):
                                        self._req_fail_timestamps.pop(url, None)
                                    if url not in self._urls:
                                        self._urls.append(url)
                                    revived.append(url)
                            else:
                                if url in self._evicted_urls:
                                    continue
                                count = self._health_fail_counts.get(url, 0) + 1
                                self._health_fail_counts[url] = count
                                if count >= self._health_fail_threshold:
                                    if url in self._urls:
                                        self._urls.remove(url)
                                    self._evicted_urls[url] = now
                                    self._health_fail_counts.pop(url, None)
                                    if hasattr(self, "_req_fail_timestamps"):
                                        self._req_fail_timestamps.pop(url, None)
                                    evicted.append(url)
                    if revived:
                        logger.info(
                            f"Health check revived {len(revived)} encoder(s): {revived}"
                        )
                    if evicted:
                        logger.warning(
                            f"Health check evicted {len(evicted)} encoder(s) after "
                            f"{self._health_fail_threshold} consecutive failures "
                            f"(will re-add when healthy): {evicted}"
                        )
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.error(f"Health check loop error: {e}", exc_info=True)

    # ------------------------------------------------------------------ #
    # Lifecycle                                                          #
    # ------------------------------------------------------------------ #
    def _run_server(self):
        config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
            loop="auto",
        )
        self._server = uvicorn.Server(config)
        logger.info(
            f"EncoderBootstrapServer starting on {self.host}:{self.port} "
            f"(health_check every {self._health_check_interval}s, "
            f"timeout {self._health_check_timeout}s)"
        )
        try:
            self._server.run()
        except Exception as e:
            logger.error(f"EncoderBootstrapServer error: {e}", exc_info=True)

    def close(self):
        if self._server is not None:
            # uvicorn polls should_exit on its own event loop; thread-safe.
            self._server.should_exit = True
            logger.info("Stopping EncoderBootstrapServer...")
        if self.thread.is_alive():
            self.thread.join(timeout=5)
            logger.info("EncoderBootstrapServer thread stopped")


def _grpc_target(url: str) -> str:
    if url.startswith("grpc://"):
        return url[len("grpc://") :]
    if url.startswith("grpcs://"):
        raise ValueError("grpcs:// is not supported; use grpc://")
    return url


def _normalize_embedding_ports(embedding_port):
    if embedding_port is None:
        return []
    if isinstance(embedding_port, list):
        return embedding_port
    return [embedding_port]


async def _grpc_scheduler_receive_url(target, req_id, receive_url, receive_count):
    import grpc

    from sglang.encoder.v1 import encoder_pb2, encoder_pb2_grpc

    timeout_secs = envs.SGLANG_ENCODER_GRPC_TIMEOUT_SECS.get()
    channel = grpc.aio.insecure_channel(target)
    stub = encoder_pb2_grpc.SglangEncoderStub(channel)
    try:
        await stub.SchedulerReceiveUrl(
            encoder_pb2.SchedulerReceiveUrlRequest(
                req_id=req_id,
                receive_url=receive_url,
                receive_count=receive_count,
            ),
            timeout=timeout_secs,
        )
    finally:
        await channel.close()


def _grpc_encode_request(target, encode_request):
    import grpc

    from sglang.encoder.v1 import encoder_pb2, encoder_pb2_grpc

    timeout_secs = envs.SGLANG_ENCODER_GRPC_TIMEOUT_SECS.get()
    channel = grpc.insecure_channel(target)
    stub = encoder_pb2_grpc.SglangEncoderStub(channel)
    try:
        response = stub.Encode(
            encoder_pb2.EncodeRequest(
                mm_items=encode_request["mm_items"],
                req_id=encode_request["req_id"],
                num_parts=encode_request["num_parts"],
                part_idx=encode_request["part_idx"],
                prefill_host=encode_request["prefill_host"],
                embedding_port=_normalize_embedding_ports(
                    encode_request["embedding_port"]
                ),
            ),
            timeout=timeout_secs,
        )
        return response
    finally:
        channel.close()


async def _gather_blocking_grpc_calls(calls):
    """Wait for synchronous gRPC threads to stop before propagating cancellation."""
    future = asyncio.gather(*calls, return_exceptions=True)
    try:
        results = await asyncio.shield(future)
    except asyncio.CancelledError:
        results = await asyncio.shield(future)
        for result in results:
            if isinstance(result, Exception):
                logger.error("gRPC call failed while draining cancellation: %s", result)
        raise

    for result in results:
        if isinstance(result, Exception):
            raise result
    return results


class EncoderItemError(Exception):
    """Error raised while encoding one or more demand items on a remote encoder."""

    def __init__(
        self,
        message: str,
        status_code: int = int(HTTPStatus.BAD_GATEWAY),
        *,
        is_local_transport_error: bool = False,
    ):
        super().__init__(message)
        self.message = message
        self.status_code = int(status_code)
        self.is_local_transport_error = bool(is_local_transport_error)


def _release_exception_frames(err: BaseException) -> None:
    """Drop traceback frames so failed uploads do not retain packed media."""
    seen = set()
    current: Optional[BaseException] = err
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        current.__traceback__ = None
        current = current.__cause__ or current.__context__


class EncoderIngressFull(EncoderItemError):
    """One busy endpoint: try another encoder without counting a failure."""

    def __init__(self, message: str):
        super().__init__(message, HTTPStatus.SERVICE_UNAVAILABLE)


class EncoderOverloadedError(EncoderItemError):
    """Raised when the control-plane router proactively sheds an item because
    every healthy candidate encoder has reached ``max_inflight_patches``.

    Callers with ``--epd-enable-local-fallback`` treat this as an immediate
    overflow signal to materialize locally without retries or breaker eviction.
    """

    def __init__(
        self,
        message: str,
        *,
        min_load_patches: Optional[int] = None,
        max_inflight_patches: Optional[int] = None,
    ):
        super().__init__(message, int(HTTPStatus.SERVICE_UNAVAILABLE))
        self.min_load_patches = min_load_patches
        self.max_inflight_patches = max_inflight_patches
        self.fallback_reason = "router_overloaded"


@dataclass
class EncodeItemSpec:
    """One logical media unit dispatched to an encoder via ``POST /encode_bin``."""

    item_index: int
    modality: Modality
    payload: bytes
    content_hash: Optional[str] = None
    expected_grid_thw: Optional[Tuple[int, int, int]] = None
    original_size: Optional[Tuple[int, int]] = None
    patch_count: Optional[int] = None
    preprocess_kwargs: Optional[Dict[str, Any]] = None
    video_chunks: Optional[List[Dict[str, Any]]] = None


@dataclass
class EncodedItemResult:
    """Result returned by ``MMReceiverHTTP.encode_and_recv_items`` for one item."""

    item_index: int
    embedding: torch.Tensor
    grid_thw: Any
    modality: Modality
    # Per-item stage timings, set only with SGLANG_EPD_STAGE_METRICS=1.
    stage: Optional[Dict[str, Any]] = None


class EmbeddingData:
    def __init__(
        self,
        req_id,
        num_parts,
        part_idx,
        grid_dim,
        modality,
        embedding=None,
        embedding_shape=None,
        error_msg=None,
        error_code=None,
        **kwargs,
    ):
        self.req_id = req_id
        self.num_parts = num_parts
        self.part_idx = part_idx
        self.grid_dim = grid_dim
        self.modality = modality
        self.embedding = embedding
        self.send_time = None
        self.dtype = embedding.dtype if embedding is not None else None
        if embedding_shape is not None:
            self.shape = embedding_shape
        else:
            self.shape = list(embedding.shape) if embedding is not None else None
        # Encoder-side mooncake MR for `embedding`. Underscored so
        # copy_without_embedding drops this process-local address.
        self._mr_ptr: Optional[int] = None
        self.error_msg = error_msg
        # Coerce to plain int: this object crosses process boundaries via
        # safe_pickle_loads, whose allowlist blocks http.HTTPStatus.
        self.error_code = int(error_code) if error_code is not None else None
        # Store additional metadata (e.g., video_timestamps for qwen3_vl)
        for key, value in kwargs.items():
            setattr(self, key, value)

    def get_grid(self):
        """Get the grid dimension of the embedding, used for image/video/audio."""
        return self.grid_dim

    def get_embedding(self):
        return self.embedding

    def __repr__(self):
        return f"EmbeddingData(req_id={self.req_id}, num_parts={self.num_parts}, part_idx={self.part_idx}) error_msg={self.error_msg}"

    def copy_without_embedding(self):
        new_data = EmbeddingData(
            req_id=self.req_id,
            num_parts=self.num_parts,
            part_idx=self.part_idx,
            grid_dim=self.grid_dim,
            modality=self.modality,
            embedding=None,
            embedding_shape=self.shape,
            error_msg=self.error_msg,
            error_code=self.error_code,
        )
        for key, value in self.__dict__.items():
            if key.startswith("_") or key == "embedding":
                continue
            setattr(new_data, key, value)
        return new_data


# Modality -> (list attr name, whether to flatten grid for that list)
_MODALITY_GRID_ATTRS = {
    Modality.IMAGE: ("img_grid_thw", False),
    Modality.VIDEO: ("video_grid_thw", False),
    Modality.AUDIO: ("audio_feature_lens", True),
}
# Per-part video metadata for EPD. Tensor attrs cat on dim=0 across parts;
# others chain as lists. video_meta_attrs_for(model_type) resolves the active
# set per instance so non-MiMo runs skip the MiMo audio fields entirely.
_GENERAL_VIDEO_META_ATTRS = (
    "video_timestamps",
    "second_per_grid_ts",
)
_GENERAL_IMAGE_META_ATTRS = ("original_image_sizes",)
# MiMo-VL audio-in-video fields; appended only when model_type is MiMo.
_MIMO_VIDEO_AUDIO_META_ATTRS = (
    "video_audio_feature_lens",
    "video_audio_segment_lens_flat",
    "video_audio_per_video_num_units",
    "video_audio_embedding",
)
_VIDEO_META_TENSOR_ATTRS = ("video_audio_feature_lens", "video_audio_embedding")


def video_meta_attrs_for(model_type: Optional[str]) -> tuple:
    """Video-meta attrs for model_type. MiMo appends its audio-in-video fields."""
    attrs = _GENERAL_VIDEO_META_ATTRS
    if model_type and "mimo" in model_type.lower():
        attrs = attrs + _MIMO_VIDEO_AUDIO_META_ATTRS
    return attrs


def _cat_grid(dims, flatten_items=False):
    """Concatenate non-None grid entries; supports tensor/ndarray/list inputs."""

    def _to_tensor(g):
        if isinstance(g, torch.Tensor):
            return g.cpu() if is_epd_accelerator(g.device) else g
        if isinstance(g, np.ndarray):
            return torch.from_numpy(g)
        return torch.as_tensor(g)

    valid = []
    for g in dims:
        if g is None:
            continue
        t = _to_tensor(g)
        if flatten_items:
            t = t.flatten()
        elif t.ndim == 0:
            # Keep cat semantics stable for scalar-like metadata.
            t = t.unsqueeze(0)
        valid.append(t)

    return torch.cat(valid, dim=0) if valid else None


class MultiModalEmbeddingData(EmbeddingData):
    def __init__(
        self,
        part_idx,
        num_parts,
        req_id,
        grid_dim,
        modality,
        embedding,
        embedding_shape,
        model_type: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(
            req_id,
            num_parts,
            part_idx,
            grid_dim,
            modality,
            embedding,
            embedding_shape,
            **kwargs,
        )
        self.video_meta_attrs = video_meta_attrs_for(model_type)
        self.img_grid_thw = [None] * num_parts
        self.video_grid_thw = [None] * num_parts
        self.audio_feature_lens = [None] * num_parts
        for attr in _GENERAL_IMAGE_META_ATTRS:
            setattr(self, attr, [None] * num_parts)
        self.modality_list = [
            modality if part_idx == i else None for i in range(num_parts)
        ]
        self.ready_list = [i == part_idx for i in range(num_parts)]
        self.embedding_list = [
            embedding if i == part_idx else None for i in range(num_parts)
        ]
        self.embedding_shape_list = [
            embedding_shape if i == part_idx else None for i in range(num_parts)
        ]
        for attr in self.video_meta_attrs:
            setattr(self, attr, [None] * num_parts)

        self._set_part_grid(part_idx, modality, self.get_grid())
        if modality == Modality.VIDEO:
            self._set_video_meta_for_part(part_idx, kwargs)
        if modality == Modality.IMAGE:
            self._set_image_meta_for_part(part_idx, kwargs)

    def _set_image_meta_for_part(self, part_idx, source):
        for attr_name in _GENERAL_IMAGE_META_ATTRS:
            val = (
                source.get(attr_name)
                if isinstance(source, dict)
                else getattr(source, attr_name, None)
            )
            if val is not None:
                getattr(self, attr_name)[part_idx] = val

    def _set_part_grid(self, part_idx, modality, grid):
        """Set the grid for one part according to modality (IMAGE/VIDEO/AUDIO)."""
        spec = _MODALITY_GRID_ATTRS.get(modality)
        if spec is None:
            raise ValueError(f"Invalid modality: {modality}")
        attr_name, flatten = spec
        value = grid.flatten() if flatten else grid
        getattr(self, attr_name)[part_idx] = value

    def _set_video_meta_for_part(self, part_idx, source):
        """Copy video_timestamps and second_per_grid_ts from source (dict or object)."""
        for attr_name in self.video_meta_attrs:
            val = (
                source.get(attr_name)
                if isinstance(source, dict)
                else getattr(source, attr_name, None)
            )
            if val is not None:
                getattr(self, attr_name)[part_idx] = val

    @classmethod
    def from_embedding_data(
        cls,
        embedding_data: EmbeddingData,
        model_type: Optional[str] = None,
    ):
        """Create MultiModalEmbeddingData from an EmbeddingData instance."""
        _validate_embedding_part(embedding_data)
        # Only forward known optional attrs (e.g. video metadata) so they land on the instance
        extra = {}
        for attr in video_meta_attrs_for(model_type):
            val = getattr(embedding_data, attr, None)
            if val is not None:
                extra[attr] = val
        for attr in _GENERAL_IMAGE_META_ATTRS:
            val = getattr(embedding_data, attr, None)
            if val is not None:
                extra[attr] = val
        if embedding_data.dtype is not None:
            extra["dtype"] = embedding_data.dtype
        mm_data = cls(
            part_idx=embedding_data.part_idx,
            num_parts=embedding_data.num_parts,
            req_id=embedding_data.req_id,
            grid_dim=embedding_data.grid_dim,
            modality=embedding_data.modality,
            embedding=embedding_data.embedding,
            embedding_shape=embedding_data.shape,
            model_type=model_type,
            **extra,
        )
        mm_data.send_time = embedding_data.send_time
        return mm_data

    def __repr__(self):
        return f"MultiModalEmbeddingData(req_id={self.req_id}, num_parts={self.num_parts}, part_idx={self.part_idx}, modality={self.modality})"

    def get_embedding(self, is_concat=False):
        if is_concat:
            groups = defaultdict(list)
            for i, e in enumerate(self.embedding_list):
                if e is not None:
                    groups[self.modality_list[i]].append(e)
            return {mod: torch.cat(tensors, dim=0) for mod, tensors in groups.items()}
        return self.embedding_list

    @property
    def ready(self):
        return sum(self.ready_list) == self.num_parts

    def get_mm_extra_meta(self):
        """Build kwargs for mm_processor.get_mm_data() from grid and optional video meta."""
        kwargs = {
            "img_grid_thw": _cat_grid(self.img_grid_thw),
            "video_grid_thw": _cat_grid(self.video_grid_thw),
            "audio_feature_lens": _cat_grid(
                self.audio_feature_lens, flatten_items=True
            ),
        }
        for attr in self.video_meta_attrs:
            lst = getattr(self, attr, None)
            if not lst:
                continue
            valid = [a for a in lst if a is not None]
            if not valid:
                continue
            if attr in _VIDEO_META_TENSOR_ATTRS:
                kwargs[attr] = torch.cat(valid, dim=0)
            else:
                kwargs[attr] = list(itertools.chain(*valid))
        for attr in _GENERAL_IMAGE_META_ATTRS:
            valid = [value for value in getattr(self, attr) if value is not None]
            if valid:
                kwargs[attr] = list(itertools.chain(*valid))
        return kwargs

    def add(self, embedding_data: EmbeddingData):
        _validate_embedding_part(embedding_data, current=self)
        pid = embedding_data.part_idx
        self.ready_list[pid] = True
        self.modality_list[pid] = embedding_data.modality
        self.embedding_list[pid] = embedding_data.get_embedding()
        self.embedding_shape_list[pid] = embedding_data.shape
        self._set_part_grid(pid, embedding_data.modality, embedding_data.get_grid())
        if embedding_data.modality == Modality.VIDEO:
            self._set_video_meta_for_part(pid, embedding_data)
        if embedding_data.modality == Modality.IMAGE:
            self._set_image_meta_for_part(pid, embedding_data)


def _validate_embedding_part(
    embedding_data: EmbeddingData,
    current: Optional[MultiModalEmbeddingData] = None,
) -> None:
    """Reject malformed part metadata before indexing aggregation buffers."""
    if not isinstance(embedding_data, EmbeddingData):
        raise ValueError(f"expected EmbeddingData, got {type(embedding_data).__name__}")
    if (
        not isinstance(embedding_data.num_parts, int)
        or isinstance(embedding_data.num_parts, bool)
        or embedding_data.num_parts <= 0
    ):
        raise ValueError("num_parts must be a positive integer")
    if (
        not isinstance(embedding_data.part_idx, int)
        or isinstance(embedding_data.part_idx, bool)
        or embedding_data.part_idx < 0
        or embedding_data.part_idx >= embedding_data.num_parts
    ):
        raise ValueError(
            f"part_idx must be in [0, {embedding_data.num_parts}), "
            f"got {embedding_data.part_idx}"
        )
    if current is None:
        return
    if current.req_id != embedding_data.req_id:
        raise ValueError(
            f"embedding req_id mismatch: expected {current.req_id}, "
            f"got {embedding_data.req_id}"
        )
    if current.num_parts != embedding_data.num_parts:
        raise ValueError(
            f"num_parts changed from {current.num_parts} to {embedding_data.num_parts}"
        )
    if current.ready_list[embedding_data.part_idx]:
        raise ValueError(f"duplicate embedding part {embedding_data.part_idx}")


def _aggregate_embedding_part(current, recv_obj, model_type):
    """Fold one received part into the aggregate (the first part creates it)."""
    if current is None:
        return MultiModalEmbeddingData.from_embedding_data(
            recv_obj, model_type=model_type
        )
    current.add(recv_obj)
    return current


class WaitingMMRequestStatus(IntEnum):
    FAIL = -1
    PENDING = 0
    SUCCESS = 1
    TIMEOUT = -2


def _select_mm_processor_prompt(recv_req, mm_processor):
    """Mirror tokenizer-side prompt selection for scheduler-side EPD rebuilds."""
    # The scheduler holds input_ids as array("q"); processors accept str or
    # list[int], not array.
    input_ids = None if recv_req.input_ids is None else list(recv_req.input_ids)
    if mm_processor.prefer_tokenized_input and input_ids is not None:
        return input_ids
    return recv_req.input_text or input_ids


def create_part_req_id(original_req_id: str, part_idx: int) -> str:
    """Create a unique part request ID by appending part index suffix."""
    return f"{original_req_id}_local_part_{part_idx}"


def extract_original_req_id(part_req_id: str) -> str:
    """Extract the original request ID from a part or DP-split request ID."""
    # Strip only terminal numeric wire suffixes, in reverse construction order.
    # An external ID may itself contain either marker.
    for marker in ("_dpitem_", "_local_part_"):
        parent, sep, index = part_req_id.rpartition(marker)
        if sep and index.isdecimal():
            part_req_id = parent
    return part_req_id


def _resolve_embedding_part_request_id(
    embedding_data: object,
    expected_req_id: Optional[str] = None,
    *,
    raw_id: bool = False,
) -> Optional[str]:
    """Validate and normalize an embedding part ID for safe routing."""
    expected = (
        f" for expected rid={expected_req_id}" if expected_req_id is not None else ""
    )
    if not isinstance(embedding_data, EmbeddingData):
        logger.warning("Dropping non-embedding data%s", expected)
        return None
    if not isinstance(embedding_data.req_id, str):
        logger.warning("Dropping embedding data with a non-string req_id%s", expected)
        return None
    original_req_id = (
        embedding_data.req_id
        if raw_id
        else extract_original_req_id(embedding_data.req_id)
    )
    if expected_req_id is not None and original_req_id != expected_req_id:
        logger.warning(
            "Dropping stale embedding data: expected rid=%s, got rid=%s "
            "(likely from ZMQ port reuse)",
            expected_req_id,
            embedding_data.req_id,
        )
        return None
    embedding_data.req_id = original_req_id
    return original_req_id


def _encoder_media_item(mm_item: dict):
    """Keep per-media options aligned while preserving the legacy URL shape."""
    item = {
        key: value
        for key, value in mm_item.items()
        if key != "modality" and value is not None
    }
    if mm_item.get("modality") == Modality.IMAGE and isinstance(item.get("url"), bytes):
        item["url"] = base64.b64encode(item["url"]).decode("ascii")
    return item["url"] if set(item) == {"url"} else item


def calculate_modality_num_parts(modalities, num_items_assigned):
    """
    Calculate total number of parts and number of parts per modality.

    Args:
        modalities: List of modalities in order
        num_items_assigned: Dictionary mapping modality to list of assignment counts per encoder

    Returns:
        Tuple of (total_num_parts, modality_num_parts_dict)
        - total_num_parts: Total number of parts across all modalities
        - modality_num_parts: Dictionary mapping modality to number of parts for that modality
    """
    total_num_parts = 0
    modality_num_parts = {}
    for modality in modalities:
        num_items_assigned_modality = num_items_assigned.get(modality)
        num_parts = sum(1 for x in num_items_assigned_modality if x != 0)
        modality_num_parts[modality] = num_parts
        total_num_parts += num_parts
    return total_num_parts, modality_num_parts


class WaitingMMRequestBase(ABC):
    """One in-flight multimodal request on a scheduler rank, waiting for
    encoder embeddings. Owns the shared machinery: the ZMQ receive loop,
    failure handling (_fail_and_release), pool-slot lifetime, and the
    TP-consistent status. Subclasses bind the transport.
    """

    _raw_embedding_ids = False

    def __init__(
        self,
        rid: str,
        recv_req: TokenizedGenerateReqInput,
        mm_processor,
        encoder_urls,
        model_type,
        host_name,
        receive_count,
        embedding_pool: Optional["EmbeddingPool"] = None,
        zmq_context=None,
        embedding_port=None,
        registration_runner: Optional[_ReceiveRegistrationRunner] = None,
    ):
        self.rid = rid
        self.recv_req = recv_req
        self.mm_processor = mm_processor
        self.encoder_urls = encoder_urls
        self.model_type = model_type
        self.host_name = host_name
        self.receive_count = receive_count
        self.num_items_assigned = recv_req.num_items_assigned
        self.zmq_context = zmq_context or zmq.Context()
        if embedding_port is None:
            self.embedding_port, self.recv_socket = get_zmq_socket_on_host(
                self.zmq_context, zmq.PULL, host=host_name
            )
        else:
            self.embedding_port = embedding_port
            self.recv_socket = None
        logger.info(f"Waiting for input {self.embedding_port = }")
        self.recv_embedding_data = None
        # ok=1 pending=0 fail=-1
        self.status = WaitingMMRequestStatus.PENDING
        self.error_msg = None
        self.error_code = None
        self.start_time = time.time()
        # Optional GPU pool bounding received embeddings (zmq_to_scheduler):
        # _try_recv_mm_data stages parts into one slot, staying PENDING while
        # the pool is full.
        self.embedding_pool = embedding_pool
        self.embeddings_buffer = None
        self._pool_slot_id: Optional[int] = None
        # Success-path finalizer handle so abort can release the slot early.
        self._mm_finalizer: Optional[weakref.finalize] = None
        self._pool_full_warned = False
        self.registration_runner = registration_runner
        self.registration_future = None
        self.registration_error = None
        self.registration_lock = threading.Lock()

    @abstractmethod
    def send_encode_request(self) -> None:
        """Kick off the transport-specific encode / receive flow."""

    def _try_recv_mm_data(self):
        if self.status != WaitingMMRequestStatus.PENDING:
            return

        with self.registration_lock:
            registration_error, self.registration_error = (
                self.registration_error,
                None,
            )
        if registration_error is not None:
            self._fail_and_release(*registration_error)
            return

        # A complete request can remain pending while the GPU pool is full.
        # Retry assembly on every scheduler tick, including shared-socket mode.
        if self.recv_embedding_data is not None and self.recv_embedding_data.ready:
            if self._assemble_mm_inputs_from_embeddings():
                self.close_recv_socket()
            return

        if self.recv_socket is None:
            return

        while self.recv_embedding_data is None or not self.recv_embedding_data.ready:
            try:
                parts = self.recv_socket.recv_multipart(flags=zmq.NOBLOCK, copy=False)
            except zmq.Again:
                # No data available yet, wait a bit and retry
                return
            except zmq.ZMQError:
                # Socket closed by another path (e.g. the RDMA receive thread
                # after an encoder error); status is already terminal.
                return
            self.consume_parts(parts)
            if self.status != WaitingMMRequestStatus.PENDING:
                return

    def consume_parts(self, parts) -> None:
        """Consume one message from either a per-request or shared ZMQ socket."""
        if self.status != WaitingMMRequestStatus.PENDING:
            return

        try:
            recv_obj: EmbeddingData = safe_pickle_loads(parts[0])
            if not self._is_valid_embedding_part(recv_obj):
                return
            if getattr(recv_obj, "error_msg", None) is not None:
                logger.warning(
                    f"Received error signal from encoder for {self.rid}: "
                    f"{recv_obj.error_msg} {recv_obj.error_code = }"
                )
                self._fail_and_release(recv_obj.error_msg, recv_obj.error_code)
                return
            # ZMQ materializes frame 1; RDMA already wrote the registered buffer.
            self._extract_embedding_from_buffer(recv_obj, parts)
            self.recv_embedding_data = _aggregate_embedding_part(
                self.recv_embedding_data, recv_obj, self.model_type
            )
        except Exception as e:
            # A malformed message must fail this request, not the scheduler loop.
            logger.exception("Failed to decode embedding message for rid=%s", self.rid)
            self._fail_and_release(f"Failed to decode embedding message: {e}")
            return

        if (
            self.recv_embedding_data.ready
            and self._assemble_mm_inputs_from_embeddings()
        ):
            self.close_recv_socket()

    def close_recv_socket(self) -> None:
        if self.recv_socket is not None:
            self.recv_socket.close()
            self.recv_socket = None

    def _fail_and_release(self, error_msg, error_code=None) -> None:
        """Terminal failure: record the error, free buffers, close the socket."""
        self.error_msg = error_msg
        self.error_code = error_code
        self.status = WaitingMMRequestStatus.FAIL
        self.release_resources()
        self.close_recv_socket()

    def _is_valid_embedding_part(self, recv_obj) -> bool:
        """Check for and drop stale or out-of-sync payloads; normalize the part req_id to the original rid."""
        return (
            _resolve_embedding_part_request_id(
                recv_obj, self.recv_req.rid, raw_id=self._raw_embedding_ids
            )
            is not None
        )

    @abstractmethod
    def _extract_embedding_from_buffer(self, recv_obj, parts) -> None:
        """Materialize ``recv_obj.embedding`` from one received part message."""

    @abstractmethod
    def _prepare_embedding_buffer(self) -> bool:
        """Make ``embeddings_buffer`` ready for assembly, or leave it None
        for the CPU-concat path. False = not ready yet, stay PENDING."""

    def _view_dtype(self):
        """dtype of the bytes in ``embeddings_buffer``."""
        return self.recv_embedding_data.dtype

    def _assemble_mm_inputs_from_embeddings(self) -> bool:
        """Assemble mm_inputs from the received embeddings and mark
        SUCCESS/FAIL. Failures are caught so they still reach the TP-wide
        status all-reduce.

        Returns True when done so the caller closes the recv socket; False
        when the buffer is not ready yet (stay PENDING, retry next tick) or
        the request can never fit the pool (already FAILed, socket closed).
        """
        try:
            if not self._prepare_embedding_buffer():
                return False
            if self.embeddings_buffer is not None:
                # Zero-copy per-modality views into the GPU buffer; slot
                # lifetime is bound to mm_inputs GC in _finish_assemble.
                recv_embedding = _view_pool_buffer_by_modality(
                    self.embeddings_buffer,
                    self.recv_embedding_data,
                    self._view_dtype(),
                )
            else:
                recv_embedding = self.recv_embedding_data.get_embedding(is_concat=True)
            self._finish_assemble(recv_embedding)
            # Releases whatever is still attached: no-op once the slot was
            # detached; RDMA's override also deregisters non-pool buffers.
            self._cleanup_gpu_buffer()
        except Exception as e:
            self._fail_assemble(e)
        return True

    def _finish_assemble(self, recv_embedding) -> None:
        """Build validated mm data, bind its pool slot, then publish it."""
        mm_inputs = self.mm_processor.get_validated_mm_data(
            _select_mm_processor_prompt(self.recv_req, self.mm_processor),
            recv_embedding,
            **self.recv_embedding_data.get_mm_extra_meta(),
        )
        attach_mm_routing_labels(
            mm_inputs.mm_items,
            self.recv_req.mm_routing_labels,
        )
        self._bind_pool_slot_to_mm_inputs(mm_inputs)
        self.recv_req.mm_inputs = mm_inputs
        self.recv_req.input_ids = array("q", mm_inputs.input_ids)
        self.status = WaitingMMRequestStatus.SUCCESS

    def _fail_assemble(self, e: Exception) -> None:
        logger.exception("Failed to assemble multimodal inputs for rid=%s", self.rid)
        self._fail_and_release(f"Failed to assemble multimodal inputs: {e}")

    def _bind_pool_slot_to_mm_inputs(self, mm_inputs) -> bool:
        """Bind pool-slot release to the lifetime of mm_inputs and its items. Returns True if bound."""
        if (
            mm_inputs is None
            or self._pool_slot_id is None
            or self.embedding_pool is None
        ):
            return False
        lease = self.embedding_pool.acquire_lease(self._pool_slot_id)
        # Keep the lease alive across MultimodalInputs.from_processor_output(),
        # Req.extend_image_inputs()/merge(), and chunked-prefill splits by attaching
        # it to both the wrapper (covers empty mm_items) and every item holding views.
        mm_inputs.__dict__["_embedding_pool_lease"] = lease
        for item in mm_inputs.mm_items:
            if hasattr(item, "set_embedding_pool_lease"):
                item.set_embedding_pool_lease(lease)
            else:
                item.__dict__["_embedding_pool_lease"] = lease
        # Non-owning finalizer handle so abort/fail/timeout can release immediately
        # without pinning `lease` past WaitingMMRequestBase handoff.
        self._mm_finalizer = lease._finalizer
        _mark_keep_device_embedding(mm_inputs)
        # Detach so _cleanup_gpu_buffer no-ops; lease finalizer now owns release.
        self._pool_slot_id = None
        self.embeddings_buffer = None
        return True

    def _cleanup_gpu_buffer(self):
        if self._pool_slot_id is not None and self.embedding_pool is not None:
            self.embedding_pool.release(self._pool_slot_id)
            self._pool_slot_id = None
        self.embeddings_buffer = None

    def release_resources(self):
        """Free pool/GPU resources on abort/fail/timeout. Idempotent."""
        registration_future, self.registration_future = (
            self.registration_future,
            None,
        )
        if registration_future is not None and not registration_future.done():
            registration_future.cancel()
        self._cleanup_gpu_buffer()
        finalizer, self._mm_finalizer = self._mm_finalizer, None
        if finalizer is not None:
            finalizer()  # at-most-once; a later GC call becomes a no-op


# For zmq_to_scheduler: embedding parts arrive as ZMQ payload frames and
# are optionally staged into the GPU EmbeddingPool.
class WaitingZmqRequest(WaitingMMRequestBase):
    def _start_registration(self, coroutine) -> None:
        if self.registration_runner is None:
            coroutine.close()
            self._fail_and_release(
                "Encoder receive registration runner is unavailable",
                int(HTTPStatus.INTERNAL_SERVER_ERROR),
            )
            return

        self.registration_future = self.registration_runner.submit(coroutine)
        self.registration_future.add_done_callback(self._on_registration_done)

    def _on_registration_done(self, future) -> None:
        if future.cancelled():
            return
        error = future.exception()
        if error is None:
            return
        logger.error(
            "Failed to register encoder receive URL for rid=%s: %s",
            self.rid,
            error,
            exc_info=error,
        )
        with self.registration_lock:
            self.registration_error = (
                f"Failed to register receive URL with encoder: {error}",
                int(HTTPStatus.BAD_GATEWAY),
            )

    def send_encode_request(self):
        async def _send_single_request(session, url, payload):
            try:
                async with session.post(url, json=payload) as response:
                    response.raise_for_status()
                    return await response.text()
            except Exception as e:
                logger.error(f"Failed to send request to {url}: {e}")
                raise

        async def send_embedding_port(req_id, receive_count, host_name, embedding_port):
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(
                    total=envs.SGLANG_ENCODER_HTTP_TIMEOUT.get()
                )
            ) as session:
                tasks = []
                logger.info(f"{self.num_items_assigned = } ")

                # Calculate part_idx_offset similar to encode() method
                modalities = list(self.num_items_assigned.keys())
                _, modality_num_parts = calculate_modality_num_parts(
                    modalities, self.num_items_assigned
                )

                part_idx_offset = 0
                for modality in modalities:
                    assigned_nums = self.num_items_assigned[modality]
                    num_parts = modality_num_parts[modality]
                    cum_idx = 0
                    for idx, assigned_num in enumerate(assigned_nums):
                        if assigned_num == 0:
                            continue
                        part_idx = part_idx_offset + cum_idx
                        part_req_id = create_part_req_id(req_id, part_idx)
                        encoder_url = self.encoder_urls[idx]
                        target_url = f"{encoder_url}/scheduler_receive_url"
                        payload = {
                            "req_id": part_req_id,
                            "receive_count": receive_count,
                            "receive_url": NetworkAddress(
                                host_name, embedding_port
                            ).to_host_port_str(),
                            "modality": modality.name,
                        }
                        logger.info(
                            f"Preparing to send to {target_url} with part_req_id={part_req_id}"
                        )
                        task = _send_single_request(session, target_url, payload)
                        tasks.append(task)
                        cum_idx += 1
                    part_idx_offset += num_parts

                if not tasks:
                    logger.info("No tasks to send.")
                    return
                logger.info(f"Concurrently sending {len(tasks)} requests...")
                results = await asyncio.gather(*tasks, return_exceptions=True)

                for i, result in enumerate(results):
                    if isinstance(result, asyncio.TimeoutError):
                        timeout_val = envs.SGLANG_ENCODER_HTTP_TIMEOUT.get()
                        logger.error(
                            f"Request {i} to encoder /scheduler_receive_url timed out "
                            f"({timeout_val}s) for req_id={req_id}"
                        )
                    elif isinstance(result, Exception):
                        logger.error(
                            f"Request {i} to encoder /scheduler_receive_url failed for "
                            f"req_id={req_id}: {result}",
                            exc_info=result,
                        )
                    else:
                        logger.debug(f"Request {i} succeeded.")
                failed = [r for r in results if isinstance(r, BaseException)]
                if failed:
                    raise failed[0]

        self._start_registration(
            send_embedding_port(
                self.recv_req.rid,
                self.receive_count,
                self.host_name,
                self.embedding_port,
            )
        )

    def _extract_embedding_from_buffer(self, recv_obj, parts) -> None:
        """ZMQ transport carries the embedding bytes as frame 1. Clone so we
        don't depend on the ZMQ buffer after the next recv."""
        buffer = parts[1].buffer if hasattr(parts[1], "buffer") else parts[1]
        recv_obj.embedding = (
            torch.frombuffer(buffer, dtype=recv_obj.dtype)
            .reshape(recv_obj.shape)
            .clone()
        )

    def _prepare_embedding_buffer(self) -> bool:
        """Stage the CPU parts into the GPU pool when one is configured;
        without a pool the CPU-concat path is used (buffer stays None)."""
        if self.embedding_pool is None:
            return True
        return self._try_stage_into_pool()

    def _try_stage_into_pool(self) -> bool:
        """Copy the received parts into one pooled GPU slot, packed in part
        order (modality-contiguous by construction, see _extract_url_data —
        _view_pool_buffer_by_modality asserts this).

        Returns True once ``self.embeddings_buffer`` views the slot; False
        when the pool is currently full (retry next tick) or the request can
        never fit (marked FAIL, socket closed).
        """
        if self.embeddings_buffer is not None:
            return True
        parts = self.recv_embedding_data.embedding_list
        total_bytes = sum(p.nbytes for p in parts if p is not None)
        if total_bytes > self.embedding_pool.size_bytes:
            error_msg = (
                f"EmbeddingPool cannot fit {total_bytes // (1024 * 1024)}MB "
                f"(pool is {self.embedding_pool.size_bytes // (1024 * 1024)}MB). "
                f"Raise SGLANG_EMBEDDING_POOL_SIZE_MB."
            )
            logger.error(f"{error_msg} rid={self.rid}")
            self._fail_and_release(error_msg)
            return False
        staged = self.embedding_pool.try_stage([p for p in parts if p is not None])
        if staged is None:
            if not self._pool_full_warned:
                logger.warning(
                    f"EmbeddingPool full; rid={self.rid} pending for "
                    f"{total_bytes // (1024 * 1024)}MB. Raise "
                    f"SGLANG_EMBEDDING_POOL_SIZE_MB if this is frequent."
                )
                self._pool_full_warned = True
            return False
        self.embeddings_buffer, self._pool_slot_id = staged
        # Drop the CPU clones now that they live in the pool.
        for i in range(len(parts)):
            parts[i] = None
        return True


class WaitingZmqRequestGrpc(WaitingZmqRequest):
    _raw_embedding_ids = True

    def send_encode_request(self):
        async def send_embedding_port(req_id, receive_count, host_name, embedding_port):
            tasks = []
            # gRPC image-only: flatten modality dict to flat list
            assigned = list(self.num_items_assigned.values())[0]
            logger.info(f"num_items_assigned={assigned}")

            for idx, assigned_num in enumerate(assigned):
                if assigned_num == 0:
                    continue
                encoder_url = self.encoder_urls[idx]
                receive_url = NetworkAddress(
                    host_name, embedding_port
                ).to_host_port_str()
                target_url = f"{encoder_url}/SchedulerReceiveUrl"
                logger.info(f"Preparing to send to {target_url}")
                tasks.append(
                    _grpc_scheduler_receive_url(
                        _grpc_target(encoder_url),
                        req_id,
                        receive_url,
                        receive_count,
                    )
                )

            if not tasks:
                logger.info("No tasks to send.")
                return
            logger.info(f"Concurrently sending {len(tasks)} requests...")
            results = await asyncio.gather(*tasks, return_exceptions=True)

            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    logger.error(f"Request {i} failed: {result}")
                else:
                    logger.debug(f"Request {i} succeeded.")
            failed = [r for r in results if isinstance(r, BaseException)]
            if failed:
                raise failed[0]

        self._start_registration(
            send_embedding_port(
                self.recv_req.rid,
                self.receive_count,
                self.host_name,
                self.embedding_port,
            )
        )


class WaitingRDMARequest(WaitingMMRequestBase):
    def __init__(
        self,
        rid,
        recv_req,
        mm_processor,
        encoder_urls,
        host_name,
        receive_count,
        zmq_context,
        embeddings_engine,
        dtype,
        *,
        device_type: str,
        gpu_id=0,
        model_type: Optional[str] = None,
        embedding_pool=None,
        embedding_port=None,
    ):
        super().__init__(
            rid=rid,
            recv_req=recv_req,
            mm_processor=mm_processor,
            encoder_urls=encoder_urls,
            model_type=model_type,
            host_name=host_name,
            receive_count=receive_count,
            embedding_pool=embedding_pool,
            zmq_context=zmq_context,
            embedding_port=embedding_port,
        )
        self.embeddings_engine = embeddings_engine
        self.dtype = dtype
        self.device_type = device_type
        self.gpu_id = gpu_id
        # The receive thread owns the buffer while _receive_running; once
        # _terminal latches, it releases the buffer itself on exit so the
        # scheduler thread never has to wait on it.
        self._buffer_lock = threading.Lock()
        self._terminal = False
        self._receive_running = False
        self._receive_error = None
        self._receive_error_lock = threading.Lock()

    def send_encode_request(self):
        # Base-class hook. The tokenizer owns /encode, so this rank only pulls
        # sizes and drives the RDMA receive.
        self._receive_running = True
        threading.Thread(target=self._run_receive_in_thread, daemon=True).start()

    def _run_receive_in_thread(self):
        try:
            asyncio.run(self._pull_meta_and_receive_embedding())
        except Exception as e:
            logger.error(f"RDMA receive failed for rid={self.rid}: {e}")
            self._record_receive_error(str(e))
        finally:
            with self._buffer_lock:
                self._receive_running = False
                if self._terminal:
                    self._release_buffer_locked()

    def _record_receive_error(self, error_msg, error_code=None) -> None:
        """Pass a worker-thread failure to the scheduler thread."""
        with self._receive_error_lock:
            self._receive_error = (error_msg, error_code)

    def _try_recv_mm_data(self):
        with self._receive_error_lock:
            receive_error, self._receive_error = self._receive_error, None
        if receive_error is not None:
            self._fail_and_release(*receive_error)
            return
        super()._try_recv_mm_data()

    async def _check_encoder_responses(self, responses, endpoint: str) -> bool:
        """Record network failures for the scheduler thread to consume."""
        error = await _extract_encoder_error(responses, endpoint, f"rid={self.rid}")
        if error is None:
            return True
        self._record_receive_error(*error)
        return False

    async def _pull_meta_and_receive_embedding(self):
        """Pull per-part sizes, allocate the landing buffer, then drive /send.

        The tokenizer owns /encode; part_idx numbering matches it because both
        derive it from the num_items_assigned frozen onto the request.
        """
        modalities = list(self.num_items_assigned.keys())
        _, modality_num_parts = calculate_modality_num_parts(
            modalities, self.num_items_assigned
        )
        encode_requests = []

        total_num_parts = sum(modality_num_parts.values())
        part_idx_offset = 0
        for modality in modalities:
            assigned_nums = self.num_items_assigned[modality]
            cum_idx = 0
            for idx, assigned_num in enumerate(assigned_nums):
                if assigned_num == 0:
                    continue
                part_idx = part_idx_offset + cum_idx
                encode_requests.append(
                    {
                        "encoder_idx": idx,
                        "part_idx": part_idx,
                        "req_id": create_part_req_id(self.recv_req.rid, part_idx),
                    }
                )
                cum_idx += 1
            part_idx_offset += modality_num_parts[modality]

        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=envs.SGLANG_ENCODER_HTTP_TIMEOUT.get())
        ) as session:
            # Phase 1: pull per-part sizes, blocking until the encode publishes.
            tasks = [
                session.post(
                    f"{self.encoder_urls[r['encoder_idx']]}/scheduler_receive_meta_data",
                    json={"req_id": r["req_id"], "part_idx": r["part_idx"]},
                )
                for r in encode_requests
            ]
            responses = await asyncio.gather(*tasks, return_exceptions=True)
            if not await self._check_encoder_responses(
                responses, "/scheduler_receive_meta_data"
            ):
                return
            response_json_list = [await r.json() for r in responses]

            # Sort by part_idx
            embedding_sizes, response_sorted, total_bytes = (
                _sort_responses_and_compute_total_bytes(
                    response_json_list, total_num_parts
                )
            )

            # Phase 2: Pre-allocate GPU landing buffer.
            # Prefer the pre-registered persistent pool when available; this avoids
            # per-request register/deregister and keeps the encoder's openSegment
            if total_bytes > 0:
                if self.embedding_pool is not None:
                    alloc_result = await asyncio.to_thread(
                        self.embedding_pool.alloc, total_bytes
                    )
                    if alloc_result is None:
                        # Oversize or alloc timeout — fatal for this request.
                        self._record_receive_error(
                            f"EmbeddingPool could not allocate "
                            f"{total_bytes // (1024 * 1024)}MB (oversize or "
                            f"timeout). Raise SGLANG_EMBEDDING_POOL_SIZE_MB."
                        )
                        return
                    pool_view, buffer_address, slot_id = alloc_result
                    with self._buffer_lock:
                        self.embeddings_buffer = pool_view
                        self._pool_slot_id = slot_id
                    logger.info(
                        f"Pool-allocated Mooncake GPU landing buffer: "
                        f"rid={self.rid}, size={total_bytes}, "
                        f"addr={buffer_address}, slot={slot_id}"
                    )
                else:
                    gpu_buffer = torch.empty(
                        total_bytes,
                        dtype=torch.uint8,
                        device=f"{self.device_type}:{self.gpu_id}",
                    )
                    self.embeddings_engine.register(
                        gpu_buffer.data_ptr(), gpu_buffer.nbytes
                    )
                    buffer_address = gpu_buffer.data_ptr()
                    with self._buffer_lock:
                        self.embeddings_buffer = gpu_buffer
                    logger.info(
                        f"Per-request registered Mooncake GPU landing buffer "
                        f"(pool disabled): rid={self.rid}, size={total_bytes}, "
                        f"addr={buffer_address}"
                    )
            else:
                self.embeddings_buffer = None
                buffer_address = 0

            # Abort/timeout may have latched _terminal; don't start RDMA into
            # a buffer that will be released when this thread exits.
            with self._buffer_lock:
                if self._terminal:
                    return

            # Phase 2 cont: POST /send. Metadata carries no routing, so the
            # shard comes from our own part map.
            encoder_idx_by_part = {
                r["part_idx"]: r["encoder_idx"] for r in encode_requests
            }
            offset = 0
            send_tasks = []
            for idx in range(total_num_parts):
                rj = response_sorted[idx]
                rj.update(
                    {
                        "prefill_host": self.host_name,
                        "embedding_port": self.embedding_port,
                        "session_id": self.embeddings_engine.session_id,
                        "buffer_address": offset + buffer_address,
                        # Frees the embedding once all of us have taken it.
                        "receive_count": self.receive_count,
                    }
                )
                send_tasks.append(
                    session.post(
                        f"{self.encoder_urls[encoder_idx_by_part[idx]]}/send",
                        json=rj,
                    )
                )
                offset += embedding_sizes[idx]

            # Phase 3: Wait for RDMA transfers to complete
            send_responses = await asyncio.gather(*send_tasks, return_exceptions=True)
            if not await self._check_encoder_responses(send_responses, "/send"):
                return
            logger.info(f"RDMA transfers completed for rid={self.rid}")

    def _extract_embedding_from_buffer(self, recv_obj, parts) -> None:
        # The embedding already landed in the pre-registered GPU buffer via
        # RDMA; the completion message carries no payload, so
        # recv_obj.embedding stays None.
        pass

    def _prepare_embedding_buffer(self) -> bool:
        # The receive thread already landed the embedding via RDMA (or left
        # the buffer None for the zero-byte case).
        return True

    def _view_dtype(self):
        # The encoder wrote its own dtype into the buffer; the model dtype is
        # only a fallback for parts that carry none.
        wire_dtype = self.recv_embedding_data.dtype
        return self.dtype if wire_dtype is None else wire_dtype

    def _cleanup_gpu_buffer(self):
        """Latch _terminal and release the GPU buffer. While the receive
        thread runs it owns the buffer (RDMA may be in flight), so release
        is deferred to its exit hook instead of blocking here. Idempotent."""
        with self._buffer_lock:
            self._terminal = True
            if not self._receive_running:
                self._release_buffer_locked()

    def _release_buffer_locked(self):
        """Caller must hold _buffer_lock."""
        if self.embeddings_buffer is None:
            return
        if self._pool_slot_id is not None:
            # Pool-backed: the backing tensor stays registered; just free the slot.
            self.embedding_pool.release(self._pool_slot_id)
            self._pool_slot_id = None
        else:
            try:
                self.embeddings_engine.deregister(self.embeddings_buffer.data_ptr())
            except Exception:
                logger.exception("Failed to deregister GPU buffer for rid=%s", self.rid)
        self.embeddings_buffer = None


_NON_BREAKER_STATUSES = (
    HTTPStatus.BAD_REQUEST,
    HTTPStatus.UNPROCESSABLE_ENTITY,
    HTTPStatus.TOO_MANY_REQUESTS,
    HTTPStatus.MISDIRECTED_REQUEST,
)


def _encoder_http_status(resp) -> int:
    if isinstance(resp, asyncio.TimeoutError):
        return int(HTTPStatus.GATEWAY_TIMEOUT)
    if isinstance(resp, Exception):
        return int(HTTPStatus.BAD_GATEWAY)
    return int(resp.status)


async def _encoder_error_message(resp, endpoint: str) -> str:
    """Error bodies are diagnostic only; never lose a known HTTP status."""
    if isinstance(resp, asyncio.TimeoutError):
        return f"Encoder {endpoint} timeout ({envs.SGLANG_ENCODER_HTTP_TIMEOUT.get()}s)"
    if isinstance(resp, Exception):
        return str(resp) or type(resp).__name__
    try:
        error = await resp.json()
        return str(error.get("message") or "Unknown error")
    except Exception:
        try:
            return await resp.text() or "Unknown error"
        except Exception:
            return "Unreadable encoder error response"


async def _extract_encoder_error(responses, endpoint, context, encode_requests=None):
    """Return the first (message, status) error, or None."""
    for i, resp in enumerate(responses):
        status = _encoder_http_status(resp)
        if status == HTTPStatus.OK:
            continue
        if encode_requests is not None:
            label = encode_requests[i].get(
                "encoder_url", f"idx={encode_requests[i].get('encoder_idx')}"
            )
            context = f"{context}, encoder={label}"
        msg = await _encoder_error_message(resp, endpoint)
        logger.error(
            "Encoder %s failed for %s (request %d, status %d): %s",
            endpoint,
            context,
            i,
            status,
            msg,
        )
        return msg, status
    return None


def _sort_responses_and_compute_total_bytes(response_json_list, total_num_parts):
    """Sort responses by part_idx and compute total embedding bytes."""
    embedding_sizes = [None] * total_num_parts
    response_sorted = [None] * total_num_parts
    for rj in response_json_list:
        idx = rj["part_idx"]
        embedding_sizes[idx] = rj["embedding_size"]
        response_sorted[idx] = rj
    total_bytes = sum(s for s in embedding_sizes if s is not None)
    return embedding_sizes, response_sorted, total_bytes


class _PoolSlotLease:
    """Refcounted ownership handle for one EmbeddingPool slot.

    Shared across the MultimodalProcessorOutput wrapper and every MultimodalDataItem
    viewing that slot. Also tracks consuming device streams via lightweight events so
    EmbeddingPool defers segment recycling until device reads finish.
    """

    def __init__(self, pool: "EmbeddingPool", slot_id: int):
        self._slot_id = slot_id
        self._device_type = pool.device_type
        self._use_events: List[Tuple[Any, Any]] = []
        self._lock = threading.Lock()
        # Pass `(_lock, _use_events)` (not `self`) so the finalizer never creates a ref cycle.
        self._finalizer = weakref.finalize(
            self, pool.release, slot_id, self._use_events, self._lock
        )

    def record_use(self, stream: Any, *, event: Any = None) -> None:
        """Record a completion event on the device stream reading this slot's views."""
        if stream is None and event is None:
            return
        with self._lock:
            if not self._finalizer.alive:
                return
            if event is None:
                device_mod = torch.get_device_module(self._device_type)
                event = device_mod.Event()
                event.record(stream)
            stream_key = getattr(stream, "cuda_stream", None)
            if stream_key is None:
                stream_key = getattr(stream, "stream_id", None)
            if stream_key is not None:
                for idx, (key, _) in enumerate(self._use_events):
                    if key == stream_key:
                        self._use_events[idx] = (stream_key, event)
                        return
            self._use_events.append((stream_key, event))

    def release_now(self) -> None:
        """Release the underlying slot immediately (at-most-once)."""
        self._finalizer()


class EmbeddingPool:
    """Persistent GPU buffer pool for received multimodal embeddings.

    Allocator: first-fit on a free-segment list with 256-byte alignment.
    `alloc()` blocks on a Condition when the pool is full and resumes once
    a peer `release()`s a slot; `try_alloc()` is the non-blocking variant
    for callers that re-poll (the zmq_to_scheduler tick). Each successful
    alloc returns a slot_id that must be passed back to release() when the
    consumer is done with the buffer. With `engine` set (mooncake), the
    buffer is registered once so encoder RDMA writes land in pool slots.
    """

    _ALIGN = 256
    _PENDING_POLL_INTERVAL_S = 0.002

    def __init__(self, *, device_type: str, gpu_id: int, size_bytes: int, engine=None):
        self.device_type = device_type
        self.gpu_id = gpu_id
        self.size_bytes = size_bytes
        self.buffer = torch.empty(
            size_bytes, dtype=torch.uint8, device=f"{device_type}:{gpu_id}"
        )
        self.base = self.buffer.data_ptr()
        self.engine = engine
        if engine is not None:
            engine.register(self.base, self.buffer.nbytes)
        self._segments_free: List[Tuple[int, int]] = [(0, size_bytes)]
        self._inflight: Dict[int, Tuple[int, int]] = {}
        self._pending_free: List[Tuple[List[Any], int, int]] = []
        self._next_slot_id = 0
        self._total_inflight = 0
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        logger.info(
            f"EmbeddingPool allocated: gpu={gpu_id}, "
            f"size={size_bytes // (1024 * 1024)}MB, base=0x{self.base:x}, "
            f"rdma_registered={engine is not None}"
        )

    def try_alloc(self, nbytes: int) -> Optional[Tuple[torch.Tensor, int, int]]:
        """Non-blocking alloc: ``(tensor_view, gpu_addr, slot_id)``, or
        ``None`` when the pool is currently full (oversize requests also get
        ``None`` — callers detect those via ``size_bytes``)."""
        aligned = (nbytes + self._ALIGN - 1) & ~(self._ALIGN - 1)
        with self._lock:
            return self._try_alloc_locked(nbytes, aligned)

    def try_stage(
        self, parts: List[torch.Tensor]
    ) -> Optional[Tuple[torch.Tensor, int]]:
        """Copy CPU part tensors into one slot, packed in list order.

        Returns ``(slot_view, slot_id)``, or ``None`` when the pool is
        currently full. Seam for future async staging (copy streams).
        """
        alloc_result = self.try_alloc(sum(p.nbytes for p in parts))
        if alloc_result is None:
            return None
        slot_view, _, slot_id = alloc_result
        offset = 0
        for part in parts:
            nbytes = part.nbytes
            slot_view[offset : offset + nbytes].copy_(part.flatten().view(torch.uint8))
            offset += nbytes
        return slot_view, slot_id

    def acquire_lease(self, slot_id: int) -> _PoolSlotLease:
        """Create a refcounted lease that releases ``slot_id`` once all holders drop it."""
        return _PoolSlotLease(self, slot_id)

    def release_on_gc(self, obj, slot_id: int) -> weakref.finalize:
        """Release ``slot_id`` when ``obj`` is GC'd; the returned finalizer
        can be called early to release now (at-most-once either way)."""
        return weakref.finalize(obj, self.release, slot_id)

    def alloc(
        self, nbytes: int, timeout: float = 60.0
    ) -> Optional[Tuple[torch.Tensor, int, int]]:
        """Allocate `nbytes` from the pool.

        Returns ``(tensor_view, gpu_addr, slot_id)`` on success, or ``None``
        when (a) the request is bigger than the pool itself or (b) the wait
        for a free slot exceeds ``timeout`` seconds.

        When the pool is full of in-flight slots, this call blocks the
        calling thread on a Condition until a peer ``release()`` opens
        enough contiguous space.

        NOTE: no ordering guarantee — notify_all + lock race means
        large requests can starve behind small ones, plus thundering-herd.
        """
        if nbytes > self.size_bytes:
            logger.error(
                f"EmbeddingPool: requested {nbytes // (1024 * 1024)}MB "
                f"exceeds pool capacity {self.size_bytes // (1024 * 1024)}MB. "
                f"Raise SGLANG_EMBEDDING_POOL_SIZE_MB."
            )
            return None
        aligned = (nbytes + self._ALIGN - 1) & ~(self._ALIGN - 1)
        deadline = time.monotonic() + timeout
        warned = False
        waited_for_pending = False
        with self._cond:
            while True:
                slot = self._try_alloc_locked(nbytes, aligned)
                if slot is not None:
                    return slot
                if not warned and (not self._pending_free or waited_for_pending):
                    inflight_mb = self._total_inflight // (1024 * 1024)
                    cap_mb = self.size_bytes // (1024 * 1024)
                    logger.warning(
                        f"EmbeddingPool full: "
                        f"{inflight_mb}/{cap_mb}MB in-flight across "
                        f"{len(self._inflight)} requests; queueing a "
                        f"{nbytes // (1024 * 1024)}MB request. Raise "
                        f"SGLANG_EMBEDDING_POOL_SIZE_MB if this is frequent."
                    )
                    warned = True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.error(
                        f"EmbeddingPool alloc timed out after "
                        f"{timeout}s waiting for {nbytes // (1024 * 1024)}MB."
                    )
                    return None
                if self._pending_free:
                    waited_for_pending = True
                    wait_timeout = min(remaining, self._PENDING_POLL_INTERVAL_S)
                else:
                    wait_timeout = remaining
                self._cond.wait(timeout=wait_timeout)

    def _is_event_complete(self, event: Any) -> bool:
        """Query an event safely across threads without corrupting pool state on device error."""
        if self.device_type != "cpu":
            device_mod = torch.get_device_module(self.device_type)
            event_cls = getattr(device_mod, "Event", None)
            if event_cls is not None and isinstance(event, event_cls):
                with device_mod.device(self.gpu_id):
                    return bool(event.query())
        return bool(event.query())

    def _reclaim_pending_locked(self) -> bool:
        """Reclaim deferred segments whose recorded GPU stream events have completed."""
        if not self._pending_free:
            return False
        reclaimed = False
        still_pending: List[Tuple[List[Any], int, int]] = []
        for idx, (events, off, aligned) in enumerate(self._pending_free):
            try:
                unfinished = [ev for ev in events if not self._is_event_complete(ev)]
            except Exception:
                # Preserve remaining segments in _pending_free rather than dropping or leaking them.
                still_pending.extend(self._pending_free[idx:])
                self._pending_free = still_pending
                raise
            if not unfinished:
                self._coalesce_free_locked(off, aligned)
                reclaimed = True
            else:
                still_pending.append((unfinished, off, aligned))
        self._pending_free = still_pending
        return reclaimed

    def _try_alloc_locked(
        self, nbytes: int, aligned: int
    ) -> Optional[Tuple[torch.Tensor, int, int]]:
        self._reclaim_pending_locked()
        for i, (off, length) in enumerate(self._segments_free):
            if length >= aligned:
                if length == aligned:
                    self._segments_free.pop(i)
                else:
                    self._segments_free[i] = (off + aligned, length - aligned)
                slot_id = self._next_slot_id
                self._next_slot_id += 1
                self._inflight[slot_id] = (off, aligned)
                self._total_inflight += aligned
                view = self.buffer[off : off + nbytes]
                return view, self.base + off, slot_id
        return None

    def release(
        self,
        slot_id: int,
        use_events: Optional[List[Tuple[Any, Any]]] = None,
        events_lock: Optional[threading.Lock] = None,
    ) -> None:
        """Return a previously-allocated slot to the free list (or defer until
        recorded GPU events complete) and wake any blocked alloc() waiters."""
        if use_events is not None:
            if events_lock is not None:
                with events_lock:
                    snapshot = list(use_events)
            else:
                snapshot = list(use_events)
        else:
            snapshot = []
        with self._cond:
            seg = self._inflight.pop(slot_id, None)
            if seg is None:
                return
            off, aligned = seg
            self._total_inflight -= aligned
            events = [ev for _, ev in snapshot if ev is not None]
            if events:
                self._pending_free.append((events, off, aligned))
            else:
                self._coalesce_free_locked(off, aligned)
            try:
                self._reclaim_pending_locked()
            finally:
                self._cond.notify_all()

    def _coalesce_free_locked(self, off: int, length: int) -> None:
        self._segments_free.append((off, length))
        self._segments_free.sort()
        merged: List[Tuple[int, int]] = []
        for s_off, s_len in self._segments_free:
            if merged and merged[-1][0] + merged[-1][1] == s_off:
                p_off, p_len = merged[-1]
                merged[-1] = (p_off, p_len + s_len)
            else:
                merged.append((s_off, s_len))
        self._segments_free = merged


def _iter_part_ranges(embedding_data, dtype):
    """Yield ``(part_idx, shape, byte_start, byte_end)`` for each non-None
    part, packed in part order — the buffer layout shared by the encoder's
    RDMA writes and EmbeddingPool.try_stage."""
    elem_size = torch.tensor([], dtype=dtype).element_size()
    offset = 0
    for i in range(embedding_data.num_parts):
        shape = embedding_data.embedding_shape_list[i]
        if shape is None:
            continue
        nbytes = shape[0] * shape[1] * elem_size
        yield i, shape, offset, offset + nbytes
        offset += nbytes


def _view_pool_buffer_by_modality(raw_buffer, embedding_data, dtype):
    """Zero-copy view of raw_buffer as {modality: [total_tokens, hidden]}.

    Parts of the same modality are contiguous in raw_buffer (the encoder
    writes them modality-outer), so each modality is one reshape of the byte
    range — no per-part split, no torch.cat copy.

    Caller must keep raw_buffer's storage alive while the returned views are
    in use. The pool path binds slot release to mm_inputs GC via finalize.
    """
    # mod -> [byte_start, byte_end, total_tokens, hidden]
    mod_info: Dict[Modality, List[int]] = {}
    for i, shape, start, end in _iter_part_ranges(embedding_data, dtype):
        mod = embedding_data.modality_list[i]
        info = mod_info.get(mod)
        if info is None:
            mod_info[mod] = [start, end, shape[0], shape[1]]
        else:
            assert info[3] == shape[1], (
                f"hidden_dim mismatch in modality {mod}: {info[3]} vs {shape[1]}"
            )
            assert info[1] == start, f"non-contiguous parts in modality {mod}"
            info[1] = end
            info[2] += shape[0]
    return {
        mod: raw_buffer[s:e].view(dtype).reshape(tokens, hidden)
        for mod, (s, e, tokens, hidden) in mod_info.items()
    }


class MMReceiverBase(ABC):
    _raw_embedding_ids = False

    def __init__(
        self,
        server_args: ServerArgs,
        dtype: Optional[torch.dtype] = None,
        hf_config: Optional[PretrainedConfig] = None,
        scheduler: Optional["Scheduler"] = None,
        encode_urls: Optional[List[str]] = None,
        bootstrap_server: Optional["EncoderBootstrapServer"] = None,
    ):
        self.context = zmq.asyncio.Context(20)
        # Scheduler-side receive is polled synchronously. Keep one regular ZMQ
        # context alive for the process instead of creating a temporary context
        # whose destruction also closes its per-request socket.
        self.scheduler_context = zmq.Context()
        self.encoder_transfer_backend = get_disagg().encoder_transfer_backend
        # When ``encode_urls`` is shared with an :class:`EncoderBootstrapServer`
        # (tokenizer manager process), it grows / shrinks in place as encoders
        # register or unregister; the receiver always sees the current set.
        # When None (e.g. in a scheduler subprocess that has no in-process
        # bootstrap), fall back to a snapshot of the static --encoder-urls.
        self.encode_urls: List[str] = (
            encode_urls
            if encode_urls is not None
            else [u.rstrip("/") for u in get_disagg().encoder_urls]
        )
        self.bootstrap_server = bootstrap_server
        # Persistent tokenizer-side ZMQ PULL channel (lazily started on the
        # running event loop when zmq_to_tokenizer demand encoding runs).
        self._tokenizer_recv_port: Optional[int] = None
        self._tokenizer_recv_socket = None
        self._tokenizer_recv_task: Optional[asyncio.Task] = None
        self._active_parts: Dict[str, asyncio.Future] = {}
        self._dropped_stale_embeddings: int = 0
        self._http_session: Optional[aiohttp.ClientSession] = None
        self.recv_timeout = envs.SGLANG_ENCODER_RECV_TIMEOUT.get()
        self.host = get_local_ip_auto(get_serving().host)
        # A scheduler-side receiver works across its TP group; the tokenizer
        # side has no placement.
        parallel = get_parallel()
        self.tp_rank = parallel.tp_rank if scheduler is not None else None
        self.tp_size = parallel.tp_size
        self.tp_group = parallel.tp_group if scheduler is not None else None
        self.hostname = get_local_ip_auto()
        self.waiting_list: List[WaitingMMRequestBase] = []
        self.waiting_by_rid: Dict[str, WaitingMMRequestBase] = {}
        self.registration_runner = None
        self.scheduler_embedding_port = None
        self.scheduler_recv_socket = None
        if (
            self.encoder_transfer_backend == "zmq_to_scheduler"
            and scheduler is not None
        ):
            self.registration_runner = _ReceiveRegistrationRunner(
                f"encoder-receive-registration-{self.tp_rank}"
            )
            (
                self.scheduler_embedding_port,
                self.scheduler_recv_socket,
            ) = get_zmq_socket_on_host(
                self.scheduler_context, zmq.PULL, host=self.hostname
            )
            logger.info(
                "Scheduler TP rank %s reuses ZMQ embedding port %s",
                self.tp_rank,
                self.scheduler_embedding_port,
            )
        self.scheduler = scheduler
        self.device_type = torch.device(get_device().device).type
        self.gpu_id = get_device().gpu_id if scheduler is not None else 0
        self.embedding_pool = None

        self.model_type = (
            getattr(hf_config, "model_type", "").lower()
            if hf_config is not None
            else None
        )
        if self.encoder_transfer_backend == "mooncake":
            self.dtype = dtype
            self.embeddings_engine = get_mooncake_transfer_engine()
            if self.embeddings_engine is None:
                from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
                    init_mooncake_transfer_engine,
                )

                self.embeddings_engine = init_mooncake_transfer_engine(
                    hostname=self.host,
                    ib_device=(
                        get_disagg().disaggregation_ib_device
                        or get_exec().moe.mooncake_ib_device
                    ),
                )
            pool_mb = envs.SGLANG_EMBEDDING_POOL_SIZE_MB.get()
            if pool_mb and pool_mb > 0 and scheduler is not None:
                try:
                    self.embedding_pool = EmbeddingPool(
                        device_type=self.device_type,
                        gpu_id=self.gpu_id,
                        size_bytes=pool_mb * 1024 * 1024,
                        engine=self.embeddings_engine,
                    )
                except Exception:
                    logger.exception(
                        "Failed to allocate EmbeddingPool, "
                        "falling back to per-request register"
                    )
                    self.embedding_pool = None
            if hf_config is not None:
                self._init_mm_processor(server_args, hf_config)
        elif self.encoder_transfer_backend == "zmq_to_scheduler":
            # Unlike mooncake, do NOT apply the default pool size: explicitly
            # set SGLANG_EMBEDDING_POOL_SIZE_MB=<MB> to bound received
            # embeddings on GPU; unset/0 keeps the unpooled CPU receive.
            if envs.SGLANG_EMBEDDING_POOL_SIZE_MB.is_set() and scheduler is not None:
                pool_mb = envs.SGLANG_EMBEDDING_POOL_SIZE_MB.get()
                if pool_mb and pool_mb > 0:
                    try:
                        self.embedding_pool = EmbeddingPool(
                            device_type=self.device_type,
                            gpu_id=self.gpu_id,
                            size_bytes=pool_mb * 1024 * 1024,
                        )
                    except Exception:
                        logger.exception(
                            "Failed to allocate EmbeddingPool, "
                            "falling back to unpooled receive"
                        )
                        self.embedding_pool = None
            if hf_config is not None:
                self._init_mm_processor(
                    server_args,
                    hf_config,
                    model_config=(
                        getattr(self.scheduler, "model_config", None)
                        if self.scheduler is not None
                        else None
                    ),
                )

    def _init_mm_processor(
        self,
        server_args: "ServerArgs",
        hf_config: "PretrainedConfig",
        model_config=None,
    ):
        """Load processor and initialize mm_processor, shared by all backends."""
        transport_mode = determine_tensor_transport_mode()
        import_processors("sglang.srt.multimodal.processors")
        register_token_space_models()

        extra_kwargs = {}
        if get_serving().tokenizer_backend is not None:
            extra_kwargs["tokenizer_backend"] = get_serving().tokenizer_backend

        _processor = get_processor(
            get_serving().tokenizer_path,
            tokenizer_mode=get_serving().tokenizer_mode,
            trust_remote_code=get_model().trust_remote_code,
            revision=get_model().revision,
            image_processor_backend=get_mm().image_processor_backend,
            **extra_kwargs,
        )

        enable_adaptive_dispatch_to_encoder = (
            get_disagg().enable_adaptive_dispatch_to_encoder
        )
        mm_processor_kwargs = {}
        if model_config is not None:
            mm_processor_kwargs["model_config"] = model_config
        self.mm_processor = get_mm_processor(
            hf_config,
            server_args,
            _processor,
            transport_mode,
            skip_mm_pool=not enable_adaptive_dispatch_to_encoder,
            **mm_processor_kwargs,
        )

    @abstractmethod
    def process_waiting_requests(self, recv_reqs):
        pass

    def abort_waiting_requests(self, recv_req) -> None:
        """Mark matching waiting requests FAIL and free their resources; the
        next process_waiting_requests tick reports the abort through the
        existing FAIL channel. AbortReq is broadcast, so every TP rank does
        this and the status all-reduce stays consistent."""
        for waiting_req in self.waiting_list:
            if not recv_req.matches(waiting_req.rid):
                continue
            if waiting_req.status in (
                WaitingMMRequestStatus.PENDING,
                WaitingMMRequestStatus.SUCCESS,
            ):
                waiting_req._fail_and_release("Aborted by user", error_code=400)
                waiting_req.release_resources()
                logger.info(f"Abort waiting mm request. rid={waiting_req.rid}")

    async def recv_mm_data(
        self, request_obj, mm_processor, prompt, need_wait_for_mm_inputs=True
    ):
        req_id = None
        recv_socket = None
        encode_task = None
        recv_task = None
        send_time = time.monotonic()

        def _status_int(raw_code) -> Optional[int]:
            if raw_code is None:
                return None
            try:
                return int(raw_code)
            except (TypeError, ValueError):
                return None

        def _encode_error_status() -> Optional[int]:
            if encode_task is None or not encode_task.done():
                return None
            if encode_task.cancelled() or encode_task.exception() is not None:
                return None
            return _status_int(getattr(encode_task.result(), "error_code", None))

        def _encode_failed_url() -> Optional[str]:
            if encode_task is None or not encode_task.done():
                return None
            if encode_task.cancelled() or encode_task.exception() is not None:
                return None
            url = getattr(encode_task.result(), "failed_url", None)
            return str(url).rstrip("/") if url else None

        try:
            if not need_wait_for_mm_inputs:
                return None
            overall_deadline = send_time + float(
                getattr(self, "recv_timeout", 60.0) or 60.0
            )
            excluded_urls: set[str] = set()
            mm_data = None
            allocated_router_url = None
            encode_urls: List[str] = []
            attempt_state: Dict[str, Any]

            def _record_local_outcome(url: str, outcome: str) -> None:
                if not url:
                    return
                bootstrap = getattr(self, "bootstrap_server", None)
                if outcome == "success":
                    if bootstrap is not None and hasattr(
                        bootstrap, "record_request_success"
                    ):
                        bootstrap.record_request_success(url)
                    elif hasattr(self, "_record_local_url_success"):
                        self._record_local_url_success(url)
                else:
                    if bootstrap is not None and hasattr(
                        bootstrap, "record_request_failure"
                    ):
                        bootstrap.record_request_failure(url)
                    elif hasattr(self, "_record_local_url_failure"):
                        self._record_local_url_failure(url)

            def _collect_failure_observations() -> (
                List[Tuple[Optional[str], Optional[int]]]
            ):
                if attempt_state["local_validation_error"]:
                    return []
                observations: List[Tuple[Optional[str], Optional[int]]] = []
                part_urls: Dict[int, str] = attempt_state["part_urls"]
                dispatched_urls: List[str] = attempt_state["dispatched_urls"]
                http_statuses = attempt_state["http_statuses"]
                for part_idx, status in http_statuses.items():
                    if status != HTTPStatus.OK:
                        observations.append((part_urls.get(part_idx), status))
                zmq_error = attempt_state["zmq_error"]
                if zmq_error is not None:
                    z_part_idx, z_raw_code = zmq_error
                    z_url: Optional[str] = None
                    if z_part_idx is not None and z_part_idx in part_urls:
                        z_url = part_urls[z_part_idx]
                    elif len(dispatched_urls) == 1:
                        z_url = dispatched_urls[0]
                    elif allocated_router_url is not None:
                        z_url = allocated_router_url
                    elif len(encode_urls) == 1:
                        z_url = encode_urls[0].rstrip("/")
                    observations.append((z_url, _status_int(z_raw_code)))
                if not http_statuses and encode_task is not None and encode_task.done():
                    if not encode_task.cancelled():
                        if encode_task.exception() is not None:
                            if allocated_router_url is not None:
                                observations.append((allocated_router_url, None))
                            elif len(dispatched_urls) == 1:
                                observations.append((dispatched_urls[0], None))
                            elif len(encode_urls) == 1:
                                observations.append((encode_urls[0].rstrip("/"), None))
                        elif encode_task.result() is not None:
                            enc_url = _encode_failed_url()
                            if enc_url is None:
                                if len(dispatched_urls) == 1:
                                    enc_url = dispatched_urls[0]
                                elif allocated_router_url is not None:
                                    enc_url = allocated_router_url
                                elif len(encode_urls) == 1:
                                    enc_url = encode_urls[0].rstrip("/")
                            observations.append((enc_url, _encode_error_status()))
                return observations

            def _find_421_url(
                observations: List[Tuple[Optional[str], Optional[int]]]
            ) -> Optional[str]:
                for url, code in observations:
                    if code != int(HTTPStatus.MISDIRECTED_REQUEST):
                        continue
                    candidate = (
                        url
                        or allocated_router_url
                        or (
                            attempt_state["dispatched_urls"][0]
                            if len(attempt_state["dispatched_urls"]) == 1
                            else (
                                encode_urls[0].rstrip("/")
                                if len(encode_urls) == 1
                                else None
                            )
                        )
                    )
                    if candidate is not None:
                        norm_candidate = candidate.rstrip("/")
                        if norm_candidate not in excluded_urls:
                            return norm_candidate
                return None

            def _report_attempt_outcome(
                outcome: str,
                *,
                timed_out: bool = False,
            ) -> Optional[str]:
                """Settle this attempt once and return a possible 421 retry target."""
                nonlocal outcome_reported
                if outcome_reported:
                    return None
                outcome_reported = True
                if outcome == "success":
                    if allocated_router_url is not None:
                        self._fire_and_forget_router_outcome(
                            allocated_router_url, "success"
                        )
                        return None
                    dispatched = list(attempt_state["dispatched_urls"])
                    if not dispatched and len(encode_urls) == 1:
                        dispatched = [encode_urls[0].rstrip("/")]
                    for url in dispatched:
                        _record_local_outcome(url, "success")
                    return None

                if attempt_state["local_validation_error"]:
                    return None
                observations = _collect_failure_observations()
                retry_url = _find_421_url(observations)
                breaker_obs = [
                    (url, code)
                    for url, code in observations
                    if code not in _NON_BREAKER_STATUSES
                ]
                if not observations:
                    if allocated_router_url is not None:
                        breaker_obs = [
                            (
                                allocated_router_url,
                                int(HTTPStatus.GATEWAY_TIMEOUT) if timed_out else None,
                            )
                        ]
                    elif timed_out and attempt_state["part_urls"]:
                        missing_urls = list(
                            dict.fromkeys(
                                url
                                for part_idx, url in attempt_state["part_urls"].items()
                                if part_idx not in attempt_state["received_parts"]
                            )
                        )
                        if len(missing_urls) == 1:
                            breaker_obs = [
                                (missing_urls[0], int(HTTPStatus.GATEWAY_TIMEOUT))
                            ]
                        elif len(attempt_state["dispatched_urls"]) == 1:
                            breaker_obs = [
                                (
                                    attempt_state["dispatched_urls"][0],
                                    int(HTTPStatus.GATEWAY_TIMEOUT),
                                )
                            ]
                    elif len(attempt_state["dispatched_urls"]) == 1:
                        breaker_obs = [(attempt_state["dispatched_urls"][0], None)]
                    elif len(encode_urls) == 1:
                        breaker_obs = [(encode_urls[0].rstrip("/"), None)]
                if not breaker_obs:
                    return retry_url
                if allocated_router_url is not None:
                    self._fire_and_forget_router_outcome(
                        allocated_router_url, "failure"
                    )
                    return retry_url
                urls_to_penalize = list(
                    dict.fromkeys(url for url, _code in breaker_obs if url)
                )
                for url in urls_to_penalize:
                    _record_local_outcome(url, "failure")
                return retry_url

            async def _cleanup_attempt_resources() -> None:
                nonlocal encode_task, recv_task, recv_socket
                tasks = [task for task in (encode_task, recv_task) if task is not None]
                encode_task = None
                recv_task = None
                for task in tasks:
                    if not task.done():
                        task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
                if recv_socket is not None:
                    recv_socket.close(linger=0)
                    recv_socket = None

            while True:
                req_id = None
                allocated_router_url = None
                outcome_reported = False
                router_explicit_empty = False
                allocation = None
                encode_urls = []
                attempt_state = {
                    "part_urls": {},
                    "dispatched_urls": [],
                    "http_statuses": {},
                    "mismatch": asyncio.get_running_loop().create_future(),
                    "zmq_error": None,
                    "received_parts": set(),
                    "local_validation_error": False,
                }
                remaining_timeout = overall_deadline - time.monotonic()
                if remaining_timeout <= 0.0:
                    raise asyncio.TimeoutError()
                if (
                    getattr(self, "router_url", None)
                    and hasattr(self, "_try_acquire_router_slot")
                    and hasattr(self, "_router_allocate")
                    and hasattr(self, "_remember_router_url")
                    and hasattr(self, "_fire_and_forget_router_outcome")
                ):
                    req_id = uuid.uuid4().hex
                    if mm_data is None:
                        mm_data = self._extract_url_data(request_obj)
                    use_router, is_probe = self._try_acquire_router_slot()
                    if use_router:
                        allocation = await self._router_allocate(
                            req_id,
                            max(1, len(mm_data)),
                            remaining_timeout,
                            tuple(sorted(excluded_urls)),
                            is_probe=is_probe,
                        )
                        if allocation is not None and allocation.get("encoder_url"):
                            allocated_router_url = allocation["encoder_url"].rstrip("/")
                            if allocated_router_url not in excluded_urls:
                                self._remember_router_url(allocated_router_url)
                                encode_urls = [allocated_router_url]
                            else:
                                allocated_router_url = None
                        elif allocation is not None:
                            router_explicit_empty = True

                if not encode_urls:
                    has_local_pool = (
                        getattr(self, "bootstrap_server", None) is not None
                        or bool(getattr(self, "encode_urls", None))
                    )
                    if router_explicit_empty and not has_local_pool:
                        known = getattr(self, "_router_known_urls", None)
                        if (
                            allocation is not None
                            and int(allocation.get("healthy_count") or 0) == 0
                            and isinstance(known, list)
                        ):
                            known.clear()
                        encode_urls = []
                    elif hasattr(self, "_list_healthy_urls"):
                        encode_urls = [
                            u
                            for u in self._list_healthy_urls()
                            if u.rstrip("/") not in excluded_urls
                        ]
                    else:
                        # ``self.encode_urls`` is shared by reference with the bootstrap
                        # server (when running) so it always reflects the current set.
                        # Snapshot once for the duration of this request to avoid races
                        # against concurrent register / unregister.
                        bootstrap = getattr(self, "bootstrap_server", None)
                        raw_urls = (
                            bootstrap.list_urls()
                            if bootstrap is not None and hasattr(bootstrap, "list_urls")
                            else list(self.encode_urls)
                        )
                        encode_urls = [
                            u for u in raw_urls if u.rstrip("/") not in excluded_urls
                        ]

                if len(encode_urls) == 0:
                    return None
                if req_id is None:
                    req_id = uuid.uuid4().hex
                embedding_port, recv_socket = get_zmq_socket_on_host(
                    self.context, zmq.PULL, host=self.host
                )
                if mm_data is None:
                    mm_data = self._extract_url_data(request_obj)
                modalities = [m.get("modality") for m in mm_data]
                logger.info(
                    f"[{req_id}] Sending encode request to E, "
                    f"modalities={modalities}, num_items={len(mm_data)}"
                )
                attempt_send_time = time.monotonic()
                remaining_timeout = overall_deadline - attempt_send_time
                if remaining_timeout <= 0.0:
                    raise asyncio.TimeoutError()
                # Bind per-attempt state across BOTH encode_task and recv_task so
                # part_idx -> encoder_url attribution and actually-dispatched URLs
                # are visible regardless of HTTP vs ZMQ completion order.
                attempt_ctx_token = _LEGACY_ATTEMPT_STATE.set(attempt_state)
                try:
                    encode_task = asyncio.create_task(
                        self.encode(
                            req_id,
                            mm_data,
                            embedding_port,
                            "encode",
                            encode_urls=encode_urls,
                        )
                    )
                    # Parts stream onto the socket while other parts are still
                    # encoding, so receive concurrently with the dispatch; the dispatch
                    # result only matters for failing fast when nothing will arrive.
                    recv_task = asyncio.create_task(
                        self._recv_mm_data(req_id, recv_socket, mm_processor, prompt)
                    )
                finally:
                    _LEGACY_ATTEMPT_STATE.reset(attempt_ctx_token)
                done, _ = await asyncio.wait(
                    {encode_task, recv_task, attempt_state["mismatch"]},
                    timeout=remaining_timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if attempt_state["mismatch"] in done or (
                    encode_task in done
                    and recv_task not in done
                    and (
                        encode_task.exception() is not None
                        or encode_task.result() is not None
                    )
                ):
                    logger.warning(
                        f"[{req_id}] Encoder dispatch failed; skipping embedding wait"
                    )
                    result = None
                else:
                    remaining_after_wait = overall_deadline - time.monotonic()
                    if remaining_after_wait <= 0.0 and not recv_task.done():
                        raise asyncio.TimeoutError()
                    result = await asyncio.wait_for(
                        recv_task,
                        timeout=max(0.0, remaining_after_wait),
                    )
                # Settle this attempt once, regardless of whether HTTP or ZMQ
                # finished first. A 421 must not hide a sibling encoder's 5xx.
                if result is not None:
                    _report_attempt_outcome("success")
                else:
                    retry_url = _report_attempt_outcome("failure")
                    if (
                        retry_url is not None
                        and overall_deadline - time.monotonic() > 0.05
                    ):
                        excluded_urls.add(retry_url)
                        logger.warning(
                            "[%s] Encoder %s rejected transfer backend (421); "
                            "retrying another healthy encoder",
                            req_id,
                            retry_url,
                        )
                        await _cleanup_attempt_resources()
                        continue
                if result is not None:
                    logger.info(
                        "[%s] Received embedding from E in %.3fs",
                        req_id,
                        time.monotonic() - send_time,
                    )
                return result
        except asyncio.TimeoutError:
            _report_attempt_outcome("failure", timed_out=True)
            elapsed = time.monotonic() - send_time
            logger.warning(f"[{req_id}] Embedding recv timeout after {elapsed:.3f}s")
            return None
        finally:
            tasks = [task for task in (encode_task, recv_task) if task is not None]
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            if recv_socket is not None:
                recv_socket.close(linger=0)

    async def _recv_mm_data(self, req_id, recv_socket, mm_processor, prompt):
        """zmq_to_tokenizer receive: embedding parts arrive as 2-frame ZMQ
        messages on the tokenizer's PULL socket. (mooncake/zmq_to_scheduler lands on scheduler ranks via
        WaitingMMRequest.)"""
        if req_id is None:
            return None

        recv_embedding_data: MultiModalEmbeddingData = None

        try:
            while recv_embedding_data is None or not recv_embedding_data.ready:
                parts = await recv_socket.recv_multipart(copy=False)
                if not parts:
                    continue
                recv_obj: EmbeddingData = safe_pickle_loads(parts[0])
                if (
                    _resolve_embedding_part_request_id(
                        recv_obj, req_id, raw_id=self._raw_embedding_ids
                    )
                    is None
                ):
                    continue
                if getattr(recv_obj, "error_msg", None) is not None:
                    err_code = getattr(recv_obj, "error_code", None)
                    part_idx = getattr(recv_obj, "part_idx", None)
                    attempt_state = _LEGACY_ATTEMPT_STATE.get()
                    if attempt_state is not None:
                        attempt_state["zmq_error"] = (
                            int(part_idx) if part_idx is not None else None,
                            err_code,
                        )
                    logger.warning(
                        f"Encoder error for req_id={req_id}: {recv_obj.error_msg} "
                        f"error_code={err_code}"
                    )
                    return None
                logger.debug("recv_obj=%s", recv_obj)
                if len(parts) < 2:
                    logger.error(
                        "zmq_to_tokenizer expected 2-part message, got %d parts",
                        len(parts),
                    )
                    return None
                buffer = parts[1].buffer if hasattr(parts[1], "buffer") else parts[1]
                # Clone so we don't depend on ZMQ buffer after next recv.
                recv_obj.embedding = (
                    torch.frombuffer(buffer, dtype=recv_obj.dtype)
                    .reshape(recv_obj.shape)
                    .clone()
                )
                recv_embedding_data = _aggregate_embedding_part(
                    recv_embedding_data, recv_obj, self.model_type
                )
                part_idx = getattr(recv_obj, "part_idx", None)
                attempt_state = _LEGACY_ATTEMPT_STATE.get()
                if attempt_state is not None and part_idx is not None:
                    attempt_state["received_parts"].add(int(part_idx))

            try:
                recv_embedding = recv_embedding_data.get_embedding(is_concat=True)
                return mm_processor.get_validated_mm_data(
                    prompt,
                    recv_embedding,
                    **recv_embedding_data.get_mm_extra_meta(),
                )
            except Exception:
                attempt_state = _LEGACY_ATTEMPT_STATE.get()
                if attempt_state is not None:
                    attempt_state["local_validation_error"] = True
                    attempt_state["zmq_error"] = (None, int(HTTPStatus.BAD_REQUEST))
                logger.exception(
                    "Local multimodal validation failed after receiving embeddings for req_id=%s",
                    req_id,
                )
                return None
        except Exception:
            logger.exception(
                "Failed to receive encoder embeddings for req_id=%s", req_id
            )
            return None
        finally:
            recv_socket.close()

    def send_encode_request(
        self, obj, time_stats_json=None, on_dispatch_error=None
    ) -> Optional[threading.Event]:
        mm_data = self._extract_url_data(obj)
        if obj.rid is None:
            obj.rid = uuid.uuid4().hex

        # ``self.encode_urls`` is the shared list maintained by the bootstrap
        # server (and pre-populated with --encoder-urls); take a snapshot for
        # the duration of this dispatch.
        bootstrap = getattr(self, "bootstrap_server", None)
        encode_urls = (
            bootstrap.list_urls()
            if bootstrap is not None and hasattr(bootstrap, "list_urls")
            else list(self.encode_urls)
        )

        if mm_data and encode_urls:
            logger.info(
                f"Dispatching {len(mm_data)} mm items to {len(encode_urls)} "
                f"encoder(s) {encode_urls} for request {obj.rid}"
            )
            obj.need_wait_for_mm_inputs = True

            num_items_assigned = self._assign_items_by_modality(
                mm_data, len(encode_urls)
            )
            obj.num_items_assigned = num_items_assigned
            # Freeze the encoder URL snapshot onto obj so the scheduler
            # subprocess uses the same list when indexing encoder_idx.
            obj.encoder_urls = encode_urls
            scheduler_dispatch_ready = threading.Event()

            encode_thread = threading.Thread(
                target=self._run_encode_in_thread,
                args=(
                    obj.rid,
                    mm_data,
                    "encode",
                    num_items_assigned,
                    encode_urls,
                    time_stats_json,
                    scheduler_dispatch_ready,
                    on_dispatch_error,
                ),
                daemon=True,
            )
            encode_thread.start()
            return scheduler_dispatch_ready
        else:
            # No encoder URLs available (bootstrap may not have any registered yet);
            # reset the flag so the scheduler does not wait for embeddings that will
            # never arrive.  A warning is emitted so the user can diagnose why
            # disaggregation is not happening for this request.
            if mm_data:
                logger.warning(
                    f"No encoder URLs available for request {obj.rid}; "
                    "processing without encoder disaggregation."
                )
            obj.need_wait_for_mm_inputs = False
            return None

    def _sync_fail_info_across_tp(self, waiting_req: WaitingMMRequestBase) -> None:
        """Share encoder error fields across TP ranks before abort.

        The encoder sends ZMQ error signals to each TP rank's receive socket,
        but they can arrive at different times. ``all_reduce`` on status makes
        every rank enter FAIL together while only some ranks have populated
        ``error_msg`` / ``error_code``. attn_tp_rank 0 streams the abort to the
        client, so merge the best-known payload from all ranks first.
        """
        if self.tp_size <= 1 or self.tp_group is None:
            return

        gathered = self.tp_group.all_gather_object(
            (waiting_req.error_msg, waiting_req.error_code)
        )
        best_msg = waiting_req.error_msg
        best_code = waiting_req.error_code
        for msg, code in gathered:
            if msg is not None:
                best_msg = msg
            if code is not None:
                best_code = code
        waiting_req.error_msg = best_msg
        waiting_req.error_code = best_code

    # For zmq_to_scheduler
    def _drain_scheduler_embeddings(self):
        if self.scheduler_recv_socket is None:
            return

        while True:
            try:
                parts = self.scheduler_recv_socket.recv_multipart(
                    flags=zmq.NOBLOCK, copy=False
                )
            except zmq.Again:
                return

            try:
                recv_obj: EmbeddingData = safe_pickle_loads(parts[0])
            except Exception as error:
                logger.warning(
                    "Dropping malformed embedding data from the shared "
                    "scheduler socket: %s",
                    error,
                )
                continue
            rid = _resolve_embedding_part_request_id(
                recv_obj, raw_id=self._raw_embedding_ids
            )
            if rid is None:
                continue
            waiting_req = self.waiting_by_rid.get(rid)
            if waiting_req is None:
                logger.warning(
                    "Dropping embedding data for inactive request %s", recv_obj.req_id
                )
                continue
            waiting_req.consume_parts(parts)

    def _process_waiting_requests(self, recv_reqs, waiting_cls, **extra_kwargs):
        new_recv_reqs = []
        abort_reqs = []
        for recv_req in recv_reqs:
            if isinstance(recv_req, EncoderDispatchErrorReq):
                waiting_req = self.waiting_by_rid.get(recv_req.rid)
                if waiting_req is None:
                    logger.debug(
                        "Ignoring encoder dispatch error for inactive request %s",
                        recv_req.rid,
                    )
                else:
                    waiting_req._fail_and_release(
                        recv_req.error_msg, recv_req.error_code
                    )
                continue

            if isinstance(recv_req, AbortReq):
                self.abort_waiting_requests(recv_req)
                new_recv_reqs.append(recv_req)
                continue

            if (
                isinstance(recv_req, TokenizedGenerateReqInput)
                and recv_req.need_wait_for_mm_inputs is True
            ):
                # Use the URL snapshot frozen by the tokenizer when it
                # computed num_items_assigned -- the encoder_idx values in
                # that assignment must index into this exact list.  Falling
                # back to ``self.encode_urls`` would only matter if the
                # tokenizer never set encoder_urls (legacy / static path).
                encode_urls = recv_req.encoder_urls or list(self.encode_urls)

                waiting_req = None
                local_error = None
                try:
                    waiting_req = waiting_cls(
                        rid=recv_req.rid,
                        recv_req=recv_req,
                        mm_processor=self.mm_processor,
                        encoder_urls=encode_urls,
                        model_type=self.model_type,
                        host_name=self.hostname,
                        receive_count=self.tp_size,
                        zmq_context=(
                            None
                            if self.scheduler_recv_socket is not None
                            else self.scheduler_context
                        ),
                        embedding_port=self.scheduler_embedding_port,
                        **extra_kwargs,
                    )
                    self.waiting_by_rid[waiting_req.rid] = waiting_req
                    waiting_req.send_encode_request()
                except Exception as error:
                    local_error = f"{type(error).__name__}: {error}"
                    logger.exception(
                        "Failed to start multimodal receive for rid=%s", recv_req.rid
                    )

                # The status all-reduce below requires every TP rank to append
                # exactly the same requests. Agree on startup before appending.
                rank_errors = (
                    [local_error]
                    if self.tp_size <= 1
                    else self.tp_group.all_gather_object(local_error)
                )
                failed_ranks = [
                    rank for rank, error in enumerate(rank_errors) if error is not None
                ]
                if failed_ranks:
                    details = "; ".join(
                        f"rank {rank}: {rank_errors[rank]}" for rank in failed_ranks
                    )
                    error_msg = f"Failed to start multimodal receive ({details})"
                    logger.error(error_msg)
                    if waiting_req is not None:
                        try:
                            waiting_req.release_resources()
                        except Exception:
                            logger.exception(
                                "Failed to release multimodal receive resources "
                                "for rid=%s",
                                waiting_req.rid,
                            )
                        try:
                            waiting_req.close_recv_socket()
                        except Exception:
                            logger.exception(
                                "Failed to close multimodal receive socket for rid=%s",
                                waiting_req.rid,
                            )
                        self.waiting_by_rid.pop(waiting_req.rid, None)
                    abort_reqs.append(
                        (
                            self.create_req(recv_req),
                            error_msg,
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                        )
                    )
                    continue

                self.waiting_list.append(waiting_req)
            else:
                new_recv_reqs.append(recv_req)

        if len(self.waiting_list) == 0:
            return new_recv_reqs, abort_reqs

        self._drain_scheduler_embeddings()
        current_time = time.time()
        local_status = []
        for waiting_req in self.waiting_list:
            # Per-request sockets receive here; shared-socket requests use this
            # tick to retry pool staging after _drain_scheduler_embeddings().
            waiting_req._try_recv_mm_data()
            if (
                waiting_req.status == WaitingMMRequestStatus.PENDING
                and current_time - waiting_req.start_time > self.recv_timeout
            ):
                waiting_req.status = WaitingMMRequestStatus.TIMEOUT
                waiting_req.release_resources()
                waiting_req.close_recv_socket()
            local_status.append(waiting_req.status)

        local_status = torch.tensor(local_status, device="cpu", dtype=torch.int32)

        torch.distributed.all_reduce(
            local_status,
            op=torch.distributed.ReduceOp.MIN,
            group=self.tp_group.cpu_group,
        )

        new_waiting = []
        for i, waiting_req in enumerate(self.waiting_list):
            status_value = local_status[i].item()
            if status_value == WaitingMMRequestStatus.SUCCESS:
                # Ownership has transferred to the scheduler; revoke early release on waiting_req.
                if hasattr(waiting_req, "_mm_finalizer"):
                    waiting_req._mm_finalizer = None
                new_recv_reqs.append(waiting_req.recv_req)
            elif status_value == WaitingMMRequestStatus.FAIL:
                self._sync_fail_info_across_tp(waiting_req)
                logger.error(
                    f"Waiting request {waiting_req.rid} failed: {waiting_req.error_msg} {waiting_req.error_code = }"
                )
                # A peer's FAIL can force-abort this locally PENDING/SUCCESS
                # rank, so release any buffer/slot it still holds.
                waiting_req.release_resources()
                abort_reqs.append(
                    (
                        self.create_req(waiting_req.recv_req),
                        waiting_req.error_msg,
                        waiting_req.error_code,
                    )
                )
            elif status_value == WaitingMMRequestStatus.TIMEOUT:
                logger.error(
                    f"Timed out waiting for image embeddings for request {waiting_req.rid}"
                )
                waiting_req.release_resources()
                abort_reqs.append(
                    (
                        self.create_req(waiting_req.recv_req),
                        f"Timeout waiting for image embedding after {self.recv_timeout}s",
                        HTTPStatus.REQUEST_TIMEOUT,
                    )
                )
            else:  # status_value == WaitingMMRequestStatus.PENDING
                new_waiting.append(waiting_req)
                continue
            waiting_req.close_recv_socket()
            self.waiting_by_rid.pop(waiting_req.rid, None)

        self.waiting_list = new_waiting
        return new_recv_reqs, abort_reqs

    def _run_encode_in_thread(
        self,
        req_id,
        mm_data,
        endpoint_encode,
        num_items_assigned,
        encode_urls=None,
        time_stats_json=None,
        scheduler_dispatch_ready=None,
        on_dispatch_error=None,
    ):
        # ``embedding_port`` is always None on this path: zmq_to_scheduler /
        # mooncake ranks register their receive ports with the encoder later
        # via /scheduler_receive_url, so the dispatch itself carries no port.
        try:
            dispatch_error = asyncio.run(
                self.encode(
                    req_id=req_id,
                    mm_data=mm_data,
                    embedding_port=None,
                    endpoint_encode=endpoint_encode,
                    num_items_assigned=num_items_assigned,
                    encode_urls=encode_urls,
                    time_stats_json=time_stats_json,
                )
            )
        except Exception as e:
            logger.error(f"Encode failed for request {req_id}: {e}", exc_info=True)
            dispatch_error = EncoderDispatchErrorReq(
                rid=req_id,
                error_msg=str(e),
                error_code=int(HTTPStatus.BAD_GATEWAY),
            )

        if dispatch_error is not None and on_dispatch_error is not None:
            scheduler_dispatch_ready.wait()
            on_dispatch_error(dispatch_error)

    def create_req(self, recv_req: TokenizedGenerateReqInput):
        from sglang.srt.managers.req import Req

        req = Req(
            recv_req.rid,
            recv_req.input_text,
            recv_req.input_ids if recv_req.input_ids is not None else array("q"),
            recv_req.sampling_params,
            return_logprob=recv_req.return_logprob,
            top_logprobs_num=recv_req.top_logprobs_num,
            token_ids_logprob=recv_req.token_ids_logprob,
            stream=recv_req.stream,
            lora_id=recv_req.lora_id,
            input_embeds=recv_req.input_embeds,
            custom_logit_processor=recv_req.custom_logit_processor,
            require_reasoning=recv_req.require_reasoning,
            return_hidden_states=recv_req.return_hidden_states,
            return_routed_experts=recv_req.return_routed_experts,
            routed_experts_start_len=recv_req.routed_experts_start_len,
            eos_token_ids=self.scheduler.model_config.hf_eos_token_id,
            bootstrap_host=recv_req.bootstrap_host,
            bootstrap_port=recv_req.bootstrap_port,
            bootstrap_room=recv_req.bootstrap_room,
            disagg_mode=self.scheduler.disaggregation_mode,
            routed_dp_rank=recv_req.routed_dp_rank,
            disagg_prefill_dp_rank=recv_req.disagg_prefill_dp_rank,
            vocab_size=self.scheduler.model_config.token_id_vocab_size,
            priority=recv_req.priority,
            metrics_collector=(
                self.scheduler.metrics_collector
                if self.scheduler.metrics_reporter.enable_metrics
                else None
            ),
            extra_key=recv_req.extra_key,
            cache_salt=recv_req.cache_salt,
            http_worker_ipc=recv_req.http_worker_ipc,
            dllm_config=self.scheduler.dllm_config,
        )
        req.tokenizer = self.scheduler.tokenizer
        return req

    def _assign_items_by_modality(
        self, mm_data, encoder_num, random_shuffle=True
    ) -> Dict:
        """
        Assign multimodal items across encoders by modality with cross-modality load balancing.

        Args:
            mm_data: List of multimodal data items, each with a "modality" key
            encoder_num: Number of encoders
            random_shuffle: Whether to shuffle the encoder indices

        Returns:
            Dictionary mapping modality to list of assignment counts per encoder
            Format: {modality: [count_for_encoder_0, count_for_encoder_1, ...]}
        """
        encode_idx = list(range(encoder_num))
        if random_shuffle:
            random.shuffle(encode_idx)
        # Get unique modalities with order preserved
        modalities = list(dict.fromkeys(mm_item.get("modality") for mm_item in mm_data))
        # Use OrderedDict to explicitly maintain modality order
        num_items_assigned = OrderedDict()
        current_offset = 0

        for modality in modalities:
            mm_data_modality = [
                mm_item for mm_item in mm_data if mm_item.get("modality") == modality
            ]
            num_items = len(mm_data_modality)
            if num_items == 0:
                continue

            base = num_items // len(encode_idx)
            remainder = num_items % len(encode_idx)
            # Rotate assignments based on current_offset to balance load across modalities
            assignments = [0] * len(encode_idx)
            for i in range(len(encode_idx)):
                # keep shuffle order when assigning items to encoders
                pos_in_shuffled = (current_offset + i) % len(encode_idx)
                actual_encoder_idx = encode_idx[pos_in_shuffled]
                assignments[actual_encoder_idx] = base + (1 if i < remainder else 0)
            num_items_assigned[modality] = assignments
            current_offset = (current_offset + remainder) % len(encode_idx)

        return num_items_assigned

    def _extract_url_data(self, request_obj: GenerateReqInput) -> List[Dict]:
        def flatten_mm_items(items):
            if not isinstance(items, list):
                return [items]

            flat = []
            for item in items:
                if isinstance(item, (list, tuple)):
                    flat.extend(flatten_mm_items(list(item)))
                else:
                    flat.append(item)
            return flat

        def to_raw_url(mm_item):
            if isinstance(mm_item, (ImageData, VideoData)):
                return mm_item.url
            if isinstance(mm_item, dict):
                # tolerate {"url": ...} shaped payloads
                return mm_item.get("url", mm_item)
            return mm_item

        mm_data = []
        image_hashes = request_obj.mm_content_hashes
        image_index = 0
        for mm_items, modality in [
            (request_obj.image_data, Modality.IMAGE),
            (request_obj.video_data, Modality.VIDEO),
            (request_obj.audio_data, Modality.AUDIO),
        ]:
            if mm_items:
                mm_items = flatten_mm_items(mm_items)
                for mm_item in mm_items:
                    if mm_item is None:
                        continue
                    raw_url = to_raw_url(mm_item)
                    if raw_url is None:
                        continue
                    entry = {
                        "url": raw_url,
                        "modality": modality,
                    }
                    entry.update(
                        media_preprocess_kwargs(mm_item, defaults={"detail": "auto"})
                    )
                    if modality == Modality.IMAGE:
                        inline_hash = (
                            mm_item.content_hash
                            if isinstance(mm_item, ImageData)
                            else (
                                mm_item.get("content_hash")
                                if isinstance(mm_item, dict)
                                else None
                            )
                        )
                        explicit_hash = (
                            image_hashes[image_index]
                            if image_hashes is not None
                            and image_index < len(image_hashes)
                            else None
                        )
                        entry["content_hash"] = explicit_hash or inline_hash
                        image_index += 1
                    mm_data.append(entry)
        if image_hashes is not None and image_index != len(image_hashes):
            raise ValueError(
                f"mm_content_hashes has {len(image_hashes)} entries for "
                f"{image_index} images"
            )
        return mm_data


class MMReceiverHTTP(MMReceiverBase):
    _closing = False

    @cached_property
    def _dispatch_workers(self) -> set[asyncio.Task]:
        return set()

    @cached_property
    def _release_bg_tasks(self) -> set[asyncio.Task]:
        return set()

    def __init__(
        self,
        server_args: ServerArgs,
        dtype: Optional[torch.dtype] = None,
        hf_config: Optional[PretrainedConfig] = None,
        scheduler: Optional["Scheduler"] = None,
        encode_urls: Optional[List[str]] = None,
        bootstrap_server: Optional["EncoderBootstrapServer"] = None,
    ):
        super().__init__(
            server_args,
            dtype=dtype,
            hf_config=hf_config,
            scheduler=scheduler,
            encode_urls=encode_urls,
            bootstrap_server=bootstrap_server,
        )
        router_url = get_disagg().encoder_router_url
        # Control-plane encoder router (--encoder-router-url); None dials
        # encode_urls directly. While the router breaker is open
        # (_router_open_until in the future) items use encode_urls as well.
        self.router_url: Optional[str] = router_url.rstrip("/") if router_url else None
        self._router_failures = 0
        self._router_open_until = 0.0
        self._router_breaker_open = False
        self._router_probe_inflight = False
        # Local circuit-breaker + lazy /health revival for static fallback URLs
        # when bootstrap_server is None (e.g. --encoder-router-url mode), plus
        # last-known healthy URLs discovered via the router.
        self._local_fail_timestamps: Dict[str, deque] = {}
        self._local_evicted_urls: Dict[str, float] = {}
        self._local_revival_task: Optional[asyncio.Task] = None
        self._router_known_urls: List[str] = []

    def _ensure_tokenizer_recv_loop(self) -> int:
        """Bind a persistent ZMQ PULL socket on the tokenizer and start its router."""
        if not hasattr(self, "_active_parts"):
            self._active_parts = {}
        if not hasattr(self, "_dropped_stale_embeddings"):
            self._dropped_stale_embeddings = 0
        if getattr(self, "_tokenizer_recv_socket", None) is None:
            if getattr(self, "context", None) is None:
                self.context = zmq.asyncio.Context.instance()
            port, sock = get_zmq_socket_on_host(
                self.context, zmq.PULL, host=self.host
            )
            self._tokenizer_recv_port = port
            self._tokenizer_recv_socket = sock
            logger.info(
                "EPD tokenizer receiver bound persistent ZMQ PULL port %s on %s",
                port,
                self.host,
            )
        task = getattr(self, "_tokenizer_recv_task", None)
        if task is None or task.done():
            self._tokenizer_recv_task = asyncio.create_task(
                self._tokenizer_recv_loop()
            )
        return self._tokenizer_recv_port

    def _list_healthy_urls(self) -> List[str]:
        """Thread-safe snapshot of currently active encoder URLs."""
        bootstrap = getattr(self, "bootstrap_server", None)
        if bootstrap is not None and hasattr(bootstrap, "list_urls"):
            return [u.rstrip("/") for u in bootstrap.list_urls()]
        evicted = getattr(self, "_local_evicted_urls", None) or {}
        raw_urls = list(self.encode_urls) if self.encode_urls else list(
            getattr(self, "_router_known_urls", ())
        )
        return [
            norm
            for norm in dict.fromkeys(u.rstrip("/") for u in raw_urls)
            if norm not in evicted
        ]

    def _remember_router_url(self, url: str) -> None:
        norm = url.rstrip("/")
        known = getattr(self, "_router_known_urls", None)
        if known is None:
            known = []
            self._router_known_urls = known
        if norm in known:
            known.remove(norm)
        known.append(norm)
        max_known = 256
        if len(known) > max_known:
            del known[: len(known) - max_known]

    def _record_local_url_success(self, url: str) -> None:
        norm = url.rstrip("/")
        fail_ts = getattr(self, "_local_fail_timestamps", None)
        if fail_ts is not None:
            fail_ts.pop(norm, None)
        evicted = getattr(self, "_local_evicted_urls", None)
        if evicted is not None:
            evicted.pop(norm, None)

    def _record_local_url_failure(
        self, url: str, *, now: Optional[float] = None
    ) -> bool:
        """Sliding-window local breaker for static fallback when bootstrap_server is None."""
        interval = float(envs.SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_INTERVAL.get())
        if interval <= 0:
            return False
        norm = url.rstrip("/")
        fail_ts = getattr(self, "_local_fail_timestamps", None)
        if fail_ts is None:
            fail_ts = {}
            self._local_fail_timestamps = fail_ts
        evicted = getattr(self, "_local_evicted_urls", None)
        if evicted is None:
            evicted = {}
            self._local_evicted_urls = evicted
        if norm in evicted:
            return False
        threshold = max(1, int(envs.SGLANG_ENCODER_FAIL_EVICT_THRESHOLD.get()))
        window_s = max(0.0, float(envs.SGLANG_ENCODER_FAIL_EVICT_WINDOW_S.get()))
        ts = time.monotonic() if now is None else float(now)
        dq = fail_ts.setdefault(norm, deque())
        cutoff = ts - window_s
        while dq and dq[0] < cutoff:
            dq.popleft()
        dq.append(ts)
        if len(dq) < threshold:
            return False
        fail_ts.pop(norm, None)
        evicted[norm] = ts
        logger.warning(
            "Local static-fallback breaker evicted encoder %s after %d failures "
            "within %.1fs (will revive via /health)",
            norm,
            threshold,
            window_s,
        )
        self._ensure_local_revival_loop()
        return True

    def _ensure_local_revival_loop(self) -> None:
        task = getattr(self, "_local_revival_task", None)
        if task is not None and not task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._local_revival_task = loop.create_task(self._local_revival_loop())

    async def _local_revival_loop(self) -> None:
        """Probe locally-evicted static fallback encoders until all revive."""
        while True:
            evicted = getattr(self, "_local_evicted_urls", None)
            if not evicted:
                return
            interval = float(envs.SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_INTERVAL.get())
            if interval <= 0:
                return
            await asyncio.sleep(interval)
            urls = list(evicted.keys())
            if not urls:
                return
            timeout_s = float(envs.SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_TIMEOUT.get())
            session = self._get_http_session()
            timeout = aiohttp.ClientTimeout(total=timeout_s)

            async def _probe_one(u: str) -> bool:
                try:
                    async with session.get(f"{u}/health", timeout=timeout) as resp:
                        return resp.status == 200
                except Exception:
                    return False

            results = await asyncio.gather(
                *(_probe_one(u) for u in urls), return_exceptions=True
            )
            for u, ok in zip(urls, results):
                if ok is True:
                    evicted.pop(u, None)
                    fail_ts = getattr(self, "_local_fail_timestamps", None)
                    if fail_ts is not None:
                        fail_ts.pop(u, None)
                    logger.info(
                        "Local static-fallback breaker revived encoder %s via /health",
                        u,
                    )

    async def _tokenizer_recv_loop(self) -> None:
        """Route incoming 2-frame ZMQ embeddings by exact part_req_id."""
        sock = self._tokenizer_recv_socket
        while True:
            try:
                parts = await sock.recv_multipart(copy=False)
            except asyncio.CancelledError:
                raise
            except zmq.ZMQError as exc:
                if exc.errno in (errno.EINTR, errno.EAGAIN, zmq.EAGAIN):
                    continue
                logger.warning("EPD tokenizer ZMQ recv stopped fatally: %s", exc)
                err = EncoderItemError(
                    f"Tokenizer ZMQ receiver socket failed: {exc}",
                    int(HTTPStatus.BAD_GATEWAY),
                    is_local_transport_error=True,
                )
                for fut in list(self._active_parts.values()):
                    if not fut.done():
                        fut.set_exception(err)
                self._active_parts.clear()
                if getattr(self, "_tokenizer_recv_socket", None) is sock:
                    try:
                        sock.close(linger=0)
                    except Exception:
                        pass
                    self._tokenizer_recv_socket = None
                    self._tokenizer_recv_port = None
                return
            except Exception:
                logger.exception("EPD tokenizer ZMQ recv error")
                continue

            if not parts:
                continue
            try:
                recv_obj: EmbeddingData = safe_pickle_loads(parts[0])
            except Exception as exc:
                logger.warning("Dropping malformed tokenizer embedding frame: %s", exc)
                continue
            if not isinstance(recv_obj, EmbeddingData):
                continue

            fut = self._active_parts.get(recv_obj.req_id)
            if fut is None or fut.done():
                self._dropped_stale_embeddings += 1
                logger.debug(
                    "Dropping stale/late encoder embedding req_id=%s", recv_obj.req_id
                )
                continue

            if getattr(recv_obj, "error_msg", None) is not None:
                code = int(
                    getattr(recv_obj, "error_code", None)
                    or HTTPStatus.INTERNAL_SERVER_ERROR
                )
                fut.set_exception(EncoderItemError(recv_obj.error_msg, code))
                continue

            if len(parts) < 2:
                fut.set_exception(
                    EncoderItemError(
                        f"zmq_to_tokenizer expected 2 frames, got {len(parts)}",
                        int(HTTPStatus.BAD_GATEWAY),
                    )
                )
                continue

            try:
                materialize_start = time.perf_counter()
                buffer = parts[1].buffer if hasattr(parts[1], "buffer") else parts[1]
                # zmq.Frame.buffer is a writable memoryview whose refcount keeps
                # the libzmq zmq_msg_t alive independently of the socket. Avoid a
                # full CPU memcpy on the tokenizer event loop unless the backing
                # buffer is read-only (e.g. plain bytes in tests).
                embedding = torch.frombuffer(buffer, dtype=recv_obj.dtype).reshape(
                    recv_obj.shape
                )
                if isinstance(buffer, bytes) or getattr(buffer, "readonly", False):
                    embedding = embedding.clone()
                recv_obj.embedding = embedding
                recv_obj._epd_materialize_s = time.perf_counter() - materialize_start
            except Exception as exc:
                fut.set_exception(
                    EncoderItemError(
                        f"Failed to materialize embedding tensor for {recv_obj.req_id}: {exc}",
                        int(HTTPStatus.BAD_GATEWAY),
                    )
                )
                continue

            fut.set_result(recv_obj)

    async def close_tokenizer_receiver(self) -> None:
        self._closing = True
        workers = tuple(self._dispatch_workers)
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        # Cancellation schedules /release. Keep the session alive for those posts.
        if self._release_bg_tasks:
            _, pending = await asyncio.wait(self._release_bg_tasks, timeout=1.0)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        task = getattr(self, "_tokenizer_recv_task", None)
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._tokenizer_recv_task = None
        sock = getattr(self, "_tokenizer_recv_socket", None)
        if sock is not None:
            sock.close(linger=0)
            self._tokenizer_recv_socket = None
        self._tokenizer_recv_port = None
        for fut in list(getattr(self, "_active_parts", {}).values()):
            if not fut.done():
                fut.cancel()
        if hasattr(self, "_active_parts"):
            self._active_parts.clear()
        revival_task = getattr(self, "_local_revival_task", None)
        if revival_task is not None and not revival_task.done():
            revival_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await revival_task
        self._local_revival_task = None
        session = getattr(self, "_http_session", None)
        if session is not None and not session.closed:
            await session.close()
        self._http_session = None

    def _get_http_session(self) -> aiohttp.ClientSession:
        session = getattr(self, "_http_session", None)
        if session is None or session.closed:
            connector = aiohttp.TCPConnector(limit=0)
            session = aiohttp.ClientSession(connector=connector)
            self._http_session = session
        return session

    def _build_encode_bin_body(
        self,
        part_req_id: str,
        spec: EncodeItemSpec,
        embedding_port: int,
        *,
        timeout_s: Optional[float] = None,
        media_proc_cfg_hash: Optional[str] = None,
        time_stats_json: Optional[str] = None,
    ) -> bytes:
        item_meta: Dict[str, Any] = {}
        if spec.content_hash is not None:
            item_meta["content_hash"] = spec.content_hash
        if spec.expected_grid_thw is not None:
            item_meta["expected_grid_thw"] = [int(v) for v in spec.expected_grid_thw]
        if spec.original_size is not None:
            item_meta["original_size"] = [int(v) for v in spec.original_size]
        if spec.preprocess_kwargs:
            item_meta.update(spec.preprocess_kwargs)
        if spec.video_chunks is not None:
            item_meta["video_chunks"] = spec.video_chunks

        patch_count = spec.patch_count
        if patch_count is None and spec.expected_grid_thw is not None:
            t, h, w = spec.expected_grid_thw
            patch_count = int(t) * int(h) * int(w)

        header: Dict[str, Any] = {
            "req_id": part_req_id,
            "modality": spec.modality.name,
            "num_parts": 1,
            "part_idx": 0,
            "prefill_host": self.host,
            "embedding_port": embedding_port,
            "items": [item_meta],
        }
        if patch_count is not None:
            header["patch_count"] = int(patch_count)
        if timeout_s is not None:
            header["timeout_s"] = float(timeout_s)
        if media_proc_cfg_hash is not None:
            header["media_proc_cfg_hash"] = media_proc_cfg_hash
        if time_stats_json is not None:
            header["time_stats_json"] = time_stats_json
        return pack_encode_bin(header, [spec.payload])

    async def _post_encode_bin_once(
        self,
        session: aiohttp.ClientSession,
        url: str,
        body: bytes,
        part_req_id: str,
        timeout_s: float,
    ) -> Optional[Dict[str, Any]]:
        """POST one item; returns E's stage record when stage metrics are on."""
        client_timeout = aiohttp.ClientTimeout(total=timeout_s)
        try:
            async with session.post(
                f"{url}/encode_bin",
                data=body,
                headers={"Content-Type": ENCODE_BIN_CONTENT_TYPE},
                timeout=client_timeout,
            ) as resp:
                if resp.status == HTTPStatus.OK:
                    payload = await resp.read()
                    if stage_metrics.enabled() and payload:
                        try:
                            parsed = json.loads(payload)
                        except ValueError:
                            return None
                        if isinstance(parsed, dict):
                            return parsed.get("epd_stage")
                    return None
                if resp.status == HTTPStatus.TOO_MANY_REQUESTS or (
                    resp.status == HTTPStatus.SERVICE_UNAVAILABLE
                    and resp.headers.get(OVERLOAD_HEADER) == "1"
                ):
                    raise EncoderIngressFull(f"Encoder {url} is overloaded")
                # Diagnostics must not turn a known rejection into a timeout.
                msg = resp.reason or "Encoder rejected request"
                if resp.content.is_eof():
                    msg = await _encoder_error_message(resp, "/encode_bin")
                raise EncoderItemError(
                    f"Encoder {url} /encode_bin failed ({resp.status}): {msg}",
                    int(resp.status),
                )
        except EncoderItemError:
            raise
        except asyncio.TimeoutError as exc:
            raise EncoderItemError(
                f"Encoder {url} /encode_bin timed out after {timeout_s:.2f}s for {part_req_id}",
                int(HTTPStatus.GATEWAY_TIMEOUT),
            ) from exc
        except aiohttp.ClientError as exc:
            raise EncoderItemError(
                f"Encoder {url} /encode_bin connection error: {exc}",
                int(HTTPStatus.BAD_GATEWAY),
            ) from exc

    async def _dispatch_and_wait_item(
        self,
        url: str,
        part_req_id: str,
        spec: EncodeItemSpec,
        embedding_port: int,
        timeout_s: float,
        *,
        media_proc_cfg_hash: Optional[str] = None,
        time_stats_json: Optional[str] = None,
    ) -> EncodedItemResult:
        loop = asyncio.get_running_loop()
        recv_fut: asyncio.Future = loop.create_future()
        body = self._build_encode_bin_body(
            part_req_id,
            spec,
            embedding_port,
            timeout_s=timeout_s,
            media_proc_cfg_hash=media_proc_cfg_hash,
            time_stats_json=time_stats_json,
        )
        session = self._get_http_session()
        track = stage_metrics.enabled()
        post_start = time.perf_counter()
        arrival: List[float] = []
        if track:
            recv_fut.add_done_callback(lambda _f: arrival.append(time.perf_counter()))
        http_task = asyncio.create_task(
            self._post_encode_bin_once(session, url, body, part_req_id, timeout_s)
        )
        self._active_parts[part_req_id] = recv_fut
        deadline = time.monotonic() + timeout_s
        try:
            done, _ = await asyncio.wait(
                {http_task, recv_fut},
                timeout=timeout_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                raise EncoderItemError(
                    f"Encoder {url} timed out after {timeout_s:.2f}s waiting for {part_req_id}",
                    int(HTTPStatus.GATEWAY_TIMEOUT),
                )
            if http_task in done:
                exc = http_task.exception()
                if exc is not None:
                    raise exc
            if not recv_fut.done():
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    recv_obj: EmbeddingData = await asyncio.wait_for(
                        recv_fut, timeout=remaining
                    )
                except asyncio.TimeoutError as exc:
                    raise EncoderItemError(
                        f"Encoder {url} timed out waiting for ZMQ embedding {part_req_id}",
                        int(HTTPStatus.GATEWAY_TIMEOUT),
                    ) from exc
            else:
                recv_obj = recv_fut.result()
            stage = None
            if track:
                e_stage = None
                if (
                    http_task.done()
                    and not http_task.cancelled()
                    and http_task.exception() is None
                ):
                    e_stage = http_task.result()
                stage = {
                    "url": url,
                    "p_remote_wait_ms": stage_metrics.ms(
                        (arrival[0] if arrival else time.perf_counter()) - post_start
                    ),
                    "p_upload_bytes": len(body),
                    "p_embedding_bytes": int(recv_obj.embedding.nbytes),
                    "e": e_stage,
                }
                materialize_s = getattr(recv_obj, "_epd_materialize_s", None)
                if materialize_s is not None:
                    stage["p_recv_materialize_ms"] = stage_metrics.ms(materialize_s)
            return EncodedItemResult(
                item_index=spec.item_index,
                embedding=recv_obj.embedding,
                grid_thw=recv_obj.get_grid(),
                modality=recv_obj.modality,
                stage=stage,
            )
        finally:
            self._active_parts.pop(part_req_id, None)
            if not http_task.done():
                http_task.cancel()
                # Collect the child's cancellation without swallowing our own.
                await asyncio.gather(http_task, return_exceptions=True)

    def _fire_and_forget_release(self, url: str, part_req_id: str) -> None:
        """Best-effort ``POST {url}/release`` after timing out or cancelling an attempt."""
        session = self._get_http_session()

        async def _send_release() -> None:
            try:
                async with session.post(
                    f"{url}/release",
                    json={"req_id": part_req_id},
                    timeout=aiohttp.ClientTimeout(total=1.0),
                ):
                    pass
            except Exception:
                logger.debug(
                    "Best-effort /release failed for %s on %s", part_req_id, url
                )

        task = asyncio.create_task(_send_release())
        self._release_bg_tasks.add(task)
        task.add_done_callback(self._release_bg_tasks.discard)

    def _resolve_item_timeout(self) -> float:
        fixed_timeout = float(envs.SGLANG_ENCODER_ITEM_TIMEOUT_S.get())
        recv_cap = getattr(self, "recv_timeout", None)
        if recv_cap is not None and recv_cap > 0:
            return min(float(recv_cap), max(0.05, fixed_timeout))
        return max(0.05, fixed_timeout)

    def _router_available(self) -> bool:
        router_url = getattr(self, "router_url", None)
        if not router_url:
            return False
        open_until = getattr(self, "_router_open_until", 0.0)
        breaker_open = getattr(self, "_router_breaker_open", False) or open_until > 0.0
        if not breaker_open:
            return True
        if time.monotonic() < open_until:
            return False
        return not getattr(self, "_router_probe_inflight", False)

    def _try_acquire_router_slot(self) -> Tuple[bool, bool]:
        """Return ``(use_router, is_half_open_probe)``.

        After the circuit breaker cooldown expires, only one coroutine probes
        ``/allocate`` (half-open); concurrent callers keep dialing
        ``--encoder-urls`` directly so a hung router cannot stall the whole
        request wave every cooldown interval.
        """
        router_url = getattr(self, "router_url", None)
        if not router_url:
            return False, False
        open_until = getattr(self, "_router_open_until", 0.0)
        breaker_open = getattr(self, "_router_breaker_open", False) or open_until > 0.0
        if not breaker_open:
            return True, False
        if time.monotonic() < open_until:
            return False, False
        if getattr(self, "_router_probe_inflight", False):
            return False, False
        self._router_probe_inflight = True
        return True, True

    def _record_router_result(self, ok: bool, *, is_probe: bool = False) -> None:
        if ok:
            self._router_failures = 0
            self._router_breaker_open = False
            self._router_open_until = 0.0
            return
        cooldown_s = max(0.0, float(envs.SGLANG_ENCODER_ROUTER_COOLDOWN_S.get()))
        if is_probe:
            self._router_breaker_open = True
            self._router_open_until = time.monotonic() + cooldown_s
            self._router_failures = 0
            logger.warning(
                "Encoder router %s half-open probe failed; keeping direct "
                "--encoder-urls fallback for %.1fs",
                self.router_url,
                cooldown_s,
            )
            return
        self._router_failures = getattr(self, "_router_failures", 0) + 1
        threshold = max(1, int(envs.SGLANG_ENCODER_ROUTER_FAIL_THRESHOLD.get()))
        if self._router_failures >= threshold:
            self._router_breaker_open = True
            self._router_open_until = time.monotonic() + cooldown_s
            self._router_failures = 0
            logger.warning(
                "Encoder router %s failed %d consecutive allocations; dialing "
                "--encoder-urls directly for %.1fs",
                self.router_url,
                threshold,
                cooldown_s,
            )

    async def _router_allocate(
        self,
        part_req_id: str,
        patch_count: int,
        timeout_s: float,
        exclude_urls,
        *,
        is_probe: bool = False,
        allow_overflow_reject: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """``POST /allocate`` on the router.

        Returns the router's JSON body: ``{encoder_url, ...}`` on success,
        ``{overloaded: True, ...}`` on proactive watermark shedding, or
        ``{healthy_count}`` when it has no encoder to offer. Returns None when
        the router itself failed (counted by the breaker).
        """
        session = self._get_http_session()
        try:
            try:
                async with session.post(
                    f"{self.router_url}/allocate",
                    json={
                        "req_id": part_req_id,
                        "patch_count": int(patch_count),
                        "timeout_s": float(timeout_s),
                        "exclude_urls": sorted(exclude_urls),
                        "allow_overflow_reject": bool(allow_overflow_reject),
                    },
                    timeout=aiohttp.ClientTimeout(
                        total=float(envs.SGLANG_ENCODER_ROUTER_TIMEOUT_S.get())
                    ),
                ) as resp:
                    body = await resp.json(content_type=None)
                    status = resp.status
            except asyncio.CancelledError:
                if is_probe:
                    cooldown_s = min(
                        2.0, max(0.2, float(envs.SGLANG_ENCODER_ROUTER_COOLDOWN_S.get()) * 0.25)
                    )
                    self._router_breaker_open = True
                    self._router_open_until = time.monotonic() + cooldown_s
                    self._router_failures = 0
                raise
            except Exception as exc:
                logger.warning(
                    "Encoder router %s /allocate failed for %s: %s",
                    self.router_url,
                    part_req_id,
                    exc,
                )
                self._record_router_result(False, is_probe=is_probe)
                return None
            if (
                status == HTTPStatus.OK
                and isinstance(body, dict)
                and body.get("encoder_url")
            ):
                self._record_router_result(True, is_probe=is_probe)
                return body
            if (
                status == HTTPStatus.SERVICE_UNAVAILABLE
                and isinstance(body, dict)
                and body.get("error") == "encoder_overloaded"
            ):
                self._record_router_result(True, is_probe=is_probe)
                return {
                    "overloaded": True,
                    "healthy_count": int(body.get("healthy_count") or 0),
                    "min_load_patches": body.get("min_load_patches"),
                    "max_inflight_patches": body.get("max_inflight_patches"),
                }
            if (
                status == HTTPStatus.SERVICE_UNAVAILABLE
                and isinstance(body, dict)
                and body.get("error") == "no_encoder_available"
            ):
                healthy_count = int(body.get("healthy_count") or 0)
                if healthy_count == 0:
                    known = getattr(self, "_router_known_urls", None)
                    if isinstance(known, list):
                        known.clear()
                if healthy_count > 0:
                    self._record_router_result(True, is_probe=is_probe)
                elif is_probe:
                    cooldown_s = max(
                        0.0, float(envs.SGLANG_ENCODER_ROUTER_COOLDOWN_S.get())
                    )
                    self._router_breaker_open = True
                    self._router_open_until = time.monotonic() + cooldown_s
                    logger.warning(
                        "Encoder router %s half-open probe returned no_encoder_available "
                        "(healthy_count=%d); keeping direct --encoder-urls fallback for %.1fs",
                        self.router_url,
                        healthy_count,
                        cooldown_s,
                    )
                return {"healthy_count": healthy_count}
            logger.warning(
                "Encoder router %s /allocate returned %s for %s: %s",
                self.router_url,
                status,
                part_req_id,
                body,
            )
            self._record_router_result(False, is_probe=is_probe)
            return None
        finally:
            if is_probe:
                self._router_probe_inflight = False

    def _fire_and_forget_router_outcome(
        self, encoder_url: str, outcome: str
    ) -> None:
        """Best-effort stateless ``POST /report_outcome`` to feed router breaker."""
        session = self._get_http_session()
        router_url = self.router_url
        payload: Dict[str, Any] = {
            "encoder_url": encoder_url,
            "outcome": outcome,
        }

        async def _send_outcome() -> None:
            try:
                async with session.post(
                    f"{router_url}/report_outcome",
                    json=payload,
                    timeout=aiohttp.ClientTimeout(
                        total=float(envs.SGLANG_ENCODER_ROUTER_TIMEOUT_S.get())
                    ),
                ):
                    pass
            except Exception:
                logger.debug(
                    "Best-effort router /report_outcome failed for %s (%s)",
                    encoder_url,
                    outcome,
                )

        task = asyncio.create_task(_send_outcome())
        self._release_bg_tasks.add(task)
        task.add_done_callback(self._release_bg_tasks.discard)

    @staticmethod
    def _may_retry_same_encoder(last_error: Optional[EncoderItemError]) -> bool:
        return (
            last_error is not None
            and not isinstance(last_error, EncoderIngressFull)
            and int(last_error.status_code)
            in (
                int(HTTPStatus.SERVICE_UNAVAILABLE),
                int(HTTPStatus.GATEWAY_TIMEOUT),
            )
        )

    async def _pick_static_url(
        self,
        tried_failed: set,
        last_error: Optional[EncoderItemError],
    ) -> str:
        """Least-inflight untried URL from the local list (bootstrap or --encoder-urls)."""
        healthy_urls = self._list_healthy_urls()
        if not healthy_urls:
            raise last_error or EncoderItemError(
                "No healthy encoder URLs available.",
                int(HTTPStatus.SERVICE_UNAVAILABLE),
            )
        untried = [u for u in healthy_urls if u not in tried_failed]
        if untried:
            inflight = self._inflight_patches_by_url
            min_load = min(inflight.get(u, 0) for u in untried)
            best = [u for u in untried if inflight.get(u, 0) == min_load]
            return random.choice(best)
        if len(healthy_urls) == 1 and self._may_retry_same_encoder(last_error):
            await asyncio.sleep(random.uniform(0.05, 0.15))
            return healthy_urls[0]
        raise last_error or EncoderItemError(
            "All healthy encoders failed for item.",
            int(HTTPStatus.SERVICE_UNAVAILABLE),
        )

    async def _pick_encoder(
        self,
        part_req_id: str,
        patch_weight: int,
        timeout_s: float,
        tried_failed: set,
        last_error: Optional[EncoderItemError],
        *,
        allow_overflow_reject: bool = False,
    ) -> Tuple[str, bool]:
        """Return ``(encoder_url, from_router)`` for the next attempt.

        With a reachable router the router chooses among encoders not yet
        tried for this item. The local list is used when the router is
        disabled, its breaker is open, it just failed, or it has no encoder
        registered (e.g. right after a router restart, before discovery or
        heartbeats populate the pool). Proactive overflow rejections raise
        :class:`EncoderOverloadedError` immediately without falling back to
        static encoder URLs.
        """
        use_router, is_probe = self._try_acquire_router_slot()
        if use_router:
            allocation = await self._router_allocate(
                part_req_id,
                patch_weight,
                timeout_s,
                tried_failed,
                is_probe=is_probe,
                allow_overflow_reject=allow_overflow_reject,
            )
            if (
                allocation is not None
                and not allocation.get("overloaded")
                and not allocation.get("encoder_url")
                and allocation.get("healthy_count") == 1
                and tried_failed
                and self._may_retry_same_encoder(last_error)
            ):
                # The only encoder already failed transiently: retry it.
                await asyncio.sleep(random.uniform(0.05, 0.15))
                allocation = await self._router_allocate(
                    part_req_id,
                    patch_weight,
                    timeout_s,
                    (),
                    allow_overflow_reject=allow_overflow_reject,
                )
            if allocation is not None and allocation.get("overloaded"):
                min_load = allocation.get("min_load_patches")
                watermark = allocation.get("max_inflight_patches")
                raise EncoderOverloadedError(
                    f"All healthy encoders overloaded on router {self.router_url} "
                    f"(min_load_patches={min_load}, max_inflight_patches={watermark})",
                    min_load_patches=min_load,
                    max_inflight_patches=watermark,
                )
            if allocation is not None and allocation.get("encoder_url"):
                chosen_url = allocation["encoder_url"].rstrip("/")
                self._remember_router_url(chosen_url)
                return chosen_url, True
            if allocation is not None and allocation.get("healthy_count", 0) > 0:
                raise last_error or EncoderItemError(
                    "All healthy encoders failed for item.",
                    int(HTTPStatus.SERVICE_UNAVAILABLE),
                )
            if allocation is not None:
                has_local_pool = getattr(
                    self, "bootstrap_server", None
                ) is not None or bool(getattr(self, "encode_urls", None))
                if not has_local_pool:
                    known = getattr(self, "_router_known_urls", None)
                    if int(allocation.get("healthy_count") or 0) == 0 and isinstance(
                        known, list
                    ):
                        known.clear()
                    raise last_error or EncoderItemError(
                        "No healthy encoder URLs available.",
                        int(HTTPStatus.SERVICE_UNAVAILABLE),
                    )
        url = await self._pick_static_url(tried_failed, last_error)
        return url, False

    @cached_property
    def _upload_window(self) -> MediaWindow:
        return MediaWindow.uploads()

    async def _encode_one_with_retry(
        self,
        req_id: str,
        spec: EncodeItemSpec,
        embedding_port: int,
        *,
        budget: DispatchBudget,
        media_proc_cfg_hash: Optional[str] = None,
        time_stats_json: Optional[str] = None,
        allow_overflow_reject: bool = False,
        expected_embedding_dim: Optional[int] = None,
    ) -> EncodedItemResult:
        timeout_s = self._resolve_item_timeout()
        tried_failed: set[str] = set()
        last_error: Optional[EncoderItemError] = None
        bootstrap = getattr(self, "bootstrap_server", None)
        inflight = getattr(self, "_inflight_patches_by_url", None)
        if inflight is None:
            inflight = {}
            self._inflight_patches_by_url = inflight
        patch_weight = max(1, int(getattr(spec, "patch_count", 0) or 0))

        attempt = 0

        while True:
            if last_error is not None and not budget.retry_possible():
                raise last_error
            budget.remaining()
            async with self._upload_window.reserve(len(spec.payload), wait=True):
                part_req_id = f"{req_id}:{spec.item_index}#a{attempt}"
                attempt += 1
                pick_start = time.perf_counter()
                async with budget.reserve_retry(last_error):
                    remaining = budget.remaining()
                    url, from_router = await self._pick_encoder(
                        part_req_id,
                        patch_weight,
                        min(timeout_s, remaining),
                        tried_failed,
                        last_error,
                        allow_overflow_reject=allow_overflow_reject,
                    )
                attempt_timeout = min(timeout_s, budget.remaining())
                pick_ms = stage_metrics.ms(time.perf_counter() - pick_start)
                # Router outcome: "success" / "failure" feed its breaker; None skips
                # reporting (client errors, cancellation, backpressure, local transport).
                outcome: Optional[str] = None
                inflight[url] = inflight.get(url, 0) + patch_weight
                try:
                    # Re-sync after awaiting _pick_encoder in case another item or
                    # the recv loop rebound the local PULL socket meanwhile.
                    current_port = getattr(self, "_tokenizer_recv_port", None)
                    recv_task = getattr(self, "_tokenizer_recv_task", None)
                    if hasattr(self, "_tokenizer_recv_port") and (
                        current_port is None
                        or (recv_task is not None and recv_task.done())
                    ):
                        embedding_port = self._ensure_tokenizer_recv_loop()
                    elif current_port is not None and current_port != embedding_port:
                        embedding_port = current_port
                    result = await self._dispatch_and_wait_item(
                        url,
                        part_req_id,
                        spec,
                        embedding_port,
                        attempt_timeout,
                        media_proc_cfg_hash=media_proc_cfg_hash,
                        time_stats_json=time_stats_json,
                    )
                    if expected_embedding_dim is not None:
                        emb = result.embedding
                        emb_shape = getattr(emb, "shape", None)
                        actual_dim = int(emb_shape[-1]) if emb_shape else None
                        if actual_dim != expected_embedding_dim:
                            raise EncoderItemError(
                                f"Encoder {url} returned embedding width {actual_dim} != "
                                f"expected {expected_embedding_dim} for {part_req_id}",
                                int(HTTPStatus.BAD_GATEWAY),
                            )
                    outcome = "success"
                    if bootstrap is not None:
                        bootstrap.record_request_success(url)
                    elif not from_router:
                        self._record_local_url_success(url)
                    if result.stage is not None:
                        result.stage["p_pick_ms"] = pick_ms
                        result.stage["attempts"] = attempt
                        result.stage["router"] = from_router
                    return result
                except asyncio.CancelledError:
                    self._fire_and_forget_release(url, part_req_id)
                    raise
                except EncoderItemError as err:
                    _release_exception_frames(err)
                    if err.status_code == HTTPStatus.TOO_MANY_REQUESTS:
                        err = EncoderIngressFull(err.message)
                    status = int(err.status_code)
                    # Client media / validation errors never retry and never evict E.
                    if status in (
                        int(HTTPStatus.BAD_REQUEST),
                        int(HTTPStatus.UNPROCESSABLE_ENTITY),
                    ):
                        raise err
                    if not (
                        err.is_local_transport_error
                        or isinstance(err, EncoderIngressFull)
                        or status == HTTPStatus.MISDIRECTED_REQUEST
                    ):
                        outcome = "failure"
                    last_error = err
                    if status in (
                        int(HTTPStatus.GATEWAY_TIMEOUT),
                        int(HTTPStatus.BAD_GATEWAY),
                    ):
                        self._fire_and_forget_release(url, part_req_id)
                    if not err.is_local_transport_error:
                        tried_failed.add(url)
                    if outcome == "failure":
                        if bootstrap is not None:
                            bootstrap.record_request_failure(url)
                        elif not from_router:
                            self._record_local_url_failure(url)
                    logger.warning(
                        "Encoder %s failed (%d) for %s: %s",
                        url,
                        status,
                        part_req_id,
                        err.message,
                    )
                finally:
                    rem = inflight.get(url, 0) - patch_weight
                    if rem > 0:
                        inflight[url] = rem
                    else:
                        inflight.pop(url, None)
                    if from_router and outcome in ("success", "failure"):
                        self._fire_and_forget_router_outcome(url, outcome)

    async def encode_and_recv_items(
        self,
        req_id: str,
        specs: Sequence[EncodeItemSpec],
        *,
        media_proc_cfg_hash: Optional[str] = None,
        time_stats_json: Optional[str] = None,
        return_exceptions: bool = False,
        allow_overflow_reject: bool = False,
        on_item_error: Optional[Callable[[EncodeItemSpec, Exception], None]] = None,
        expected_embedding_dim: Optional[int] = None,
    ) -> List[Any]:
        """Encode a demand subset of items via ``POST /encode_bin`` + persistent ZMQ PULL.

        Bounded workers share one deadline and retry allowance. Completed
        siblings retain their embeddings across retries.
        When ``return_exceptions=True``, returns a mixed list of
        ``EncodedItemResult`` and ``Exception`` (used by local fallback so
        succeeded sibling items are retained and only failed items fall back).
        When ``allow_overflow_reject=True``, the router may proactively shed
        items with :class:`EncoderOverloadedError` when all encoders are above
        its inflight patch watermark, and ``on_item_error`` (if provided) is
        invoked as soon as an item fails so local fallback can overlap with
        in-flight sibling remote encodings.
        When ``return_exceptions=False``, any item failure cancels all
        remaining in-flight sibling tasks so each accepted sibling immediately
        fires ``POST /release`` instead of leaking encoder capacity.
        """
        if not specs:
            return []
        if self._closing:
            raise EncoderItemError(
                "Tokenizer receiver is closing", HTTPStatus.SERVICE_UNAVAILABLE
            )
        if not self._router_available() and not self._list_healthy_urls():
            err = EncoderItemError(
                "No healthy encoder URLs available.",
                int(HTTPStatus.SERVICE_UNAVAILABLE),
            )
            if return_exceptions:
                return [err for _ in specs]
            raise err
        embedding_port = self._ensure_tokenizer_recv_loop()
        items_start = time.perf_counter()

        budget = DispatchBudget(
            deadline=asyncio.get_running_loop().time()
            + envs.SGLANG_ENCODER_MATERIALIZE_TIMEOUT_S.get(),
            retries_left=max(0, envs.SGLANG_ENCODER_MAX_RETRIES.get()),
        )
        pending = enumerate(specs)
        results = [None] * len(specs)

        async def run_item(spec: EncodeItemSpec) -> EncodedItemResult:
            try:
                async with asyncio.timeout_at(budget.deadline):
                    return await self._encode_one_with_retry(
                        req_id,
                        spec,
                        embedding_port,
                        budget=budget,
                        media_proc_cfg_hash=media_proc_cfg_hash,
                        time_stats_json=time_stats_json,
                        allow_overflow_reject=allow_overflow_reject,
                        expected_embedding_dim=expected_embedding_dim,
                    )
            except TimeoutError as exc:
                # Event-loop timers may fire one clock tick before deadline.
                budget.deadline = 0.0
                raise EncoderItemError(
                    f"Encoder materialization timed out for {req_id}:{spec.item_index}",
                    HTTPStatus.GATEWAY_TIMEOUT,
                ) from exc
            except WindowFull as exc:
                raise EncoderItemError(
                    "Media exceeds tokenizer upload capacity",
                    HTTPStatus.SERVICE_UNAVAILABLE,
                ) from exc

        async def worker() -> None:
            for index, spec in pending:
                try:
                    results[index] = await run_item(spec)
                except Exception as exc:
                    if on_item_error is not None:
                        on_item_error(spec, exc)
                    if not return_exceptions:
                        raise
                    _release_exception_frames(exc)
                    results[index] = exc

        count = min(len(specs), max(1, envs.SGLANG_ENCODER_DISPATCH_WINDOW.get()))
        tasks = [asyncio.create_task(worker()) for _ in range(count)]
        self._dispatch_workers.update(tasks)
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        finally:
            self._dispatch_workers.difference_update(tasks)
        self._emit_items_stage(req_id, specs, results, items_start)
        return results

    @staticmethod
    def _emit_items_stage(req_id, specs, results, items_start: float) -> None:
        """One EPD_STAGE record per request: wall time plus each item's stages."""
        if not stage_metrics.enabled():
            return
        items = []
        for spec, res in zip(specs, results):
            stage = getattr(res, "stage", None)
            items.append(
                {
                    "item": spec.item_index,
                    "modality": spec.modality.name.lower(),
                    "patches": spec.patch_count,
                    "ok": stage is not None,
                    **(stage or {}),
                }
            )
            if stage is not None:
                flat = {k: v for k, v in stage.items() if k.endswith("_ms")}
                for k, v in (stage.get("e") or {}).items():
                    if k.endswith("_ms"):
                        flat[k] = v
                stage_metrics.observe("p", flat, spec.modality.name.lower())
        critical = max(
            (it for it in items if it["ok"]),
            key=lambda it: it.get("p_remote_wait_ms", 0.0),
            default=None,
        )
        stage_metrics.emit(
            "p",
            {
                "req_id": req_id,
                "n_items": len(specs),
                "p_items_wall_ms": stage_metrics.ms(time.perf_counter() - items_start),
                "critical_item": critical["item"] if critical else None,
                "items": items,
            },
            observe_fields=False,
        )

    # For zmq_to_scheduler and mooncake
    def process_waiting_requests(self, recv_reqs):
        if self.encoder_transfer_backend == "mooncake":
            return self._process_waiting_requests(
                recv_reqs,
                WaitingRDMARequest,
                embeddings_engine=self.embeddings_engine,
                dtype=self.dtype,
                device_type=self.device_type,
                gpu_id=self.gpu_id,
                embedding_pool=self.embedding_pool,
            )
        return self._process_waiting_requests(
            recv_reqs,
            WaitingZmqRequest,
            embedding_pool=self.embedding_pool,
            registration_runner=self.registration_runner,
        )

    async def encode(
        self,
        req_id,
        mm_data,
        embedding_port,
        endpoint_encode,
        num_items_assigned=None,
        encode_urls=None,
        time_stats_json=None,
    ):
        if len(mm_data) == 0:
            return

        effective_urls = encode_urls if encode_urls is not None else self.encode_urls
        attempt_state = _LEGACY_ATTEMPT_STATE.get()

        # get unique modalities with order preserved
        modalities = [mm_item.get("modality") for mm_item in mm_data]
        modalities = list(dict.fromkeys(modalities))
        encode_requests = []

        if num_items_assigned is None:
            num_items_assigned = self._assign_items_by_modality(
                mm_data, len(effective_urls)
            )

        # Calculate total num_parts across all modalities
        total_num_parts, modality_num_parts = calculate_modality_num_parts(
            modalities, num_items_assigned
        )

        part_idx_offset = 0
        for modality in modalities:
            num_items_assigned_modality = num_items_assigned.get(modality)
            if len(num_items_assigned_modality) > len(effective_urls):
                if attempt_state is not None:
                    attempt_state["local_validation_error"] = True
                return EncoderDispatchErrorReq(
                    rid=req_id, error_msg="Invalid encoder assignment", error_code=400
                )
            mm_data_modality = [
                mm_item for mm_item in mm_data if mm_item.get("modality") == modality
            ]

            num_parts = modality_num_parts[modality]
            cum_num_items = 0
            cum_idx = 0
            for idx, assigned_num in enumerate(num_items_assigned_modality):
                if assigned_num == 0:
                    continue
                part_idx = part_idx_offset + cum_idx
                part_req_id = create_part_req_id(req_id, part_idx)
                encode_requests.append(
                    {
                        "encoder_idx": idx,
                        "encoder_url": effective_urls[idx],
                        "mm_items": [
                            _encoder_media_item(mm_item)
                            for mm_item in mm_data_modality[
                                cum_num_items : cum_num_items + assigned_num
                            ]
                        ],
                        "num_parts": total_num_parts,
                        "part_idx": part_idx,
                        "req_id": part_req_id,  # use part_req_id to avoid key collision
                        "modality": modality.name,  # convert enum to string for json serialization
                        "prefill_host": self.host,
                        "embedding_port": embedding_port,
                        "time_stats_json": time_stats_json,
                    }
                )
                cum_idx += 1
                cum_num_items += assigned_num
            part_idx_offset += num_parts

        # Validate the whole fanout before any sibling reaches the network.
        try:
            payloads = [aiohttp.payload.JsonPayload(req) for req in encode_requests]
        except (TypeError, ValueError, OverflowError) as exc:
            if attempt_state is not None:
                attempt_state["local_validation_error"] = True
            return EncoderDispatchErrorReq(
                rid=req_id, error_msg=str(exc), error_code=int(HTTPStatus.BAD_REQUEST)
            )
        if attempt_state is not None:
            part_urls = attempt_state["part_urls"]
            dispatched_urls = attempt_state["dispatched_urls"]
            seen_urls = set(dispatched_urls)
            for encode_request in encode_requests:
                raw_url = encode_request.get("encoder_url")
                if not raw_url:
                    continue
                norm_url = str(raw_url).rstrip("/")
                part_idx = encode_request.get("part_idx")
                if part_idx is not None:
                    part_urls[int(part_idx)] = norm_url
                if norm_url not in seen_urls:
                    seen_urls.add(norm_url)
                    dispatched_urls.append(norm_url)

        async def _post_part(
            session, req, payload
        ) -> Optional[EncoderDispatchErrorReq]:
            url = req["encoder_url"]
            try:
                resp = await session.post(f"{url}/{endpoint_encode}", data=payload)
            except Exception as exc:
                resp = exc

            # Publish the status as soon as headers arrive. A sibling POST or
            # even this response's error body may outlive the ZMQ deadline.
            status = _encoder_http_status(resp)
            if attempt_state is not None:
                attempt_state["http_statuses"][req["part_idx"]] = status
                mismatch = attempt_state["mismatch"]
                if status == HTTPStatus.MISDIRECTED_REQUEST and not mismatch.done():
                    mismatch.set_result(None)
            if status == HTTPStatus.OK:
                return None
            msg = await _encoder_error_message(resp, endpoint_encode)
            logger.error(
                "Encoder %s failed for %s (encoder=%s, status=%d): %s",
                endpoint_encode,
                req["req_id"],
                url,
                status,
                msg,
            )
            return EncoderDispatchErrorReq(
                rid=req_id, error_msg=msg, error_code=status, failed_url=url.rstrip("/")
            )

        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=envs.SGLANG_ENCODER_HTTP_TIMEOUT.get())
        ) as session:
            # Dispatch only: embeddings arrive separately via ZMQ or Mooncake.
            results = await asyncio.gather(
                *(
                    _post_part(session, req, body)
                    for req, body in zip(encode_requests, payloads)
                )
            )
        errors = [err for err in results if err is not None]
        if not errors:
            return None
        # Keep backend failover ahead of breaker failures, then client errors.
        for err in errors:
            if err.error_code == HTTPStatus.MISDIRECTED_REQUEST:
                return err
        return next(
            (err for err in errors if err.error_code not in _NON_BREAKER_STATUSES),
            errors[0],
        )


class MMReceiverGrpc(MMReceiverBase):
    # gRPC sends the external ID unmodified, even for multi-part requests.
    _raw_embedding_ids = True

    def __init__(
        self,
        server_args: ServerArgs,
        dtype: Optional[torch.dtype] = None,
        hf_config: Optional[PretrainedConfig] = None,
        scheduler: Optional["Scheduler"] = None,
        encode_urls: Optional[List[str]] = None,
    ):
        if get_disagg().encoder_transfer_backend == "mooncake":
            # The RDMA receive path (WaitingRDMARequest + /meta + /send) only
            # exists for HTTP encoders; gRPC has no RDMA-capable receive.
            raise NotImplementedError(
                "mooncake encoder_transfer_backend requires HTTP encoders; "
                "use zmq_to_scheduler / zmq_to_tokenizer with gRPC."
            )
        super().__init__(
            server_args,
            dtype=dtype,
            hf_config=hf_config,
            scheduler=scheduler,
            encode_urls=encode_urls,
        )

    # For zmq_to_scheduler
    def process_waiting_requests(self, recv_reqs):
        return self._process_waiting_requests(
            recv_reqs,
            WaitingZmqRequestGrpc,
            registration_runner=self.registration_runner,
        )

    async def encode(
        self,
        req_id,
        mm_data,
        embedding_port,
        endpoint_encode,
        num_items_assigned=None,
        encode_urls=None,
        time_stats_json=None,
    ):
        # time_stats_json is not sent: the gRPC EncodeRequest has no field for it.
        if not mm_data:
            return

        effective_urls = encode_urls if encode_urls is not None else self.encode_urls

        # gRPC currently only supports image; flatten new dict formats to simple lists
        if mm_data and isinstance(mm_data[0], dict):
            non_image = [
                item.get("modality")
                for item in mm_data
                if item.get("modality") != Modality.IMAGE
            ]
            if non_image:
                raise NotImplementedError(
                    f"gRPC encode only supports IMAGE modality, got: {non_image}"
                )
            img_data = [item.get("url") for item in mm_data]
        else:
            img_data = mm_data
        if isinstance(num_items_assigned, dict):
            num_items_assigned = list(num_items_assigned.values())[0]

        encode_requests = []
        if num_items_assigned is None:
            encode_idx = list(range(len(effective_urls)))
            random.shuffle(encode_idx)
            num_items_assigned = [
                (idx + len(img_data)) // len(effective_urls) for idx in encode_idx
            ]
        num_parts = sum(1 for x in num_items_assigned if x != 0)
        cum_num_items = 0
        cum_idx = 0
        for idx, assigned_num in enumerate(num_items_assigned):
            if assigned_num == 0:
                continue
            start = cum_num_items
            end = cum_num_items + assigned_num
            encode_requests.append(
                {
                    "encoder_idx": idx,
                    "mm_items": img_data[start:end],
                    "num_parts": num_parts,
                    "part_idx": cum_idx,
                    "req_id": req_id,
                    "prefill_host": self.host,
                    "embedding_port": embedding_port,
                }
            )
            cum_idx += 1
            cum_num_items += assigned_num

        attempt_state = _LEGACY_ATTEMPT_STATE.get()
        if attempt_state is not None:
            part_urls = attempt_state["part_urls"]
            dispatched_urls = attempt_state["dispatched_urls"]
            seen_urls = set(dispatched_urls)
            for encode_request in encode_requests:
                norm_url = str(effective_urls[encode_request["encoder_idx"]]).rstrip(
                    "/"
                )
                part_idx = encode_request.get("part_idx")
                if part_idx is not None:
                    part_urls[int(part_idx)] = norm_url
                if norm_url not in seen_urls:
                    seen_urls.add(norm_url)
                    dispatched_urls.append(norm_url)

        grpc_tasks = [
            asyncio.to_thread(
                _grpc_encode_request,
                _grpc_target(effective_urls[encode_request["encoder_idx"]]),
                encode_request,
            )
            for encode_request in encode_requests
        ]
        await _gather_blocking_grpc_calls(grpc_tasks)


def _validate_transport_mode(transport_mode: str, encoder_urls):
    if transport_mode == "grpc":
        invalid_prefix = "http://"
        error_msg = (
            "EPD MMReceiver: grpc mode requires grpc:// encoder URLs. "
            "Set SGLANG_ENCODER_MM_RECEIVER_MODE=http for http:// URLs."
        )
    elif transport_mode == "http":
        invalid_prefix = "grpc://"
        error_msg = (
            "EPD MMReceiver: http mode requires http:// encoder URLs. "
            "Set SGLANG_ENCODER_MM_RECEIVER_MODE=grpc for grpc:// URLs."
        )
    else:
        return

    if any(url.startswith(invalid_prefix) for url in encoder_urls):
        raise ValueError(error_msg)


_MM_RECEIVER_BY_MODE = {
    "grpc": MMReceiverGrpc,
    "http": MMReceiverHTTP,
}


def create_mm_receiver(
    server_args: ServerArgs,
    dtype: Optional[torch.dtype] = None,
    hf_config: Optional[PretrainedConfig] = None,
    scheduler: Optional["Scheduler"] = None,
    transport_mode: Optional[str] = None,
    encode_urls: Optional[List[str]] = None,
    bootstrap_server: Optional["EncoderBootstrapServer"] = None,
):
    if transport_mode is None:
        transport_mode = envs.SGLANG_ENCODER_MM_RECEIVER_MODE.get()
        logger.debug(f"MMReceiver transport_mode from env: {transport_mode}")

    _validate_transport_mode(transport_mode, encode_urls or get_disagg().encoder_urls)
    logger.info(f"EPD MMReceiver: using transport_mode={transport_mode}")

    receiver_cls = _MM_RECEIVER_BY_MODE.get(transport_mode)
    if receiver_cls is None:
        raise ValueError(f"Unsupported transport_mode: {transport_mode}")
    kwargs = dict(
        dtype=dtype,
        hf_config=hf_config,
        scheduler=scheduler,
        encode_urls=encode_urls,
    )
    if receiver_cls is MMReceiverHTTP:
        kwargs["bootstrap_server"] = bootstrap_server
    return receiver_cls(server_args, **kwargs)
