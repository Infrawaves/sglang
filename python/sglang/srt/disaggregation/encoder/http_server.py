"""HTTP API layer for the EPD encoder server.

This module is designed to be replaceable by a Rust implementation.
It contains the FastAPI application, HTTP route handlers, HTTP lifecycle, and
response conversion. Backend scheduling and process management are provided by
the protocol-neutral :mod:`runtime` module.

GPU tensor operations remain in :mod:`server.MMEncoder`.
"""

import asyncio
import contextlib
import logging
import threading
import time
import uuid
from http import HTTPStatus
from itertools import count
from typing import Annotated, List, Optional

import orjson
import requests as http_requests
import uvicorn
import zmq
from fastapi import Body, FastAPI, Request
from fastapi.responses import ORJSONResponse, Response

import sglang.srt.disaggregation.encoder.server as server_module
from sglang.srt.disaggregation.encoder import stage_metrics
from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.disaggregation.encoder.flow_control import (
    OVERLOAD_HEADER,
    MediaReservation,
    MediaWindow,
    WindowFull,
)
from sglang.srt.disaggregation.encoder.runtime import (
    DPDispatcher,
    EncoderRuntime,
    EncoderScheduler,
    check_encoder_busy_or_wedged,
    execute_encode_pipeline,
    launch_dp_runtime,
    launch_local_runtime,
    send_staged_embedding,
    validate_encode_request,
)
from sglang.srt.disaggregation.encoder.server import (
    EncoderProfiler,
    MMEncoder,
    MMError,
)
from sglang.srt.disaggregation.encoder.wire import unpack_encode_bin
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    ProfileReq,
    ProfileReqType,
    sock_send,
    wrap_as_pickle,
)
from sglang.srt.multimodal.media_budget import MAX_REQUEST_BYTES
from sglang.srt.multimodal.modality import Modality
from sglang.srt.observability.trace import fastapi_telemetry_disabled_kwargs
from sglang.srt.runtime_context import (
    get_disagg,
    get_observability,
    get_parallel,
    get_serving,
    publish,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import (
    add_prometheus_middleware,
    configure_logger,
)
from sglang.srt.utils.network import (
    NetworkAddress,
    get_local_ip_auto,
    is_valid_ipv6_address,
)

logger = logging.getLogger(__name__)

HEALTH_CHECK_TIMEOUT = 30
# Positive-only TTL for coalesced DP /health probes (never masks dead ranks or
# 503 failures). Prevents N concurrent P-node probes from fanning out N*dp_size
# ZMQ broadcasts per second.
_HEALTH_CACHE_TTL_S = 1.5
_LOAD_PUB_TOPIC = b"encoder_load"
_LOAD_PUB_DEBOUNCE_S = 0.01
_LOAD_PUB_HEARTBEAT_S = 0.5
_LOAD_PUB_HWM = 16

# Minimal 32x32 black PNG for health check dummy encode
MINIMUM_PNG_PICTURE_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAYAAABzenr0AAAACXBIWXMAAA7EAAAOxAGVKw4bAAAAbUlEQVRYhe3VsQ2AMAxE0Y/lIgNQULD/OqyCMgCihCKSG4yRuKuiNH6JLsoEbMACOGBcua9HOR7Y6w6swBwMy0qLTpkeI77qdEBpBFAHBBDAGH8WrwJKI4AAegUCfAKgEgpQDvh3CR3oQCuav58qlAw73kKCSgAAAABJRU5ErkJggg=="

# Minimal WAV: 16kHz mono 16-bit PCM, 160 samples (0.01s) of silence
MINIMUM_WAV_SILENCE_BASE64 = "UklGRmQBAABXQVZFZm10IBAAAAABAAEAgD4AAAB9AAACABAAZGF0YUABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=="

encoder: Optional[MMEncoder] = None
send_sockets: List[zmq.Socket] = []
encoder_scheduler: Optional[EncoderScheduler] = None
local_runtime: Optional[EncoderRuntime] = None

# DP mode (--dp-size > 1): the protocol-neutral runtime owns worker processes
# and ZMQ; HTTP only keeps the dispatcher handle used by route handlers.
dp_dispatcher: Optional["DPDispatcher"] = None
_binary_ingress = MediaWindow.ingress(dp_size=1)

# Singleflight + short positive TTL cache for DP /health probes.
_health_cache_ok_until: float = 0.0
_health_cache_dispatcher: Optional["DPDispatcher"] = None
_health_inflight_task: Optional[asyncio.Task] = None
_health_inflight_dispatcher: Optional["DPDispatcher"] = None
_load_publisher: Optional["EncoderLoadPublisher"] = None


def reset_health_cache() -> None:
    """Clear cached /health state (used on dispatcher swap and in unit tests)."""
    global _health_cache_ok_until, _health_cache_dispatcher
    global _health_inflight_task, _health_inflight_dispatcher
    _health_cache_ok_until = 0.0
    _health_cache_dispatcher = None
    _health_inflight_task = None
    _health_inflight_dispatcher = None


class EncoderLoadPublisher:
    """Best-effort ZMQ PUB publisher streaming E live load gauges to routers.

    Mirrors ``SchedulerLoadPublisher`` in ``load_publisher.py``: debounces bursts
    (~10ms) and emits a heartbeat (~0.5s) while idle so stateless multi-replica
    routers converge on the true node queue depth without lease state.
    """

    def __init__(self, bind_host: str = "0.0.0.0", port_cfg: Optional[int] = None):
        self._bind_host = bind_host or "0.0.0.0"
        self._port_cfg = (
            int(envs.SGLANG_ENCODER_LOAD_PUB_PORT.get())
            if port_cfg is None
            else int(port_cfg)
        )
        self.port: Optional[int] = None
        self._epoch = uuid.uuid4().hex[:8]
        self._seq = count()
        self._sock: Optional[zmq.Socket] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._event: Optional[asyncio.Event] = None
        self._task: Optional[asyncio.Task] = None
        self._last_counts: Optional[tuple] = None
        self._last_pub_ts: float = 0.0

    def start(self, loop: asyncio.AbstractEventLoop) -> Optional[int]:
        if self._port_cfg < 0:
            return None
        if self._task is not None and not self._task.done():
            return self.port
        host = self._bind_host
        is_v6 = is_valid_ipv6_address(host) or host == "::"
        endpoint = f"tcp://[{host}]:{self._port_cfg}" if is_v6 else f"tcp://{host}:{self._port_cfg}"
        sock = zmq.Context.instance().socket(zmq.PUB)
        try:
            sock.set_hwm(_LOAD_PUB_HWM)
            sock.setsockopt(zmq.LINGER, 0)
            if is_v6:
                sock.setsockopt(zmq.IPV6, 1)
            sock.bind(endpoint)
            last_endpoint = sock.getsockopt_string(zmq.LAST_ENDPOINT)
            bound_port = int(last_endpoint.rsplit(":", 1)[1])
        except Exception:
            sock.close(linger=0)
            logger.warning(
                "Encoder load ZMQ PUB disabled: failed to bind %s",
                endpoint,
                exc_info=True,
            )
            return None
        self._sock = sock
        self.port = bound_port
        self._loop = loop
        self._event = asyncio.Event()
        self._task = loop.create_task(self._run())
        logger.info("Encoder load ZMQ PUB listening on %s", last_endpoint)
        return self.port

    def notify(self) -> None:
        ev = self._event
        loop = self._loop
        if ev is None or loop is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            ev.set()
        else:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(ev.set)

    def publish_now(self, force: bool = False) -> None:
        if self._sock is None:
            return
        snap = _load_snapshot(include_pub=False)
        counts = (
            snap["inflight_patches"],
            snap["min_rank_inflight_patches"],
            snap["pending_requests"],
            snap["dp_size"],
            snap["alive_ranks"],
        )
        now = time.monotonic()
        if (
            not force
            and counts == self._last_counts
            and (now - self._last_pub_ts) < _LOAD_PUB_HEARTBEAT_S
        ):
            return
        payload = {
            **snap,
            "epoch": self._epoch,
            "seq": next(self._seq),
            "ts_ms": int(time.time() * 1000),
        }
        try:
            self._sock.send_multipart(
                (
                    _LOAD_PUB_TOPIC,
                    payload["seq"].to_bytes(8, "big"),
                    orjson.dumps(payload),
                ),
                flags=zmq.NOBLOCK,
            )
            self._last_counts = counts
            self._last_pub_ts = now
        except zmq.Again:
            pass
        except Exception:
            logger.debug("Encoder load ZMQ PUB send failed", exc_info=True)

    async def _run(self) -> None:
        assert self._event is not None
        self.publish_now(force=True)
        while True:
            try:
                try:
                    await asyncio.wait_for(
                        self._event.wait(), timeout=_LOAD_PUB_HEARTBEAT_S
                    )
                    self._event.clear()
                    await asyncio.sleep(_LOAD_PUB_DEBOUNCE_S)
                    self._event.clear()
                except asyncio.TimeoutError:
                    pass
                self.publish_now(force=False)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug("EncoderLoadPublisher loop error", exc_info=True)

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None
        if self._sock is not None:
            self._sock.close(linger=0)
            self._sock = None
        self.port = None
        self._event = None


def _current_transfer_backend() -> Optional[str]:
    try:
        return get_disagg().encoder_transfer_backend
    except Exception:
        return None


def _load_snapshot(*, include_pub: bool = True) -> dict:
    """Current encoder load, read without touching the encode path."""
    if dp_dispatcher is not None:
        patches_by_rank = [int(p) for p in dp_dispatcher.inflight_patches]
        dp_size = int(
            getattr(dp_dispatcher, "dp_size", len(patches_by_rank))
            or len(patches_by_rank)
        )
        alive = getattr(dp_dispatcher, "alive_ranks", None)
        if alive is None:
            alive_list = (
                list(range(len(patches_by_rank)))
                if getattr(dp_dispatcher, "all_ranks_alive", True)
                else []
            )
        else:
            alive_list = [r for r in alive if 0 <= r < len(patches_by_rank)]
        snap = {
            "inflight_patches": int(sum(patches_by_rank)),
            "min_rank_inflight_patches": int(
                min((patches_by_rank[r] for r in alive_list), default=0)
            ),
            "pending_requests": int(sum(dp_dispatcher.pending_counts)),
            "dp_size": dp_size,
            "alive_ranks": len(alive_list),
        }
    elif encoder_scheduler is not None:
        total = int(encoder_scheduler.inflight_patches)
        alive_ranks = 1 if encoder is not None else 0
        snap = {
            "inflight_patches": total,
            "min_rank_inflight_patches": total,
            "pending_requests": int(encoder_scheduler.pending_queue.qsize()),
            "dp_size": 1,
            "alive_ranks": alive_ranks,
        }
    else:
        snap = {
            "inflight_patches": 0,
            "min_rank_inflight_patches": 0,
            "pending_requests": 0,
            "dp_size": 0,
            "alive_ranks": 0,
        }
    snap.update(
        binary_inflight_items=_binary_ingress.items,
        binary_inflight_bytes=_binary_ingress.bytes,
        binary_max_bytes=_binary_ingress.max_bytes,
        binary_overload_total=_binary_ingress.rejections,
    )
    if include_pub and _load_publisher is not None and _load_publisher.port is not None:
        snap["load_pub_port"] = _load_publisher.port
        snap["load_pub_topic"] = _LOAD_PUB_TOPIC.decode()
    if (tb := _current_transfer_backend()) is not None:
        snap["encoder_transfer_backend"] = tb
    return snap


def _healthy_response() -> Response:
    # The body carries real load so the encoder router can calibrate on every
    # probe and discover the optional ZMQ load PUB port.
    return ORJSONResponse(content=_load_snapshot(), status_code=200)


def is_health_check_request(rid: Optional[str]) -> bool:
    return isinstance(rid, str) and rid.startswith(HEALTH_CHECK_RID_PREFIX)


@contextlib.asynccontextmanager
async def _lifespan(app: FastAPI):
    global _load_publisher, _binary_ingress
    _binary_ingress = MediaWindow.ingress(getattr(dp_dispatcher, "dp_size", 1))
    loop = asyncio.get_running_loop()
    try:
        bind_host = get_serving().host
    except Exception:
        bind_host = "0.0.0.0"
    pub = EncoderLoadPublisher(bind_host=bind_host)
    pub.start(loop)
    _load_publisher = pub

    if dp_dispatcher is not None:
        if hasattr(dp_dispatcher, "set_load_change_callback"):
            dp_dispatcher.set_load_change_callback(pub.notify)
        dp_dispatcher.start()
        try:
            yield
        finally:
            if hasattr(dp_dispatcher, "set_load_change_callback"):
                dp_dispatcher.set_load_change_callback(None)
            await pub.stop()
            if _load_publisher is pub:
                _load_publisher = None
        return

    if local_runtime is not None:
        if hasattr(local_runtime.scheduler, "set_load_change_callback"):
            local_runtime.scheduler.set_load_change_callback(pub.notify)
        local_runtime.start()
    elif encoder_scheduler is not None and hasattr(
        encoder_scheduler, "set_load_change_callback"
    ):
        encoder_scheduler.set_load_change_callback(pub.notify)
    try:
        yield
    finally:
        if local_runtime is not None:
            if hasattr(local_runtime.scheduler, "set_load_change_callback"):
                local_runtime.scheduler.set_load_change_callback(None)
            await local_runtime.stop()
        elif encoder_scheduler is not None and hasattr(
            encoder_scheduler, "set_load_change_callback"
        ):
            encoder_scheduler.set_load_change_callback(None)
        await pub.stop()
        if _load_publisher is pub:
            _load_publisher = None


app = FastAPI(lifespan=_lifespan, **fastapi_telemetry_disabled_kwargs())


_register_stop_event: Optional[threading.Event] = None
_register_thread: Optional[threading.Thread] = None


def _register_encoder_url_with_bootstrap(
    *,
    retry_interval: float = 5.0,
    max_retry_interval: float = 30.0,
    heartbeat_interval: float = 30.0,
    request_timeout: float = 5.0,
):
    """Asynchronously register and maintain heartbeat with each bootstrap URL.

    Spawns a daemon thread that retries each URL independently with bounded
    exponential backoff (never permanently giving up) and, once registered,
    sends periodic ``heartbeat=True`` registrations so restarted/scaled P
    nodes rediscover running encoders without reviving health-evicted ones.
    """
    global _register_stop_event, _register_thread

    host = get_serving().host
    if not host or host in ("0.0.0.0", "::"):
        host = get_local_ip_auto(get_serving().host)
    scheme = "https" if get_serving().ssl_certfile else "http"
    encoder_url = NetworkAddress(host, get_serving().port).to_url(scheme)
    bootstrap_urls = [u.rstrip("/") for u in get_disagg().encoder_register_urls if u]
    if not bootstrap_urls:
        return

    if _register_stop_event is not None:
        _register_stop_event.set()
    stop_event = threading.Event()
    _register_stop_event = stop_event

    def _try_register_once(bootstrap_url: str, heartbeat: bool) -> bool:
        payload = {"url": encoder_url}
        if heartbeat:
            payload["heartbeat"] = True
        try:
            resp = http_requests.post(
                f"{bootstrap_url}/register_encoder_url",
                json=payload,
                timeout=request_timeout,
            )
            if resp.status_code == 200:
                if not heartbeat:
                    logger.info(
                        f"Registered encoder URL '{encoder_url}' with bootstrap "
                        f"at {bootstrap_url}"
                    )
                return True
            logger.warning(
                f"Bootstrap {bootstrap_url} returned {resp.status_code}: {resp.text}"
            )
        except Exception as e:
            logger.debug(f"Register attempt to {bootstrap_url} failed: {e}")
        return False

    def _worker():
        state = {
            url: {
                "has_registered": False,
                "backoff": retry_interval,
                "next_at": 0.0,
                "failing": False,
            }
            for url in bootstrap_urls
        }
        while not stop_event.is_set():
            now = time.monotonic()
            for bootstrap_url, st in state.items():
                if stop_event.is_set():
                    break
                if now < st["next_at"]:
                    continue
                ok = _try_register_once(bootstrap_url, heartbeat=st["has_registered"])
                done_at = time.monotonic()
                if ok:
                    if st["failing"] and st["has_registered"]:
                        logger.info(
                            f"Re-established bootstrap heartbeat for '{encoder_url}' "
                            f"at {bootstrap_url}"
                        )
                    st["has_registered"] = True
                    st["failing"] = False
                    st["backoff"] = retry_interval
                    st["next_at"] = done_at + heartbeat_interval
                else:
                    if not st["failing"]:
                        logger.warning(
                            f"Bootstrap {bootstrap_url} unreachable for '{encoder_url}'; "
                            f"retrying with backoff up to {max_retry_interval:.0f}s."
                        )
                        st["failing"] = True
                    st["next_at"] = done_at + st["backoff"]
                    st["backoff"] = min(max_retry_interval, st["backoff"] * 2.0)
            next_wakeup = min(st["next_at"] for st in state.values())
            wait_s = max(0.0, next_wakeup - time.monotonic())
            if wait_s > 0 and stop_event.wait(wait_s):
                break

    _register_thread = threading.Thread(
        target=_worker, daemon=True, name="encoder-bootstrap-register"
    )
    _register_thread.start()


def _unregister_encoder_url_from_bootstrap():
    global _register_stop_event, _register_thread
    if _register_stop_event is not None:
        _register_stop_event.set()
    if _register_thread is not None and _register_thread.is_alive():
        _register_thread.join(timeout=1.0)
    _register_stop_event = None
    _register_thread = None

    host = get_serving().host
    if not host or host in ("0.0.0.0", "::"):
        host = get_local_ip_auto(get_serving().host)
    scheme = "https" if get_serving().ssl_certfile else "http"
    encoder_url = NetworkAddress(host, get_serving().port).to_url(scheme)
    payload = {"url": encoder_url}

    for bootstrap_url in get_disagg().encoder_register_urls:
        bootstrap_url = bootstrap_url.rstrip("/")
        try:
            resp = http_requests.delete(
                f"{bootstrap_url}/unregister_encoder_url",
                json=payload,
                timeout=2.0,
            )
            if resp.status_code == 200:
                logger.info(
                    f"Unregistered encoder URL '{encoder_url}' from "
                    f"bootstrap at {bootstrap_url}"
                )
            else:
                logger.warning(
                    f"Bootstrap {bootstrap_url} returned "
                    f"{resp.status_code} on unregister: {resp.text}"
                )
        except Exception as e:
            logger.debug(f"Unregister from {bootstrap_url} failed: {e}")


def launch_server(server_args: ServerArgs):
    global dp_dispatcher, encoder, encoder_scheduler, local_runtime, send_sockets

    configure_logger(server_args, prefix=" encode_server")
    publish(server_args, role="encoder")
    if get_parallel().num_dp_ranks > 1:
        dp_dispatcher = launch_dp_runtime(server_args)
        # runtime initializes multiprocess metrics before spawning;
        # HTTP only exposes their endpoint.
        if get_observability().enable_metrics:
            add_prometheus_middleware(app)
    else:
        local_runtime = launch_local_runtime(server_args)
        # Compatibility aliases for the existing HTTP request path. Runtime is
        # now the sole constructor and lifecycle owner of these objects.
        encoder = local_runtime.encoder
        encoder_scheduler = local_runtime.scheduler
        send_sockets = local_runtime.send_sockets
        if get_observability().enable_metrics:
            add_prometheus_middleware(app)

    # Register this encoder's URL with prefill server(s) if configured.
    if get_disagg().encoder_register_urls:
        import atexit

        _register_encoder_url_with_bootstrap()
        atexit.register(_unregister_encoder_url_from_bootstrap)

    uvicorn.run(app, host=get_serving().host, port=get_serving().port)


def _is_dp_error(result: dict) -> bool:
    return (
        result.get("_error") is not None
        or result.get("_error_code") is not None
        or result.get("_error_type") is not None
    )


def _dp_error_message(result: dict) -> str:
    return result.get("_error") or result.get("_error_type") or "unknown error"


def _summarise_dp_broadcast(results: List[dict]) -> Response:
    # Treat missing/None content as failure so a stuck rank doesn't hide
    # behind the others' "ok". Status = the most severe per-rank error code
    # (5xx beats 4xx) rather than a blanket 400, so a worker's 500/503/504
    # isn't misreported as a client error.
    msgs: List[str] = []
    error_codes: List[int] = []
    for r in results:
        content = r.get("content")
        if isinstance(content, dict) and not _is_dp_error(r):
            msgs.append(content.get("msg", ""))
            if not content.get("ok"):
                # Worker ran but reported a logical failure; no transport code,
                # so treat as a bad request (matches the non-DP profile path).
                error_codes.append(int(r.get("_error_code") or HTTPStatus.BAD_REQUEST))
        else:
            msgs.append(_dp_error_message(r))
            error_codes.append(
                int(r.get("_error_code") or HTTPStatus.INTERNAL_SERVER_ERROR)
            )
    status_code = 200 if not error_codes else max(error_codes)
    return Response(
        content="\n".join(msgs) + "\n",
        status_code=status_code,
    )


async def _drain_health_encode(
    health_encoder: MMEncoder, encode_task: asyncio.Task, req_id: str
):
    """Finish a dispatched TP probe before releasing its state and lock."""
    result = None
    cleanup_failed = False
    try:
        result = await asyncio.shield(encode_task)
    except Exception:
        logger.exception("Encoder health check failed for req_id=%s", req_id)
    finally:
        try:
            await asyncio.shield(health_encoder.release_request(req_id))
        except Exception:
            cleanup_failed = True
            logger.exception("Encoder health cleanup failed for req_id=%s", req_id)
        finally:
            health_encoder._encode_lock_acquired_monotonic = None
            health_encoder._encode_lock_first_seen_locked_monotonic = None
            health_encoder.encode_dispatch_lock.release()
    return None if cleanup_failed else result


async def _read_binary_request(raw_request: Request, limit: int) -> tuple[dict, int]:
    # Stream instead of Request.body(): do not cache a second full copy on
    # the ASGI request for the lifetime of a queued encode. Bound chunked
    # transfers and verify the declared size even outside an HTTP server.
    body = bytearray()
    async with asyncio.timeout(max(0.05, envs.SGLANG_ENCODER_ITEM_TIMEOUT_S.get())):
        async for chunk in raw_request.stream():
            if len(body) + len(chunk) > limit:
                raise ValueError("Media exceeds the request byte budget")
            body.extend(chunk)
    if "content-length" in raw_request.headers and len(body) != limit:
        raise ValueError("Incorrect Content-Length for binary media")
    request = unpack_encode_bin(body)
    return request, len(body)


@app.post("/encode_bin")
async def handle_encode_bin_request(raw_request: Request):
    """Admit before reading media; control paths never compete for these slots."""
    stage = stage_metrics.new_record()
    read_start = time.perf_counter() if stage is not None else 0.0
    try:
        # Unknown length reserves one worst-case request before the first read.
        declared = int(raw_request.headers.get("content-length", MAX_REQUEST_BYTES))
        if declared < 0 or declared > MAX_REQUEST_BYTES:
            raise ValueError("Media exceeds the request byte budget")
        async with _binary_ingress.reserve(declared, wait=False) as media:
            request, size = await _read_binary_request(raw_request, declared)
            if stage is not None:
                stage["e_body_read_ms"] = stage_metrics.ms(time.perf_counter() - read_start)
                stage["e_in_bytes"] = size
                request[stage_metrics.STAGE_KEY] = stage
            return await _handle_encode_request(request, media)
    except WindowFull:
        return ORJSONResponse(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            headers={OVERLOAD_HEADER: "1"},
            content={"error": "encoder_overloaded", "message": "Encoder ingress full"},
        )
    except asyncio.TimeoutError:
        return ORJSONResponse(
            status_code=HTTPStatus.GATEWAY_TIMEOUT,
            content={"status": "error", "message": "Encoder upload timed out"},
        )
    except ValueError as e:
        return ORJSONResponse(
            status_code=HTTPStatus.BAD_REQUEST,
            content={
                "status": "error",
                "message": str(e),
                "req_id": None,
            },
        )


def _finish_stage(request: dict, stage: Optional[dict], elapsed_s: float, content):
    """Close E's stage record; zmq backends return it to P as the response body."""
    if stage is None:
        return content
    stage.pop("e_t_handler", None)
    stage["e_handler_ms"] = stage_metrics.ms(elapsed_s)
    stage_metrics.emit(
        "e",
        {"req_id": request.get("req_id"), "patches": request.get("patch_count"), **stage},
        modality=str(request.get("modality", "image")).lower(),
    )
    return {"epd_stage": stage} if content is None else content


@app.post("/release")
async def handle_release_request(request: dict):
    """Best-effort early cancellation/release of an abandoned encode request."""
    req_id = request.get("req_id") if isinstance(request, dict) else None
    if not isinstance(req_id, str) or not req_id:
        return ORJSONResponse(
            status_code=HTTPStatus.BAD_REQUEST,
            content={"status": "error", "message": "missing or invalid req_id"},
        )
    released = False
    if dp_dispatcher is not None:
        released = dp_dispatcher.release(req_id)
    else:
        if encoder_scheduler is not None:
            released = encoder_scheduler.cancel_queued(req_id)
        if encoder is not None:
            try:
                await encoder.release_request(req_id)
            except Exception:
                logger.warning("Encoder /release cleanup failed for req_id=%s", req_id, exc_info=True)
    return ORJSONResponse(
        content={"status": "ok", "req_id": req_id, "released": released}
    )


@app.post("/encode")
async def handle_encode_request(request: dict):
    return await _handle_encode_request(request, None)


async def _handle_encode_request(request: dict, media: Optional[MediaReservation]):
    if err := validate_encode_request(
        request, transfer_backend=_current_transfer_backend()
    ):
        status_code = (
            HTTPStatus.MISDIRECTED_REQUEST
            if "--encoder-transfer-backend" in err
            else HTTPStatus.BAD_REQUEST
        )
        return ORJSONResponse(
            status_code=status_code,
            content={
                "status": "error",
                "message": err,
                "req_id": request.get("req_id"),
            },
        )
    req_id = request["req_id"]
    start_time = time.monotonic()
    time_stats_json = request.pop("time_stats_json", None)
    stage = stage_metrics.request_record(request)
    if stage is not None:
        # Wall clock: a DP worker on this host measures dispatch latency from it.
        stage["e_t_handler"] = time.time()
    if dp_dispatcher is not None:
        if time_stats_json:
            request = dict(request)
            request["time_stats_json"] = time_stats_json
        try:
            result = (
                await dp_dispatcher.dispatch(request, media=media)
                if media is not None
                else await dp_dispatcher.dispatch(request)
            )
        except MMError as e:
            # Surface MMError.code (503 when all workers dead) instead of
            # FastAPI's default 500.
            logger.error(f"DP dispatch refused req_id={req_id}: {e}")
            return ORJSONResponse(
                status_code=int(e.code),
                content={"status": "error", "message": str(e), "req_id": req_id},
            )
        if _is_dp_error(result):
            error_type = result.get("_error_type", "")
            err_msg = _dp_error_message(result)
            # `or` (not `dict.get(key, default)`) so explicit None falls back too.
            status_code = result.get("_error_code") or (
                HTTPStatus.BAD_REQUEST
                if error_type == "ValueError"
                else HTTPStatus.INTERNAL_SERVER_ERROR
            )
            logger.error(f"DP worker error for req_id={req_id}: {err_msg}")
            return ORJSONResponse(
                status_code=status_code,
                content={
                    "status": "error",
                    "message": err_msg,
                    "req_id": req_id,
                },
            )
        elapsed = time.monotonic() - start_time
        logger.info(
            f"[{req_id}] /encode completed in {elapsed:.3f}s, "
            f"modality={request.get('modality', 'image')}"
        )
        content = result.get("content")
        if stage is not None and isinstance(result.get("_epd_stage"), dict):
            stage.update(result["_epd_stage"])
        content = _finish_stage(request, stage, elapsed, content)
        return ORJSONResponse(content=content)

    try:
        if time_stats_json:
            request["time_stats_json"] = time_stats_json
        content = await execute_encode_pipeline(
            encoder,
            encoder_scheduler,
            request,
            send_sockets=send_sockets,
            media=media,
        )
        elapsed = time.monotonic() - start_time
        logger.info(
            f"[{req_id}] /encode completed in {elapsed:.3f}s, "
            f"modality={request.get('modality', 'image')}"
        )
        content = _finish_stage(request, stage, elapsed, content)
        return ORJSONResponse(content=content)
    except asyncio.TimeoutError:
        return ORJSONResponse(
            status_code=HTTPStatus.GATEWAY_TIMEOUT,
            content={
                "status": "error",
                "message": "encoder batch timed out",
                "req_id": req_id,
            },
        )
    except MMError as e:
        return ORJSONResponse(
            status_code=int(e.code),
            content={"status": "error", "message": str(e), "req_id": req_id},
        )
    except Exception as e:
        error_msg = str(e)
        logger.error(f"Unexpected error in encoder logic for {req_id}: {error_msg}")
        return ORJSONResponse(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            content={
                "status": "error",
                "message": error_msg,
                "req_id": req_id,
            },
        )


@app.post("/send")
async def handle_send_request(request: dict):
    """Mooncake-only: drive the RDMA push of a staged embedding. The zmq
    backends deliver embeddings inline during /encode and never call /send."""
    req_id = request["req_id"]
    if dp_dispatcher is not None:
        try:
            result = await dp_dispatcher.dispatch_send(request)
        except MMError as e:
            logger.error(f"DP dispatch_send refused req_id={req_id}: {e}")
            return Response(
                content=f"Encoder DP worker send error: {e}",
                status_code=int(e.code),
            )
        if _is_dp_error(result):
            err_msg = _dp_error_message(result)
            status_code = result.get("_error_code") or int(
                HTTPStatus.INTERNAL_SERVER_ERROR
            )
            logger.error(f"DP worker send error for req_id={req_id}: {err_msg}")
            return Response(
                content=f"Encoder DP worker send error: {err_msg}",
                status_code=status_code,
            )
        return ORJSONResponse(content=result.get("content"))
    try:
        sent = await send_staged_embedding(
            encoder,
            request,
            # A pre-refcount decoder may have sibling ranks still to send.
            release_without_count=False,
        )
    except Exception as error:
        logger.error("Mooncake send failed for req_id=%s: %s", req_id, error)
        return ORJSONResponse(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            content={
                "status": "error",
                "message": str(error),
                "req_id": req_id,
            },
        )
    if not sent:
        # No transfer happened: fail fast rather than 200 + a phantom count.
        return ORJSONResponse(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            content={
                "status": "error",
                "message": f"no staged embedding for req_id={req_id} (already released)",
                "req_id": req_id,
            },
        )
    return ORJSONResponse(content=None)


@app.post("/scheduler_receive_meta_data")
async def handle_scheduler_receive_meta_data(request: dict):
    """Decoder pull endpoint for the per-part encode metadata. Blocks until the
    encode publishes its sizes, so a pull that beats the encode simply waits."""
    req_id = request["req_id"]
    if dp_dispatcher is not None:
        try:
            result = await dp_dispatcher.dispatch_wait_metadata(request)
        except MMError as e:
            return ORJSONResponse(
                status_code=int(e.code),
                content={"status": "error", "message": str(e), "req_id": req_id},
            )
        if _is_dp_error(result):
            return ORJSONResponse(
                status_code=result.get("_error_code")
                or int(HTTPStatus.INTERNAL_SERVER_ERROR),
                content={
                    "status": "error",
                    "message": _dp_error_message(result),
                    "req_id": req_id,
                },
            )
        meta = result.get("content")
    else:
        try:
            meta = await server_module.meta_registry.wait(req_id)
        except asyncio.TimeoutError:
            logger.error(f"[{req_id}] /scheduler_receive_meta_data timed out")
            return ORJSONResponse(
                status_code=HTTPStatus.GATEWAY_TIMEOUT,
                content={
                    "status": "error",
                    "message": "encode metadata not ready",
                    "req_id": req_id,
                },
            )
    if meta is None or meta.get("error") is not None:
        message = meta["error"] if meta else "encode metadata missing"
        return ORJSONResponse(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            content={"status": "error", "message": message, "req_id": req_id},
        )
    return ORJSONResponse(
        content={
            "req_id": req_id,
            "part_idx": request["part_idx"],
            "embedding_size": meta["embedding_size"],
            "embedding_len": meta["embedding_len"],
            "embedding_dim": meta["embedding_dim"],
        }
    )


@app.post("/scheduler_receive_url")
async def handle_scheduler_receive_url_request(request: dict):
    if dp_dispatcher is not None:
        try:
            result = await dp_dispatcher.dispatch_register_destinations(request)
        except MMError as e:
            return ORJSONResponse(
                status_code=int(e.code),
                content={
                    "status": "error",
                    "message": str(e),
                    "req_id": request["req_id"],
                },
            )
        if _is_dp_error(result):
            return ORJSONResponse(
                status_code=result.get("_error_code")
                or int(HTTPStatus.INTERNAL_SERVER_ERROR),
                content={
                    "status": "error",
                    "message": _dp_error_message(result),
                    "req_id": request["req_id"],
                },
            )
        return ORJSONResponse(content=None)
    if encoder is None:
        return ORJSONResponse(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            content={
                "status": "error",
                "message": "encoder not ready",
                "req_id": request["req_id"],
            },
        )
    try:
        await encoder.register_embedding_destinations(
            request["req_id"],
            request["receive_count"],
            [request["receive_url"]],
        )
    except MMError as e:
        return ORJSONResponse(
            status_code=int(e.code),
            content={
                "status": "error",
                "message": str(e),
                "req_id": request["req_id"],
            },
        )
    return ORJSONResponse(content=None)


async def _probe_dp_health(dispatcher: DPDispatcher) -> bool:
    """Run one shared DP health probe and cache positive outcomes briefly."""
    global _health_cache_ok_until, _health_cache_dispatcher
    global _health_inflight_task, _health_inflight_dispatcher
    try:
        if hasattr(dispatcher, "select_health_probe_ranks"):
            probe_ranks, wedged_ranks = dispatcher.select_health_probe_ranks()
            if wedged_ranks:
                logger.error(
                    "Encoder DP health check failed: rank(s) %s stalled past "
                    "encode hang budget without forward progress",
                    wedged_ranks,
                )
                if _health_cache_dispatcher is dispatcher:
                    _health_cache_ok_until = 0.0
                return False
            if not probe_ranks:
                ok = dispatcher.all_ranks_alive
                if ok:
                    _health_cache_dispatcher = dispatcher
                    _health_cache_ok_until = time.monotonic() + _HEALTH_CACHE_TTL_S
                elif _health_cache_dispatcher is dispatcher:
                    _health_cache_ok_until = 0.0
                return ok
            results = await dispatcher.broadcast(
                {"_dp_type": "health_encode"},
                timeout=HEALTH_CHECK_TIMEOUT,
                ranks=probe_ranks,
            )
        else:
            results = await dispatcher.broadcast(
                {"_dp_type": "health_encode"},
                timeout=HEALTH_CHECK_TIMEOUT,
            )
        ok = dispatcher.all_ranks_alive and not any(_is_dp_error(r) for r in results)
        if ok:
            _health_cache_dispatcher = dispatcher
            _health_cache_ok_until = time.monotonic() + _HEALTH_CACHE_TTL_S
        elif _health_cache_dispatcher is dispatcher:
            _health_cache_ok_until = 0.0
        return ok
    except MMError:
        if _health_cache_dispatcher is dispatcher:
            _health_cache_ok_until = 0.0
        return False
    except Exception:
        logger.exception("Encoder DP health probe failed unexpectedly")
        if _health_cache_dispatcher is dispatcher:
            _health_cache_ok_until = 0.0
        return False
    finally:
        if _health_inflight_dispatcher is dispatcher:
            _health_inflight_task = None
            _health_inflight_dispatcher = None


@app.get("/load")
async def get_load():
    """Lightweight pure-memory live encoder load snapshot (zero GPU work)."""
    if dp_dispatcher is not None:
        if not dp_dispatcher.all_ranks_alive:
            return ORJSONResponse(content=_load_snapshot(), status_code=503)
        return ORJSONResponse(content=_load_snapshot(), status_code=200)
    if encoder is None:
        return Response(status_code=503)
    try:
        check_encoder_busy_or_wedged(encoder, sched=encoder_scheduler)
    except MMError:
        return Response(status_code=503)
    return ORJSONResponse(content=_load_snapshot(), status_code=200)


@app.get("/health")
@app.get("/health_generate")
async def health_generate():
    """
    Health check endpoint for the encoder server.
    Performs a dummy encode to verify the encoder is functional.
    Returns 200 if the encoder is healthy, 503 otherwise.
    """
    global _health_cache_ok_until
    global _health_inflight_task, _health_inflight_dispatcher
    if dp_dispatcher is not None:
        # Strict: any dead (exited) rank fails health immediately — never masked
        # by the positive TTL cache.
        if not dp_dispatcher.all_ranks_alive:
            if _health_cache_dispatcher is dp_dispatcher:
                _health_cache_ok_until = 0.0
            return Response(status_code=503)
        if (
            _health_cache_dispatcher is dp_dispatcher
            and time.monotonic() < _health_cache_ok_until
        ):
            return _healthy_response()
        # Process-liveness (proc.sentinel) can't see a worker that's alive but
        # wedged (hung GPU / NCCL deadlock / stalled ZMQ). Coalesce concurrent
        # probes via singleflight into one broadcast across all ranks.
        loop = asyncio.get_running_loop()
        task = _health_inflight_task
        if (
            task is None
            or task.done()
            or _health_inflight_dispatcher is not dp_dispatcher
            or task.get_loop() is not loop
        ):
            task = asyncio.create_task(_probe_dp_health(dp_dispatcher))
            _health_inflight_task = task
            _health_inflight_dispatcher = dp_dispatcher
        ok = await asyncio.shield(task)
        if not ok or not dp_dispatcher.all_ranks_alive:
            if _health_cache_dispatcher is dp_dispatcher:
                _health_cache_ok_until = 0.0
            return Response(status_code=503)
        return _healthy_response()
    if encoder is None:
        return Response(status_code=503)

    # Non-blocking busy/hang check before touching encode_dispatch_lock so
    # active video/image encodes never stall /health while wedged GPUs still
    # fail with 503.
    try:
        if check_encoder_busy_or_wedged(encoder, sched=encoder_scheduler):
            return _healthy_response()
    except MMError as e:
        logger.error(f"Encoder health check failed: {e}")
        return Response(status_code=503)

    # Pick the first available modality for the dummy encode
    if encoder.supports_modality(Modality.IMAGE):
        mm_items = [f"data:image/png;base64,{MINIMUM_PNG_PICTURE_BASE64}"]
        modality = Modality.IMAGE
    elif encoder.supports_modality(Modality.AUDIO):
        mm_items = [f"data:audio/wav;base64,{MINIMUM_WAV_SILENCE_BASE64}"]
        modality = Modality.AUDIO
    else:
        # No processor available, fall back to liveness check only
        return _healthy_response()

    # uuid keeps rids unique across workers; a bare time.time() can collide.
    req_id = f"{HEALTH_CHECK_RID_PREFIX}_{uuid.uuid4().hex}"
    owns_dispatch_lock = False
    try:
        dummy_request = {
            "mm_items": mm_items,
            "modality": modality.name,
            "req_id": req_id,
            "num_parts": 1,
            "part_idx": 0,
        }

        # A health encode participates in the same TP collectives as a real
        # request. Serialize its broadcast and rank-0 forward with every other
        # collective dispatch, then recheck whether traffic made the probe
        # unnecessary while it waited for the lock.
        await encoder.encode_dispatch_lock.acquire()
        encoder._encode_lock_acquired_monotonic = time.monotonic()
        encoder._encode_lock_first_seen_locked_monotonic = None
        owns_dispatch_lock = True
        if encoder.has_pending_embeddings():
            return _healthy_response()
        for socket in send_sockets:
            sock_send(socket, wrap_as_pickle(dummy_request))

        encode_task = asyncio.create_task(
            encoder.encode(
                mm_items=mm_items,
                modality=modality,
                req_id=req_id,
                num_parts=1,
                part_idx=0,
            )
        )
        drain_task = asyncio.create_task(
            _drain_health_encode(encoder, encode_task, req_id)
        )
        # The drain task now owns the lock and request state. A probe timeout or
        # client disconnect must not let a later request overtake its TP work.
        owns_dispatch_lock = False
        result = await asyncio.wait_for(
            asyncio.shield(drain_task),
            timeout=HEALTH_CHECK_TIMEOUT,
        )

        if result is None:
            return Response(status_code=503)
        _, _, _, error_msg, _ = result

        if error_msg:
            logger.error(f"Encoder health check failed: {error_msg}")
            return Response(status_code=503)

        return _healthy_response()

    except asyncio.TimeoutError:
        logger.error(f"Encoder health check timed out after {HEALTH_CHECK_TIMEOUT}s")
        return Response(status_code=503)
    except Exception as e:
        logger.error(f"Encoder health check failed: {e}")
        return Response(status_code=503)
    finally:
        if owns_dispatch_lock:
            encoder._encode_lock_acquired_monotonic = None
            encoder._encode_lock_first_seen_locked_monotonic = None
            encoder.encode_dispatch_lock.release()


@app.api_route("/start_profile", methods=["GET", "POST"])
async def start_profile_async(obj: Annotated[Optional[ProfileReq], Body()] = None):
    if dp_dispatcher is not None:
        if obj is not None:
            obj.req_type = ProfileReqType.START_PROFILE
        try:
            results = await dp_dispatcher.broadcast(
                {"_dp_type": "start_profile", "profile_req": obj}
            )
        except MMError as e:
            return Response(content=f"{e}\n", status_code=int(e.code))
        return _summarise_dp_broadcast(results)
    if encoder is None:
        return Response(content="encoder not ready\n", status_code=503)
    req = obj or ProfileReq()
    req.req_type = ProfileReqType.START_PROFILE
    for socket in send_sockets:
        sock_send(socket, req)
    if encoder.profiler is None:
        encoder.profiler = EncoderProfiler(encoder.rank)
    ok, msg = encoder.profiler.start(req)
    if ok:
        detail = (
            f"Start profiling. output_dir={encoder.profiler.output_dir} "
            f"profile_id={encoder.profiler.profile_id}\n"
        )
        return Response(content=detail, status_code=200)
    return Response(
        content=(msg or "Start profiling failed.\n"), status_code=HTTPStatus.BAD_REQUEST
    )


@app.api_route("/stop_profile", methods=["GET", "POST"])
async def stop_profile_async():
    if dp_dispatcher is not None:
        try:
            results = await dp_dispatcher.broadcast({"_dp_type": "stop_profile"})
        except MMError as e:
            return Response(content=f"{e}\n", status_code=int(e.code))
        return _summarise_dp_broadcast(results)
    if encoder is None:
        return Response(content="encoder not ready\n", status_code=503)
    if encoder.profiler is None:
        return Response(
            content="profiling not initialized\n", status_code=HTTPStatus.BAD_REQUEST
        )
    req = ProfileReq(req_type=ProfileReqType.STOP_PROFILE)
    for socket in send_sockets:
        sock_send(socket, req)
    ok, msg = encoder.profiler.stop()
    if ok:
        return Response(content="Stop profiling.\n", status_code=200)
    return Response(
        content=(msg or "Stop profiling failed.\n"), status_code=HTTPStatus.BAD_REQUEST
    )
