"""Protocol-neutral runtime for the EPD encoder server.

The current runtime keeps :class:`EncoderScheduler` and the rank-0
:class:`server.MMEncoder` in the same process.  It also owns HTTP's
existing DP replica processes and dispatch plumbing so another transport can
reuse that backend topology without importing the HTTP server.
"""

import asyncio
import atexit
import contextlib
import logging
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
import uuid
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import zmq
import zmq.asyncio

import sglang.srt.disaggregation.encoder.server as server_module
from sglang.srt.disaggregation.encoder import stage_metrics
from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.disaggregation.encoder.flow_control import MediaReservation
from sglang.srt.disaggregation.encoder.server import (
    ENCODER_MAX_BATCH_SIZE,
    ENCODER_MAX_BATCH_SIZE_EXPLICIT,
    EncoderCancelledError,
    EncoderProfiler,
    MMEncoder,
    MMError,
    await_task_completion_on_cancel,
    launch_encoder,
)
from sglang.srt.disaggregation.encoder.wire import extract_expected_grid_thws
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    ProfileReq,
    ProfileReqType,
    async_sock_recv,
    async_sock_send,
    sock_send,
    wrap_as_pickle,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.observability.metrics_collector import EncoderMetricsCollector
from sglang.srt.observability.req_time_stats import EncoderReqTimeStats
from sglang.srt.observability.trace import (
    process_tracing_init,
    trace_set_thread_info,
)
from sglang.srt.runtime_context import (
    get_device,
    get_observability,
    get_parallel,
    get_serving,
    publish,
)
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.utils import configure_logger, random_uuid, set_prometheus_multiproc_dir
from sglang.srt.utils.common import maybe_reindex_device_id
from sglang.srt.utils.network import NetworkAddress, get_free_port, get_zmq_socket

logger = logging.getLogger(__name__)


class _DuplicateRequest(server_module.BadRequestError):
    """No ownership of the original request's metadata or embedding."""


class PendingRequest:
    __slots__ = (
        "req_id",
        "request",
        "future",
        "submit_time",
        "patch_count",
        "media",
        "executing",
        "released",
        "_queue_seq",
    )

    def __init__(
        self, request: dict, loop: asyncio.AbstractEventLoop, patch_count: int = 0
    ):
        self.req_id: Optional[str] = request.get("req_id")
        self.request: Optional[dict] = request
        self.future: asyncio.Future = loop.create_future()
        self.submit_time = time.time()
        self.patch_count = max(0, int(patch_count))
        self.media: Optional[MediaReservation] = None
        self.executing = False
        self.released = False
        self._queue_seq: Optional[int] = None


class _CancellablePendingQueue:
    """FIFO queue for EncoderScheduler supporting O(1) removal on cancellation.

    Exposes the subset of ``asyncio.Queue`` methods used by ``EncoderScheduler``,
    ``http_server``, and unit tests (``put``, ``put_nowait``, ``get``,
    ``get_nowait``, ``qsize``, ``empty``), while letting ``cancel_queued()``
    drop cancelled requests immediately without waiting for the batch worker.
    """

    def __init__(self) -> None:
        self._items: OrderedDict[int, PendingRequest] = OrderedDict()
        self._seq: int = 0
        self._has_items = asyncio.Event()

    async def put(self, item: PendingRequest) -> None:
        self.put_nowait(item)

    def put_nowait(self, item: PendingRequest) -> None:
        seq = self._seq
        self._seq += 1
        item._queue_seq = seq
        self._items[seq] = item
        self._has_items.set()

    def remove(self, item: PendingRequest) -> bool:
        seq = getattr(item, "_queue_seq", None)
        if seq is None:
            return False
        removed = self._items.pop(seq, None)
        item._queue_seq = None
        if not self._items:
            self._has_items.clear()
        return removed is not None

    async def get(self) -> PendingRequest:
        while not self._items:
            self._has_items.clear()
            await self._has_items.wait()
        _seq, item = self._items.popitem(last=False)
        item._queue_seq = None
        if not self._items:
            self._has_items.clear()
        return item

    def get_nowait(self) -> PendingRequest:
        if not self._items:
            raise asyncio.QueueEmpty()
        _seq, item = self._items.popitem(last=False)
        item._queue_seq = None
        if not self._items:
            self._has_items.clear()
        return item

    def qsize(self) -> int:
        return len(self._items)

    def empty(self) -> bool:
        return not self._items


def _is_error_envelope(msg: Any) -> bool:
    """Return True when a DP worker result envelope represents an error.

    Checks structured error presence (including empty-string TimeoutError
    messages where ``bool(msg.get("_error"))`` would falsely evaluate False).
    """
    if not isinstance(msg, dict):
        return False
    return (
        msg.get("_error") is not None
        or msg.get("_error_code") is not None
        or msg.get("_error_type") is not None
    )


_DEFAULT_ITEM_PATCHES = 1024


def estimate_request_patch_count(request: dict) -> int:
    """Estimate total ViT input patches P = sum(T * H * W) for an encode request."""
    explicit = request.get("patch_count")
    if (
        isinstance(explicit, (int, float))
        and not isinstance(explicit, bool)
        and math.isfinite(explicit)
        and explicit > 0
    ):
        return int(explicit)

    _, patch_sum = extract_expected_grid_thws(request)
    if patch_sum > 0:
        return patch_sum

    mm_items = request.get("mm_items")
    if isinstance(mm_items, list) and mm_items:
        return _DEFAULT_ITEM_PATCHES * len(mm_items)
    return _DEFAULT_ITEM_PATCHES


def compute_encoder_timeout(
    *,
    max_timeout: Optional[float] = None,
    client_timeout_s: Optional[float] = None,
) -> float:
    """Fixed per-item encode timeout bounded by server and client caps."""
    timeout = float(envs.SGLANG_ENCODER_ITEM_TIMEOUT_S.get())
    if max_timeout is not None:
        timeout = min(timeout, float(max_timeout))
    if (
        isinstance(client_timeout_s, (int, float))
        and not isinstance(client_timeout_s, bool)
        and math.isfinite(client_timeout_s)
        and client_timeout_s > 0
    ):
        timeout = min(timeout, float(client_timeout_s) + 1.0)
    return max(0.05, timeout)


def _encoder_lock_hang_budget_s() -> float:
    """Maximum time ``encode_dispatch_lock`` may be held before health marks it wedged."""
    return max(30.0, float(envs.SGLANG_ENCODER_ITEM_TIMEOUT_S.get()))


@contextlib.asynccontextmanager
async def _hold_encode_dispatch_lock(enc: MMEncoder):
    """Acquire ``enc.encode_dispatch_lock`` while recording monotonic hold start."""
    await enc.encode_dispatch_lock.acquire()
    enc._encode_lock_acquired_monotonic = time.monotonic()
    enc._encode_lock_first_seen_locked_monotonic = None
    try:
        yield
    finally:
        enc._encode_lock_acquired_monotonic = None
        enc._encode_lock_first_seen_locked_monotonic = None
        enc.encode_dispatch_lock.release()


def check_encoder_busy_or_wedged(
    enc: MMEncoder,
    sched: Optional["EncoderScheduler"] = None,
) -> bool:
    """Non-blocking busy/hang probe for ``/health`` and ``_dp_worker_health_encode``.

    Returns ``True`` when the encoder is actively serving traffic within its
    normal encode budget (caller should report healthy immediately without
    blocking on ``encode_dispatch_lock`` or touching the GPU), ``False`` when
    idle (caller should run a tiny dummy encode), or raises :class:`MMError`
    when ``encode_dispatch_lock`` has been held past the hang budget (wedged
    GPU / deadlock) or the scheduler worker task has exited.
    """
    now = time.monotonic()
    budget_s = _encoder_lock_hang_budget_s()
    if enc.encode_dispatch_lock.locked():
        acquired_at = getattr(enc, "_encode_lock_acquired_monotonic", None)
        if acquired_at is not None:
            held_s = now - acquired_at
        else:
            first_seen = getattr(enc, "_encode_lock_first_seen_locked_monotonic", None)
            if first_seen is None:
                enc._encode_lock_first_seen_locked_monotonic = now
                held_s = 0.0
            else:
                held_s = now - first_seen
        if held_s >= budget_s:
            raise MMError(
                f"encoder dispatch lock wedged for {held_s:.1f}s "
                f"(budget={budget_s:.1f}s)",
                code=HTTPStatus.SERVICE_UNAVAILABLE,
            )
        return True

    if getattr(enc, "_encode_lock_first_seen_locked_monotonic", None) is not None:
        enc._encode_lock_first_seen_locked_monotonic = None

    if sched is not None:
        worker_task = getattr(sched, "_worker_task", None)
        if worker_task is not None and worker_task.done():
            raise MMError(
                "encoder scheduler worker exited",
                code=HTTPStatus.SERVICE_UNAVAILABLE,
            )

    if enc.has_pending_embeddings():
        return True

    if sched is not None and (
        sched.inflight_patches > 0 or not sched.pending_queue.empty()
    ):
        return True

    return False


# VIDEO is scheduled through EncoderScheduler too (for GPU lock serialization,
# fixed per-item timeout, and early queued cancellation), but never
# fused across requests because per-video preprocess kwargs vary.
_BATCHABLE_MODALITIES = {Modality.IMAGE, Modality.AUDIO}
_SCHEDULABLE_MODALITIES = {Modality.IMAGE, Modality.AUDIO, Modality.VIDEO}
_KIMI_K3_DEFAULT_ENCODER_MAX_BATCH_SIZE = 2
_DP_RELEASE_AFTER_ENCODE = "release_after_encode"
_DP_RELEASE_ACK = "release_ack"
_DP_WORKER_RECENT_REQ_CAP = 4096
# Lightweight control / follow-up DP messages that share recv_sock with encode
# requests and must never wait behind the encode inflight_sem gate.
_DP_CONTROL_TYPES = frozenset(
    {
        "health_encode",
        "start_profile",
        "stop_profile",
        "register_destinations",
        "wait_metadata",
        "send",
    }
)


def _has_mm_leaf(items) -> bool:
    if items is None:
        return False
    if isinstance(items, (list, tuple)):
        return any(_has_mm_leaf(item) for item in items)
    if isinstance(items, (bytes, bytearray, memoryview)):
        return len(items) > 0
    if isinstance(items, str):
        return len(items) > 0
    if isinstance(items, dict):
        if not items:
            return False
        if "bytes" in items:
            raw = items["bytes"]
            return isinstance(raw, (bytes, bytearray, memoryview)) and len(raw) > 0
        if "url" in items:
            url = items["url"]
            return url is not None and (
                not isinstance(url, (str, bytes, bytearray, memoryview))
                or len(url) > 0
            )
        return True
    return True


def validate_encode_request(
    request: dict,
    *,
    transfer_backend: Optional[str] = None,
) -> Optional[str]:
    """Return a client-facing error before an encode request is dispatched."""
    if not isinstance(request, dict):
        return f"request is not a dict: {type(request).__name__}"

    req_id = request.get("req_id")
    if not isinstance(req_id, str) or not req_id:
        return "missing or invalid req_id"

    modality = request.get("modality")
    if not isinstance(modality, str):
        return "missing or invalid modality"
    try:
        Modality.from_str(modality)
    except ValueError:
        return f"unsupported modality: {modality}"

    mm_items = request.get("mm_items")
    if mm_items is None or not _has_mm_leaf(mm_items):
        return "missing or empty mm_items"

    num_parts = request.get("num_parts")
    part_idx = request.get("part_idx")
    if not isinstance(num_parts, int) or isinstance(num_parts, bool) or num_parts <= 0:
        return "num_parts must be a positive integer"
    if (
        not isinstance(part_idx, int)
        or isinstance(part_idx, bool)
        or part_idx < 0
        or part_idx >= num_parts
    ):
        return f"part_idx must be in [0, {num_parts})"

    hashes = request.get("hashes")
    if hashes is not None and not isinstance(hashes, (list, tuple, str, int, bytes)):
        return f"hashes must be list/scalar, got {type(hashes).__name__}"

    if "patch_count" in request and request["patch_count"] is not None:
        patch_count = request["patch_count"]
        if (
            isinstance(patch_count, bool)
            or not isinstance(patch_count, (int, float))
            or not math.isfinite(patch_count)
            or patch_count <= 0
        ):
            return f"patch_count must be a positive finite number, got {patch_count!r}"

    if "timeout_s" in request and request["timeout_s"] is not None:
        timeout_s = request["timeout_s"]
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            return f"timeout_s must be a positive finite number, got {timeout_s!r}"

    if transfer_backend == "zmq_to_tokenizer":
        if "embedding_port" in request:
            embedding_port = request["embedding_port"]
            if (
                not isinstance(embedding_port, int)
                or isinstance(embedding_port, bool)
                or embedding_port <= 0
            ):
                return (
                    "embedding_port must be a positive integer for "
                    "--encoder-transfer-backend zmq_to_tokenizer "
                    "(check prefill/encoder --encoder-transfer-backend match)"
                )
    elif transfer_backend == "zmq_to_scheduler":
        embedding_port = request.get("embedding_port")
        if embedding_port is not None and (
            not isinstance(embedding_port, list)
            or not all(
                isinstance(p, int) and not isinstance(p, bool) and p > 0
                for p in embedding_port
            )
        ):
            return (
                "embedding_port must be null or a list of positive integers for "
                f"--encoder-transfer-backend zmq_to_scheduler, got {type(embedding_port).__name__} "
                "(prefill and encoder must use matching --encoder-transfer-backend, "
                "e.g. --encoder-transfer-backend zmq_to_tokenizer on both)"
            )

    try:
        extract_expected_grid_thws(request, strict=True)
    except ValueError as exc:
        return str(exc)

    return None


def _resolve_encoder_batch_policy(
    model_type: str,
    configured_max_batch_size: int,
    max_batch_size_is_explicit: bool,
) -> Tuple[int, bool]:
    """Return effective batch size and same-turn coalescing policy."""
    max_batch_size = max(1, int(configured_max_batch_size))
    coalesce_same_turn = model_type in ("kimi_k3", "kimi_k31")
    if coalesce_same_turn and not max_batch_size_is_explicit:
        max_batch_size = min(max_batch_size, _KIMI_K3_DEFAULT_ENCODER_MAX_BATCH_SIZE)
    return max_batch_size, coalesce_same_turn


# Minimal 32x32 black PNG for health check dummy encode
MINIMUM_PNG_PICTURE_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAYAAABzenr0AAAACXBIWXMAAA7EAAAOxAGVKw4bAAAAbUlEQVRYhe3VsQ2AMAxE0Y/lIgNQULD/OqyCMgCihCKSG4yRuKuiNH6JLsoEbMACOGBcua9HOR7Y6w6swBwMy0qLTpkeI77qdEBpBFAHBBDAGH8WrwJKI4AAegUCfAKgEgpQDvh3CR3oQCuav58qlAw73kKCSgAAAABJRU5ErkJggg=="

# Minimal WAV: 16kHz mono 16-bit PCM, 160 samples (0.01s) of silence
MINIMUM_WAV_SILENCE_BASE64 = "UklGRmQBAABXQVZFZm10IBAAAAABAAEAgD4AAAB9AAACABAAZGF0YUABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=="


class EncoderScheduler:
    """Aggregate concurrent /encode requests into bounded batches and serialize GPU work."""

    def __init__(
        self,
        encoder: "MMEncoder",
        send_sockets: List[zmq.Socket],
        max_batch_size: int,
        coalesce_same_turn: bool = False,
        request_timeout: float = server_module.ENCODER_REQ_TIMEOUT,
    ):
        self.encoder = encoder
        self.send_sockets = send_sockets
        self.max_batch_size = max(1, int(max_batch_size))
        self.coalesce_same_turn = bool(coalesce_same_turn)
        self.request_timeout = max(1.0, float(request_timeout))
        self.pending_queue: _CancellablePendingQueue = _CancellablePendingQueue()
        self._pending_by_req_id: Dict[str, PendingRequest] = {}
        self._executing_events: Dict[str, asyncio.Event] = {}
        self.inflight_patches: int = 0
        self._worker_task: Optional[asyncio.Task] = None
        self._load_change_cb: Optional[Callable[[], None]] = None

    def set_load_change_callback(self, cb: Optional[Callable[[], None]]) -> None:
        self._load_change_cb = cb

    def _notify_load_changed(self) -> None:
        cb = getattr(self, "_load_change_cb", None)
        if cb is not None:
            try:
                cb()
            except Exception:
                logger.debug("EncoderScheduler load callback failed", exc_info=True)

    def start(self) -> None:
        if self._worker_task is None:
            self._worker_task = asyncio.create_task(self._batch_worker())
            logger.info(
                "EncoderScheduler started with "
                f"max_batch_size={self.max_batch_size}, "
                f"coalesce_same_turn={self.coalesce_same_turn}"
            )

    def _release_pending(
        self, pending: PendingRequest, *, discard_payload: bool = False
    ) -> None:
        """Detach scheduler references without consuming the caller's request."""
        if pending.released:
            return
        pending.released = True
        self.pending_queue.remove(pending)
        if discard_payload and pending.request is not None:
            # Only abandoned callers may lose media before their frames unwind.
            # The same dict drives ZMQ delivery and Mooncake metadata after submit.
            pending.request.pop("mm_items", None)
            pending.request.pop("hashes", None)
        pending.request = None
        if pending.media is not None:
            pending.media.release()
            pending.media = None
        self._untrack_queued(pending)
        self.inflight_patches = max(0, self.inflight_patches - pending.patch_count)
        self._notify_load_changed()

    def _untrack_queued(self, pending: PendingRequest) -> None:
        """Stop accepting queued cancellations once dispatched or retired."""
        req_id = pending.req_id
        if req_id and self._pending_by_req_id.get(req_id) is pending:
            self._pending_by_req_id.pop(req_id, None)

    def _abort_if_abandoned(self, pending: PendingRequest) -> bool:
        """Cancel a queued request if the caller already released/abandoned it."""
        req_id = pending.req_id
        if req_id and req_id in getattr(self.encoder, "abandoned_req_ids", ()):
            self._release_pending(pending, discard_payload=True)
            if not pending.future.done():
                pending.future.set_exception(EncoderCancelledError(req_id=req_id))
            return True
        return False

    def cancel_queued(self, req_id: str) -> bool:
        """Cancel a request still waiting in pending_queue so it skips ViT work."""
        pending = self._pending_by_req_id.get(req_id)
        if pending is None or pending.future.done():
            return False
        self._release_pending(pending, discard_payload=True)
        pending.future.set_exception(EncoderCancelledError(req_id=req_id))
        return True

    def is_executing(self, req_id: Optional[str]) -> bool:
        """Return True while the request is inside an active dispatch/GPU batch."""
        return bool(req_id and req_id in self._executing_events)

    async def wait_execution_finished(self, req_id: str) -> None:
        """Wait until an in-flight batch containing ``req_id`` finishes GPU work."""
        ev = self._executing_events.get(req_id)
        if ev is not None:
            await ev.wait()

    def _begin_executing(self, requests: List[PendingRequest]) -> Optional[asyncio.Event]:
        if not requests:
            return None
        ev = asyncio.Event()
        for p in requests:
            p.executing = True
            req_id = p.req_id
            if req_id:
                self._executing_events[req_id] = ev
        return ev

    def _end_executing(
        self, requests: List[PendingRequest], ev: Optional[asyncio.Event]
    ) -> None:
        for p in requests:
            p.executing = False
            req_id = p.req_id
            if req_id and self._executing_events.get(req_id) is ev:
                self._executing_events.pop(req_id, None)
            # If the caller already timed out or cancelled while GPU execution
            # held the dispatch lock, _release_pending was deferred until now.
            if p.future.done():
                self._release_pending(p, discard_payload=p.future.cancelled())
        if ev is not None:
            ev.set()

    async def stop(self) -> None:
        if self._worker_task is not None:
            self._worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker_task
            self._worker_task = None
        # Reject any requests still queued so their HTTP handlers don't hang.
        while True:
            try:
                pending = self.pending_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            self._release_pending(pending, discard_payload=True)
            if not pending.future.done():
                pending.future.set_exception(RuntimeError("EncoderScheduler stopped"))
        self._pending_by_req_id.clear()
        self.inflight_patches = 0
        self._notify_load_changed()

    async def submit(
        self, request: dict, *, media: Optional[MediaReservation] = None
    ) -> Tuple:
        req_id = request.get("req_id")
        if req_id and req_id in getattr(self.encoder, "abandoned_req_ids", ()):
            raise EncoderCancelledError(req_id=req_id)
        if req_id and (req_id in self._pending_by_req_id or self.is_executing(req_id)):
            raise _DuplicateRequest(f"Duplicate encoder request: {req_id}")
        req_patches = estimate_request_patch_count(request)
        eff_timeout = compute_encoder_timeout(
            max_timeout=self.request_timeout,
            client_timeout_s=request.get("timeout_s"),
        )
        pending = PendingRequest(
            request, asyncio.get_running_loop(), patch_count=req_patches
        )
        if media is not None:
            pending.media = media.retain()
        # Drop local stack reference so cancel_queued() makes media GC-eligible
        # even before this coroutine unwinds.
        request = None
        if req_id:
            self._pending_by_req_id[req_id] = pending
        self.inflight_patches += pending.patch_count
        self.pending_queue.put_nowait(pending)
        self._notify_load_changed()
        try:
            if req_id and req_id in getattr(self.encoder, "abandoned_req_ids", ()):
                self.cancel_queued(req_id)
            return await asyncio.wait_for(pending.future, timeout=eff_timeout)
        except asyncio.TimeoutError:
            if not pending.future.done():
                pending.future.cancel()
            # Free anything the abandoned batch may still stage for this rid.
            await self.encoder.release_request(req_id)
            logger.error(
                f"EncoderScheduler.submit timed out after {eff_timeout:.2f}s "
                f"for req_id={req_id} (patches={req_patches})"
            )
            raise
        finally:
            if not pending.executing:
                self._release_pending(
                    pending, discard_payload=pending.future.cancelled()
                )

    async def _collect_batch(
        self, first: Optional[PendingRequest] = None
    ) -> List[PendingRequest]:
        first_item = first if first is not None else await self.pending_queue.get()
        if first_item.future.done() or first_item.request is None:
            return []
        batch = [first_item]
        first_modality = Modality.from_str(batch[0].request.get("modality", "image"))
        if first_modality not in _BATCHABLE_MODALITIES:
            return batch
        should_yield = self.coalesce_same_turn and self.max_batch_size > 1
        if should_yield:
            # Let HTTP handlers that arrived in the same event-loop turn enqueue
            # before dispatch. Unlike a fixed sleep, this adds no millisecond-scale
            # tax to an isolated request.
            await asyncio.sleep(0)
        while len(batch) < self.max_batch_size:
            try:
                nxt = self.pending_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if nxt.future.done() or nxt.request is None:
                continue
            batch.append(nxt)
        return batch

    async def _batch_worker(self) -> None:
        while True:
            batch: List[PendingRequest] = []
            try:
                # Own the dequeued request before coalescing can yield or fail.
                first = await self.pending_queue.get()
                if first.future.done() or first.request is None:
                    continue
                batch = [first]
                batch = await self._collect_batch(batch[0])
                groups: Dict[Modality, List[PendingRequest]] = defaultdict(list)
                for p in batch:
                    if p.future.done() or p.request is None:
                        continue
                    groups[
                        Modality.from_str(p.request.get("modality", "image"))
                    ].append(p)
                for modality, group in groups.items():
                    await self._dispatch_group(group, modality)
            except asyncio.CancelledError:
                for p in batch:
                    self._release_pending(p, discard_payload=True)
                    if not p.future.done():
                        p.future.set_exception(RuntimeError("EncoderScheduler stopped"))
                raise
            except Exception as e:
                logger.error(
                    f"Error in EncoderScheduler batch worker: {e}", exc_info=True
                )
                for p in batch:
                    self._release_pending(p, discard_payload=True)
                    if not p.future.done():
                        p.future.set_exception(e)

    async def _dispatch_group(
        self,
        group: List[PendingRequest],
        modality: Modality,
        *,
        observe_queue_wait: bool = True,
    ) -> None:
        # A request may time out or be cancelled while queued. Never start work
        # that no caller can observe, or its eventual staged embedding would have no owner.
        group = [
            pending
            for pending in group
            if not pending.future.done()
            and pending.request is not None
            and not self._abort_if_abandoned(pending)
        ]
        if not group:
            return

        # Video can't fuse (per-video preprocess kwargs vary).
        if modality not in _BATCHABLE_MODALITIES:
            await self._dispatch_per_request(group, modality)
            return

        # Drop structurally-bad requests before broadcasting; otherwise TP
        # workers would join batch_encode collectives that rank-0 has already
        # abandoned.
        valid: List[PendingRequest] = []
        for p in group:
            err = validate_encode_request(p.request)
            if err is None:
                valid.append(p)
                continue
            logger.error(f"Dropping req_id={p.req_id} from batch: {err}")
            self._untrack_queued(p)
            if not p.future.done():
                p.future.set_exception(server_module.BadRequestError(err))
        if not valid:
            return
        group = valid

        start = time.time()
        modality_str = modality.name.lower()
        if observe_queue_wait and server_module.encoder_metrics_collector is not None:
            for p in group:
                server_module.encoder_metrics_collector.observe_queue_wait(
                    max(0.0, start - p.submit_time), modality=modality_str
                )
        try:
            # The scheduler is the sole owner of batched dispatch order. Keep
            # the collective broadcast and rank-0 execution under the same
            # lock, while allowing concurrent HTTP handlers to enqueue before
            # waiting on their individual futures.
            async with _hold_encode_dispatch_lock(self.encoder):
                # Re-check after awaiting the lock in case a queued request was
                # cancelled/timed out while waiting for the lock.
                live_group = [
                    p
                    for p in group
                    if not p.future.done()
                    and p.request is not None
                    and not self._abort_if_abandoned(p)
                ]
                if not live_group:
                    return
                group = live_group
                requests = [p.request for p in group]
                # Commit every request in this batch before starting execution so
                # cancel_queued() returns False for actively executing requests
                # (causing _retire_abandoned_encode to call abandon_request).
                for p in group:
                    self._untrack_queued(p)
                    stage = p.request.get(stage_metrics.STAGE_KEY)
                    if stage is not None:
                        stage["e_queue_ms"] = stage_metrics.ms(start - p.submit_time)
                        stage["e_batch_size"] = len(group)
                exec_ev = self._begin_executing(group)
                try:
                    for sock in self.send_sockets:
                        sock_send(
                            sock,
                            wrap_as_pickle(
                                {
                                    "type": "batch_encode",
                                    "modality": modality.name,
                                    "requests": requests,
                                    "enter_time": start,
                                }
                            ),
                        )

                    logger.info(
                        f"Dispatching batch of {len(group)} {modality.name} requests"
                    )
                    results = await self.encoder.batch_encode(requests, modality)
                finally:
                    self._end_executing(group, exec_ev)
            if len(group) > 1:
                logger.info(
                    f"Batch of {len(group)} {modality.name} requests completed in "
                    f"{(time.time() - start) * 1000:.1f}ms"
                )
        except Exception as e:
            # batch_encode normally catches and returns errors via _stage_errors.
            # If it raised, rank-0 may have skipped a collective broadcast, leaving
            # TP workers stuck. Don't try to recover — fail every pending future
            # and let the client retry. Re-broadcasting would risk a deadlock.
            logger.error(f"batch_encode raised: {e}", exc_info=True)
            for p in group:
                if not p.future.done():
                    p.future.set_exception(e)
            return

        if len(results) != len(group):
            err = RuntimeError(
                f"batch_encode returned {len(results)} results for {len(group)} requests"
            )
            logger.error(str(err))
            for p in group:
                if not p.future.done():
                    p.future.set_exception(err)
            return

        if len(group) > 1 and all(
            result[3] is not None
            and result[4] is not None
            and int(result[4]) == HTTPStatus.BAD_REQUEST
            for result in results
        ):
            logger.warning(
                f"Retrying failed {modality.name} batch as {len(group)} "
                "individual requests"
            )
            for pending in group:
                await self._dispatch_group(
                    [pending], modality, observe_queue_wait=False
                )
            return

        for p, result in zip(group, results):
            if not p.future.done():
                p.future.set_result(result)

    async def _dispatch_per_request(
        self,
        group: List[PendingRequest],
        modality: Modality,
    ) -> None:
        modality_str = modality.name.lower()
        for p in group:
            if p.future.done() or p.request is None or self._abort_if_abandoned(p):
                continue
            try:
                if err := validate_encode_request(p.request):
                    self._untrack_queued(p)
                    raise server_module.BadRequestError(err)
                start = time.time()
                if server_module.encoder_metrics_collector is not None:
                    server_module.encoder_metrics_collector.observe_queue_wait(
                        max(0.0, start - p.submit_time), modality=modality_str
                    )
                async with _hold_encode_dispatch_lock(self.encoder):
                    if p.future.done() or p.request is None or self._abort_if_abandoned(p):
                        continue
                    req = p.request
                    self._untrack_queued(p)
                    stage = req.get(stage_metrics.STAGE_KEY)
                    if stage is not None:
                        stage["e_queue_ms"] = stage_metrics.ms(
                            time.time() - p.submit_time
                        )
                        stage["e_batch_size"] = 1
                    exec_ev = self._begin_executing([p])
                    try:
                        for sock in self.send_sockets:
                            sock_send(sock, wrap_as_pickle(req))
                        result = await _run_dispatched_encode(self.encoder, req, modality)
                    finally:
                        self._end_executing([p], exec_ev)
                if not p.future.done():
                    p.future.set_result(result)
            except Exception as e:
                logger.error("Per-request encode failed for req_id=%s: %s", p.req_id, e)
                if not p.future.done():
                    p.future.set_exception(e)


@dataclass
class EncoderRuntime:
    """Current non-DP backend runtime.

    The Scheduler and rank-0 MMEncoder remain colocated.  TP followers use the
    existing ZMQ control path and are intentionally not split behind a new
    Scheduler/Worker IPC contract in this phase.
    """

    encoder: MMEncoder
    scheduler: EncoderScheduler
    send_sockets: List[zmq.Socket]
    zmq_context: zmq.Context
    tp_processes: List[mp.Process]

    def start(self) -> None:
        self.scheduler.start()

    async def stop(self) -> None:
        # Preserve the existing lifecycle: Uvicorn stops the Scheduler, while
        # daemon TP followers exit with their parent process.
        await self.scheduler.stop()


@dataclass(frozen=True, slots=True)
class _DispatchLoad:
    generation: int
    rank: int
    patches: int
    media: Optional[MediaReservation]


class DPDispatcher:
    """Routes encode requests across DP ranks by least-inflight patches."""

    def __init__(
        self,
        dp_size: int,
        dispatch_sockets: List,
        release_sockets: List,
        result_socket,
        worker_processes: List[mp.Process],
        enable_metrics: bool = False,
        labels: Optional[Dict[str, str]] = None,
    ):
        self.dp_size = dp_size
        self.dispatch_sockets = dispatch_sockets
        self.release_sockets = release_sockets
        self.result_socket = result_socket
        self.worker_processes = worker_processes
        # Key = req_id for encode/broadcast, or a per-control-request key for
        # Mooncake metadata waits, sends, and destination registrations.
        self.pending_futures: List[Dict[str, asyncio.Future]] = [
            {} for _ in range(dp_size)
        ]
        self.req_id_to_rank: Dict[str, int] = {}
        self.inflight_patches: List[int] = [0] * dp_size
        self.req_id_to_patches: Dict[str, _DispatchLoad] = {}
        self._mapping_condition = asyncio.Condition()
        self._rank_send_locks: List[asyncio.Lock] = [
            asyncio.Lock() for _ in range(dp_size)
        ]
        self._rr_offset = 0
        self._dispatch_generation = 0
        self._broadcast_counter = 0
        self._metadata_counter = 0
        # Internal control broadcasts (health_encode, start/stop_profile) share
        # pending_futures for reply routing, but must not inflate user-request
        # pending_counts or sglang:encoder_dp_pending_requests.
        self._broadcast_req_ids: Set[str] = set()
        # Encodes whose req_id is already mapped (so /release can find the
        # rank) but whose push to the worker has not completed. Metadata waits
        # and destination registrations share the worker's PUSH socket and
        # must not be routed until the encode itself is on it.
        self._encode_pushing: Dict[str, int] = {}
        # Per-rank forward-progress tracking for non-blocking /health checks:
        # _rank_busy_since[r] holds the monotonic timestamp since rank r has
        # been continuously busy without completing a request (refreshed on every
        # completed request, cleared when idle).
        self._rank_busy_since: List[Optional[float]] = [None] * dp_size
        # Ranks that suffered a request timeout must pass a real health_encode
        # (or complete a subsequent encode) before busy-skipping resumes.
        self._rank_needs_health_probe: Set[int] = set()
        self._rank_last_timeout_at: List[float] = [float("-inf")] * dp_size
        # req_id -> monotonic ts when a health_encode broadcast was initiated,
        # so reconciling after a completed probe only retires abandoned entries
        # created strictly before that probe was dispatched.
        self._health_probe_sent_at: Dict[str, float] = {}
        # Requests whose caller future was retired (via /release, timeout, or
        # cancellation) while the worker may still be running synchronous GPU
        # ViT work. Load and busy accounting stay live until the worker either
        # confirms queued cancellation (_DP_RELEASE_ACK) or finishes the encode.
        self._abandoned_inflight_by_rank: List[Set[str]] = [
            set() for _ in range(dp_size)
        ]
        self._abandoned_req_to_rank: Dict[str, Tuple[int, float]] = {}
        # Abandoned requests whose worker reported ``_dp_forward_still_active=True``
        # (GPU forward still holds ``encode_dispatch_lock``). While non-empty on a
        # rank, neither a queued sibling's timeout error nor a cancel ACK may
        # clear ``_rank_needs_health_probe`` or advance ``_rank_busy_since``.
        self._active_forward_abandoned_by_rank: List[Set[str]] = [
            set() for _ in range(dp_size)
        ]
        self._dead_ranks: Set[int] = set()
        # req_id -> monotonic ts a mooncake mapping has waited for its /send.
        self._pending_send_at: Dict[str, float] = {}
        self._staged_generation: Dict[str, int] = {}
        self._split_tasks: Dict[str, List[asyncio.Task]] = {}
        # Set when _result_listener gives up; makes alive_ranks report empty.
        self._listener_failed = False
        # The event loop only keeps weak references to tasks, so the long-lived
        # loops and fire-and-forget notifications need a strong reference.
        self.background_tasks: Set[asyncio.Task] = set()
        self._load_change_cb: Optional[Callable[[], None]] = None

        # Prometheus gauges in the main process (the dispatcher).
        self.labels = dict(labels or {})
        self.pending_gauge = None
        self.inflight_patches_gauge = None
        if enable_metrics:
            from prometheus_client import Gauge

            self.pending_gauge = Gauge(
                name="sglang:encoder_dp_pending_requests",
                documentation="Number of pending requests per encoder DP rank.",
                labelnames=list(self.labels.keys()) + ["dp_rank"],
                multiprocess_mode="mostrecent",
            )
            self.inflight_patches_gauge = Gauge(
                name="sglang:encoder_dp_inflight_patches",
                documentation="Total inflight ViT input patches per encoder DP rank.",
                labelnames=list(self.labels.keys()) + ["dp_rank"],
                multiprocess_mode="mostrecent",
            )

    def _rank_user_pending_count(self, rank: int) -> int:
        return sum(
            1 for k in self.pending_futures[rank] if k not in self._broadcast_req_ids
        )

    def _rank_has_active_work(self, rank: int) -> bool:
        return (
            self._rank_user_pending_count(rank) > 0
            or bool(self._abandoned_inflight_by_rank[rank])
            or bool(self._rank_active_forwards(rank))
        )

    def _clear_busy_since_if_idle(self, rank: int) -> None:
        if not self._rank_has_active_work(rank):
            self._rank_busy_since[rank] = None

    @property
    def pending_counts(self) -> List[int]:
        return [self._rank_user_pending_count(r) for r in range(self.dp_size)]

    def select_health_probe_ranks(self) -> Tuple[List[int], List[int]]:
        """Partition alive ranks into ``(ranks_to_probe, wedged_ranks)``.

        Because DP workers run synchronous GPU ViT forwards / D2H copies on
        their asyncio thread, sending ``health_encode`` to a rank actively
        executing a 2–5s video encode queues behind the forward pass and stalls
        ``/health``. Skip busy ranks that are making progress within the encode
        hang budget; actively probe idle or timeout-flagged ranks; and report
        ranks stalled past the hang budget without completions as wedged.
        """
        now = time.monotonic()
        budget_s = _encoder_lock_hang_budget_s()
        probe_ranks: List[int] = []
        wedged_ranks: List[int] = []
        for rank in self.alive_ranks:
            if self._rank_requires_health_probe(rank):
                probe_ranks.append(rank)
                continue
            if self._rank_has_active_work(rank):
                busy_since = self._rank_busy_since[rank]
                if busy_since is not None and (now - busy_since) >= budget_s:
                    # When no live user future remains and only abandoned
                    # accounting is left on this rank (e.g. a lost
                    # _DP_RELEASE_ACK after a queued cancellation), actively
                    # probe the worker instead of declaring it wedged outright:
                    # a truly wedged worker fails the probe, while an idle
                    # worker reconciles stale load via a real dummy forward.
                    if (
                        self._rank_user_pending_count(rank) == 0
                        and self._abandoned_inflight_by_rank[rank]
                    ):
                        probe_ranks.append(rank)
                    else:
                        wedged_ranks.append(rank)
                continue
            probe_ranks.append(rank)
        return probe_ranks, wedged_ranks

    def _require_health_probe(self, rank: int) -> None:
        self._rank_needs_health_probe.add(rank)
        self._rank_last_timeout_at[rank] = time.monotonic()

    def _reconcile_rank_idle_after_probe(self, rank: int, *, before_ts: float) -> None:
        """Reconcile stale abandoned load after a worker executed a real health encode.

        Executing a dummy forward under ``encode_dispatch_lock`` with zero
        pending embeddings proves no abandoned GPU forward or queued work is
        still occupying ``rank`` (e.g. after a transient ``_DP_RELEASE_ACK``
        send failure).
        """
        active_forwards = self._rank_active_forwards(rank)
        for req_id in list(self._abandoned_inflight_by_rank[rank]):
            entry = self._abandoned_req_to_rank.get(req_id)
            if entry is not None and entry[1] >= before_ts:
                continue
            self._abandoned_req_to_rank.pop(req_id, None)
            self._abandoned_inflight_by_rank[rank].discard(req_id)
            active_forwards.discard(req_id)
            self._release_inflight_patches(req_id)
            self._maybe_retire_req_mapping(rank, req_id)
        for req_id in list(active_forwards):
            entry = self._abandoned_req_to_rank.get(req_id)
            if entry is not None and entry[1] >= before_ts:
                continue
            active_forwards.discard(req_id)
        # A timeout may have arrived after this probe was sent, even if the
        # worker already retired that request and no abandoned entry remains.
        if not active_forwards and before_ts > self._rank_last_timeout_at[rank]:
            self._rank_needs_health_probe.discard(rank)
        self._clear_busy_since_if_idle(rank)
        self._update_pending_gauge()

    def set_load_change_callback(self, cb: Optional[Callable[[], None]]) -> None:
        self._load_change_cb = cb

    def _update_pending_gauge(self) -> None:
        """Push current pending counts and inflight patches to Prometheus gauges."""
        if self.pending_gauge is not None:
            for i, c in enumerate(self.pending_counts):
                self.pending_gauge.labels(**self.labels, dp_rank=str(i)).set(c)
        if self.inflight_patches_gauge is not None:
            for i, p in enumerate(self.inflight_patches):
                self.inflight_patches_gauge.labels(**self.labels, dp_rank=str(i)).set(p)
        cb = getattr(self, "_load_change_cb", None)
        if cb is not None:
            try:
                cb()
            except Exception:
                logger.debug("DPDispatcher load callback failed", exc_info=True)

    def _record_inflight_patches(
        self,
        rank: int,
        req_id: str,
        patches: int,
        media: Optional[MediaReservation] = None,
    ) -> None:
        # Charge media and patches together. In particular, neither belongs
        # to the HTTP caller once an abandoned forward is still running.
        assert req_id not in self.req_id_to_patches
        patches = max(0, int(patches))
        self._dispatch_generation += 1
        self.req_id_to_patches[req_id] = _DispatchLoad(
            self._dispatch_generation,
            rank,
            patches,
            media.retain() if media is not None else None,
        )
        self.inflight_patches[rank] += patches
        self._update_pending_gauge()

    def _release_inflight_patches(self, req_id: str, *, notify: bool = True) -> None:
        """Idempotently release a request's patch accounting on any exit path."""
        entry = self.req_id_to_patches.pop(req_id, None)
        if entry is None:
            return
        if entry.media is not None:
            entry.media.release()
        self.inflight_patches[entry.rank] -= entry.patches
        if notify:
            self._update_pending_gauge()

    @property
    def alive_ranks(self) -> List[int]:
        # Empty if the result listener died; else ranks not marked dead.
        if self._listener_failed:
            return []
        return [r for r in range(self.dp_size) if r not in self._dead_ranks]

    @property
    def all_ranks_alive(self) -> bool:
        # Strict health (only /health uses this); routing still degrades.
        return len(self.alive_ranks) == self.dp_size

    def start(self) -> None:
        logger.info(f"DP dispatcher started: {self.dp_size} ranks (all remote)")
        for coro in (
            self._result_listener(),
            self._worker_watchdog(),
            self._cleanup_stale_mappings(),
        ):
            task = asyncio.create_task(coro)
            self.background_tasks.add(task)
            task.add_done_callback(self.background_tasks.discard)

    def _rank_active_forwards(self, rank: int) -> Set[str]:
        by_rank = getattr(self, "_active_forward_abandoned_by_rank", None)
        if by_rank is None or rank >= len(by_rank):
            by_rank = [set() for _ in range(self.dp_size)]
            self._active_forward_abandoned_by_rank = by_rank
        return by_rank[rank]

    def _rank_requires_health_probe(self, rank: int) -> bool:
        return rank in self._rank_needs_health_probe or bool(
            self._rank_active_forwards(rank)
        )

    def _drop_pending_and_mapping(self, rank: int, req_id: str) -> None:
        # dispatch / broadcast failure (before reaching worker): no follow-up expected.
        self.pending_futures[rank].pop(req_id, None)
        self._encode_pushing.pop(req_id, None)
        self._broadcast_req_ids.discard(req_id)
        self._health_probe_sent_at.pop(req_id, None)
        self.req_id_to_rank.pop(req_id, None)
        self._abandoned_inflight_by_rank[rank].discard(req_id)
        self._rank_active_forwards(rank).discard(req_id)
        self._abandoned_req_to_rank.pop(req_id, None)
        self._release_inflight_patches(req_id)
        if not self._rank_has_active_work(rank):
            self._rank_busy_since[rank] = None
        self._update_pending_gauge()

    def _has_pending_control_futures(self, rank: int, req_id: str) -> bool:
        prefixes = (f"{req_id}_register_", f"{req_id}_metadata_", f"{req_id}_send_")
        return any(k.startswith(prefixes) for k in self.pending_futures[rank])

    def _maybe_retire_req_mapping(self, rank: int, req_id: str) -> None:
        """Drop ``req_id -> rank`` once no encode, control wait, or /send window remains."""
        if self.req_id_to_rank.get(req_id) != rank:
            return
        if req_id in self.pending_futures[rank]:
            return
        if req_id in self._encode_pushing:
            return
        if self._has_pending_control_futures(rank, req_id):
            return
        if req_id in self._pending_send_at:
            return
        self.req_id_to_rank.pop(req_id, None)

    def _abandon_dispatched_encode(
        self,
        rank: int,
        req_id: str,
        *,
        notify: bool = True,
        forward_still_active: bool = False,
    ) -> None:
        """Retire caller state while keeping rank load/busy live until worker ack."""
        self.pending_futures[rank].pop(req_id, None)
        self._broadcast_req_ids.discard(req_id)
        if notify and rank not in self._dead_ranks:
            self._release_abandoned_encode(rank, req_id)
        self._staged_generation.pop(req_id, None)
        self._pending_send_at.pop(req_id, None)
        self._maybe_retire_req_mapping(rank, req_id)
        if rank not in self._dead_ranks and req_id in self.req_id_to_patches:
            self._abandoned_inflight_by_rank[rank].add(req_id)
            if forward_still_active:
                self._rank_active_forwards(rank).add(req_id)
            self._abandoned_req_to_rank[req_id] = (rank, time.monotonic())
            if self._rank_busy_since[rank] is None:
                self._rank_busy_since[rank] = time.monotonic()
            self._update_pending_gauge()
            return
        self._rank_active_forwards(rank).discard(req_id)
        self._release_inflight_patches(req_id)
        if not self._rank_has_active_work(rank):
            self._rank_busy_since[rank] = None
        self._update_pending_gauge()

    def _retire_abandoned_accounting(
        self,
        req_id: str,
        *,
        clear_probe: bool = False,
        made_forward_progress: bool = False,
    ) -> Optional[int]:
        """Release load & busy state once the worker confirms cancel or completion."""
        entry = self._abandoned_req_to_rank.pop(req_id, None)
        if entry is None:
            return None
        rank, _ = entry
        self._abandoned_inflight_by_rank[rank].discard(req_id)
        active_forwards = self._rank_active_forwards(rank)
        active_forwards.discard(req_id)
        self._release_inflight_patches(req_id)
        if clear_probe and not active_forwards:
            self._rank_needs_health_probe.discard(rank)
        if not self._rank_has_active_work(rank):
            self._rank_busy_since[rank] = None
        elif made_forward_progress and not active_forwards:
            self._rank_busy_since[rank] = time.monotonic()
        self._maybe_retire_req_mapping(rank, req_id)
        self._update_pending_gauge()
        return rank

    def release(self, req_id: str) -> bool:
        """Explicitly retire an active encode request via ``POST /release``.

        Resolves the caller's pending future immediately, while keeping rank
        ``inflight_patches`` and ``_rank_busy_since`` live until the worker
        acknowledges queued cancellation (``_DP_RELEASE_ACK``) or finishes an
        already-running GPU ViT forward.
        """
        children = self._split_tasks.get(req_id)
        if children is not None:
            # Task identity scopes cancellation to this fanout, including children
            # that have not entered _dispatch_single yet.
            released = False
            for task in children:
                released |= task.cancel()
            return released
        rank = self.req_id_to_rank.get(req_id)
        if rank is None:
            # Never clear accounting for an already-abandoned GPU-running req.
            if req_id not in self._abandoned_req_to_rank:
                self._release_inflight_patches(req_id)
            return False
        if (
            req_id in self._abandoned_req_to_rank
            and req_id not in self.pending_futures[rank]
        ):
            return False
        future = self.pending_futures[rank].pop(req_id, None)
        if future is not None and not future.done():
            future.set_result(
                {
                    "req_id": req_id,
                    "_dp_type": "encode",
                    "content": None,
                    "_error": "encoder request released by caller",
                    "_error_type": "RequestReleased",
                    "_error_code": int(HTTPStatus.GATEWAY_TIMEOUT),
                }
            )
        self._abandon_dispatched_encode(rank, req_id, notify=True)
        return True

    def _release_abandoned_encode(self, rank: int, req_id: str) -> None:
        """Tell the owning worker to release an encode that lost its caller."""

        load = self.req_id_to_patches.get(req_id)
        generation = load.generation if load else self._staged_generation.get(req_id)
        if generation is None:
            return

        async def notify_worker() -> None:
            try:
                release_timeout = min(5.0, float(server_module.ENCODER_REQ_TIMEOUT))
                # Completion can retire patch accounting before this task runs.
                # The worker matches this immutable generation even after ID reuse.
                async with asyncio.timeout(float(server_module.ENCODER_REQ_TIMEOUT)):
                    async with self._mapping_condition:
                        await self._mapping_condition.wait_for(
                            lambda: self._encode_pushing.get(req_id) != generation
                        )
                await asyncio.wait_for(
                    async_sock_send(
                        self.release_sockets[rank],
                        wrap_as_pickle(
                            {
                                "_dp_type": _DP_RELEASE_AFTER_ENCODE,
                                "req_id": req_id,
                                "_dp_generation": generation,
                            }
                        ),
                    ),
                    timeout=release_timeout,
                )
            except Exception:
                logger.exception(
                    "Failed to retire abandoned encoder DP request %s on rank %s",
                    req_id,
                    rank,
                )

        task = asyncio.create_task(notify_worker())
        self.background_tasks.add(task)
        task.add_done_callback(self.background_tasks.discard)

    @staticmethod
    def _send_req_key(req_id: str, request: dict) -> str:
        """One in-flight /send future per decoder TP rank, keyed by the rank's
        ZMQ-ack endpoint; a retry from the same rank reuses the key."""
        endpoint = NetworkAddress(
            request["prefill_host"], request["embedding_port"]
        ).to_host_port_str()
        return f"{req_id}_send_{endpoint}"

    @staticmethod
    def _register_req_key(req_id: str, request: dict) -> str:
        return f"{req_id}_register_{request['receive_url']}"

    def _metadata_req_key(self, req_id: str) -> str:
        key = f"{req_id}_metadata_{self._metadata_counter}"
        self._metadata_counter += 1
        return key

    @staticmethod
    def _pending_req_info(key: str) -> Tuple[str, str]:
        marker_index, dp_type = max(
            (
                (key.rfind("_send_"), "send"),
                (key.rfind("_metadata_"), "wait_metadata"),
                (key.rfind("_register_"), "register_destinations"),
            ),
            key=lambda item: item[0],
        )
        if marker_index >= 0:
            return key[:marker_index], dp_type
        return key, "encode"

    def _fail_pending_for_rank(self, rank: int, reason: str, error_type: str) -> None:
        # Resolve a rank's outstanding futures with 503 so awaiters don't hang.
        pending = self.pending_futures[rank]
        for key, future in list(pending.items()):
            if not future.done():
                req_id, dp_type = self._pending_req_info(key)
                future.set_result(
                    {
                        "req_id": req_id,
                        "_dp_type": dp_type,
                        "content": None,
                        "_error": reason,
                        "_error_type": error_type,
                        "_error_code": int(HTTPStatus.SERVICE_UNAVAILABLE),
                    }
                )
            pending.pop(key, None)
            self._broadcast_req_ids.discard(key)
            self._health_probe_sent_at.pop(key, None)
        for req_id in list(self._staged_generation):
            if self.req_id_to_rank.get(req_id) == rank:
                self._staged_generation.pop(req_id)
                self._pending_send_at.pop(req_id, None)
        for req_id, entry in list(self.req_id_to_patches.items()):
            if entry.rank == rank:
                self._release_inflight_patches(req_id, notify=False)
        for req_id in list(self._abandoned_inflight_by_rank[rank]):
            self._abandoned_req_to_rank.pop(req_id, None)
        self._abandoned_inflight_by_rank[rank].clear()
        self._rank_active_forwards(rank).clear()
        self.inflight_patches[rank] = 0
        self._rank_busy_since[rank] = None
        self._rank_needs_health_probe.discard(rank)
        self._update_pending_gauge()

    def _fail_all_pending(self, reason: str, error_type: str) -> None:
        for rank in range(self.dp_size):
            self._fail_pending_for_rank(rank, reason, error_type)
        self.req_id_to_rank.clear()
        self.req_id_to_patches.clear()
        self._broadcast_req_ids.clear()
        self._rank_busy_since = [None] * self.dp_size
        self._rank_needs_health_probe.clear()
        self._active_forward_abandoned_by_rank = [set() for _ in range(self.dp_size)]
        self.inflight_patches = [0] * self.dp_size
        self._pending_send_at.clear()
        self._staged_generation.clear()

    @staticmethod
    def _timeout_envelope(req_id: str, dp_type: str, reason: str) -> dict:
        return {
            "req_id": req_id,
            "_dp_type": dp_type,
            "content": None,
            "_error": reason,
            "_error_type": "TimeoutError",
            "_error_code": int(HTTPStatus.GATEWAY_TIMEOUT),
        }

    def _select_rank(self) -> int:
        alive_ranks = self.alive_ranks
        if not alive_ranks:
            raise server_module.MMError(
                "All encoder DP workers are dead.",
                code=HTTPStatus.SERVICE_UNAVAILABLE,
            )
        rank = min(
            alive_ranks,
            key=lambda r: (
                self._rank_requires_health_probe(r),
                self.inflight_patches[r],
                (r - self._rr_offset) % self.dp_size,
            ),
        )
        self._rr_offset = (rank + 1) % self.dp_size
        return rank

    def _rank_send_lock(self, rank: int) -> asyncio.Lock:
        locks = getattr(self, "_rank_send_locks", None)
        if locks is None or rank >= len(locks):
            locks = [asyncio.Lock() for _ in range(self.dp_size)]
            self._rank_send_locks = locks
        return locks[rank]

    @staticmethod
    async def _await_with_deadline(awaitable, deadline: float):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            close = getattr(awaitable, "close", None)
            if callable(close):
                close()
            raise asyncio.TimeoutError()
        return await asyncio.wait_for(awaitable, timeout=remaining)

    async def _send_on_rank(
        self,
        rank: int,
        payload: Any,
        *,
        deadline: float,
        on_sent: Optional[Callable[[], None]] = None,
    ) -> None:
        lock = self._rank_send_lock(rank)
        await self._await_with_deadline(lock.acquire(), deadline)
        try:
            async def _do_send() -> None:
                await async_sock_send(self.dispatch_sockets[rank], payload)
                if on_sent is not None:
                    on_sent()

            await self._await_with_deadline(_do_send(), deadline)
        finally:
            lock.release()

    def _check_dispatch_id(self, req_id: str) -> None:
        if (
            req_id in self.req_id_to_patches
            or req_id in self.req_id_to_rank
            or req_id in self._split_tasks
        ):
            raise server_module.BadRequestError(f"Duplicate encoder request: {req_id}")

    async def _dispatch_single(
        self, request: dict, media: Optional[MediaReservation] = None
    ) -> dict:
        req_id = request["req_id"]
        # Never replace the original future or retire an active worker's
        # accounting when a caller submits the same attempt twice.
        self._check_dispatch_id(req_id)
        req_patches = estimate_request_patch_count(request)
        rank = self._select_rank()

        future = asyncio.get_running_loop().create_future()
        self.pending_futures[rank][req_id] = future
        self.req_id_to_rank[req_id] = rank
        if self._rank_busy_since[rank] is None:
            self._rank_busy_since[rank] = time.monotonic()
        self._record_inflight_patches(rank, req_id, req_patches, media)
        load = self.req_id_to_patches[req_id]
        self._encode_pushing[req_id] = load.generation
        request = dict(request, _dp_generation=load.generation)
        eff_timeout = compute_encoder_timeout(
            max_timeout=server_module.ENCODER_REQ_TIMEOUT,
            client_timeout_s=request.get("timeout_s"),
        )
        deadline = time.monotonic() + eff_timeout
        dispatched = False
        logger.info(
            f"MM-Encoder DP dispatch: req_id={req_id}, "
            f"modality={request.get('modality', 'image')}, "
            f"dp_rank={rank}, patches={req_patches}, "
            f"inflight_patches={self.inflight_patches}, pending={self.pending_counts}"
        )

        # Push in a background task guarded by a per-rank lock (not the global
        # _mapping_condition) so a blocked worker rank cannot stall other ranks'
        # dispatches or release() resolution, while total deadline bounds both
        # pushing and awaiting the worker reply.
        async def _push_encode() -> None:
            nonlocal dispatched
            try:
                def _mark_dispatched() -> None:
                    nonlocal dispatched
                    dispatched = True

                await self._send_on_rank(
                    rank,
                    wrap_as_pickle(request),
                    deadline=deadline,
                    on_sent=_mark_dispatched,
                )
            except asyncio.CancelledError:
                if not dispatched and self.req_id_to_patches.get(req_id) is load:
                    self._drop_pending_and_mapping(rank, req_id)
                raise
            except asyncio.TimeoutError:
                if not dispatched and self.req_id_to_patches.get(req_id) is load:
                    self._require_health_probe(rank)
                    pending_fut = self.pending_futures[rank].get(req_id)
                    self._drop_pending_and_mapping(rank, req_id)
                    if pending_fut is not None and not pending_fut.done():
                        pending_fut.set_result(
                            self._timeout_envelope(
                                req_id,
                                "encode",
                                f"Encoder DP rank={rank} timed out after {eff_timeout:.2f}s",
                            )
                        )
            except BaseException as exc:
                if not dispatched and self.req_id_to_patches.get(req_id) is load:
                    pending_fut = self.pending_futures[rank].get(req_id)
                    self._drop_pending_and_mapping(rank, req_id)
                    if pending_fut is not None and not pending_fut.done():
                        pending_fut.set_exception(exc)
            finally:
                if self._encode_pushing.get(req_id) == load.generation:
                    self._encode_pushing.pop(req_id)
                    self._maybe_retire_req_mapping(rank, req_id)
                async with self._mapping_condition:
                    self._mapping_condition.notify_all()

        send_task = asyncio.create_task(_push_encode())
        if media is not None:
            # A watchdog can retire the worker while PUSH still owns the payload.
            # A done callback also covers cancellation before the coroutine starts.
            media.retain()
            send_task.add_done_callback(lambda _: media.release())
        self.background_tasks.add(send_task)
        send_task.add_done_callback(self.background_tasks.discard)

        try:
            # An alive-but-stuck worker (NCCL deadlock etc.) wouldn't trip
            # the watchdog, so bound the total wait explicitly.
            return await self._await_with_deadline(future, deadline)
        except BaseException as exc:
            if not dispatched and not send_task.done():
                send_task.cancel()
            if self.req_id_to_patches.get(req_id) is load:
                if dispatched:
                    self._abandon_dispatched_encode(rank, req_id, notify=True)
                else:
                    self._drop_pending_and_mapping(rank, req_id)
                    async with self._mapping_condition:
                        self._mapping_condition.notify_all()
            elif self._staged_generation.get(req_id) == load.generation:
                # The worker published a Mooncake result before the caller resumed.
                self.release(req_id)
            if not isinstance(exc, asyncio.TimeoutError):
                raise
            self._require_health_probe(rank)
            return self._timeout_envelope(
                req_id,
                "encode",
                f"Encoder DP rank={rank} timed out after {eff_timeout:.2f}s",
            )

    async def dispatch(
        self, request: dict, *, media: Optional[MediaReservation] = None
    ) -> dict:
        mm_items = request.get("mm_items")
        modality = request.get("modality", "image")
        # Multi-image compatibility fan-out: if a direct client sends N>1
        # independent images in one /encode or /encode_bin request over
        # zmq_to_tokenizer (num_parts==1), split across DP ranks by patch load.
        can_split_multi_image = (
            self.dp_size > 1
            and isinstance(modality, str)
            and modality.upper() == "IMAGE"
            and isinstance(mm_items, list)
            and len(mm_items) > 1
            and request.get("num_parts", 1) == 1
            and request.get("split_multi_image", False)
        )
        if not can_split_multi_image:
            return await self._dispatch_single(request, media)

        sub_requests: List[dict] = []
        base_req_id = request["req_id"]
        self._check_dispatch_id(base_req_id)
        total_parts = len(mm_items)
        hashes = request.get("hashes")
        if hashes is not None and (
            not isinstance(hashes, (list, tuple)) or len(hashes) != total_parts
        ):
            raise server_module.BadRequestError("Expected one hash per split image")
        if media is not None:
            media.reserve_split(total_parts)
        for idx, item in enumerate(mm_items):
            sub_req = dict(request)
            sub_req.pop("patch_count", None)
            sub_req.pop("split_multi_image", None)
            sub_req["mm_items"] = [item]
            if hashes is not None:
                sub_req["hashes"] = [hashes[idx]]
            sub_req["req_id"] = f"{base_req_id}_dpitem_{idx}"
            sub_req["num_parts"] = total_parts
            sub_req["part_idx"] = idx
            sub_requests.append(sub_req)

        if not self.alive_ranks:
            raise server_module.MMError(
                "All encoder DP workers are dead.",
                code=HTTPStatus.SERVICE_UNAVAILABLE,
            )

        tasks = [
            asyncio.create_task(self._dispatch_single(sr, media)) for sr in sub_requests
        ]
        self._split_tasks[base_req_id] = tasks
        results = None
        try:
            pending = set(tasks)
            error_res: Optional[dict] = None
            while pending:
                done, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    if task.cancelled():
                        error_res = self._timeout_envelope(
                            base_req_id, "encode", "Split encode released"
                        )
                        break
                    exc = task.exception()
                    if exc is not None:
                        raise exc
                    res = task.result()
                    if _is_error_envelope(res):
                        error_res = res
                        break
                if error_res is not None:
                    break
            if error_res is not None:
                return error_res
            results = [task.result() for task in tasks]
        finally:
            self._split_tasks.pop(base_req_id, None)
            if results is None:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                replies = await asyncio.gather(*tasks, return_exceptions=True)
                for sr, reply in zip(sub_requests, replies):
                    if not isinstance(reply, dict):
                        continue
                    generation = reply.get("_dp_generation")
                    rid = sr["req_id"]
                    if (
                        generation is not None
                        and self._staged_generation.get(rid) == generation
                    ):
                        self.release(rid)
        return {
            "req_id": base_req_id,
            "_dp_type": "encode",
            "content": [res.get("content") for res in results],
        }

    async def dispatch_register_destinations(self, request: dict) -> dict:
        """Route a scheduler receive URL to the DP worker owning ``req_id``."""
        req_id = request["req_id"]
        deadline = time.monotonic() + min(5.0, server_module.ENCODER_REQ_TIMEOUT)
        async with self._mapping_condition:
            while (
                req_id not in self.req_id_to_rank or req_id in self._encode_pushing
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return {
                        "req_id": req_id,
                        "_error": f"Unknown req_id: {req_id}",
                        "_error_code": int(HTTPStatus.NOT_FOUND),
                    }
                try:
                    await asyncio.wait_for(
                        self._mapping_condition.wait(), timeout=remaining
                    )
                except asyncio.TimeoutError:
                    return {
                        "req_id": req_id,
                        "_error": f"Unknown req_id: {req_id}",
                        "_error_code": int(HTTPStatus.NOT_FOUND),
                    }
            rank = self.req_id_to_rank[req_id]

        if rank in self._dead_ranks:
            return {
                "req_id": req_id,
                "_error": f"DP worker rank={rank} died before URL registration",
                "_error_code": int(HTTPStatus.SERVICE_UNAVAILABLE),
            }

        key = self._register_req_key(req_id, request)
        future = asyncio.get_running_loop().create_future()
        self.pending_futures[rank][key] = future
        self._update_pending_gauge()
        worker_request = {
            **request,
            "_dp_type": "register_destinations",
            "_dp_register_key": key,
        }
        ctrl_deadline = time.monotonic() + float(server_module.ENCODER_REQ_TIMEOUT)
        try:
            await self._send_on_rank(
                rank, wrap_as_pickle(worker_request), deadline=ctrl_deadline
            )
            return await self._await_with_deadline(future, ctrl_deadline)
        except asyncio.TimeoutError:
            self.pending_futures[rank].pop(key, None)
            self._maybe_retire_req_mapping(rank, req_id)
            self._clear_busy_since_if_idle(rank)
            self._update_pending_gauge()
            return self._timeout_envelope(
                req_id,
                "register_destinations",
                f"Encoder DP rank={rank} URL registration timed out after "
                f"{server_module.ENCODER_REQ_TIMEOUT}s",
            )
        except BaseException:
            self.pending_futures[rank].pop(key, None)
            self._maybe_retire_req_mapping(rank, req_id)
            self._clear_busy_since_if_idle(rank)
            self._update_pending_gauge()
            raise

    async def dispatch_wait_metadata(self, request: dict) -> dict:
        """Wait for metadata in the DP worker that owns ``req_id``.

        The worker-local registry publishes preprocessing metadata before the
        encoder forward. Keeping the wait in that process preserves Mooncake's
        early landing-buffer allocation in DP mode.
        """
        req_id = request["req_id"]
        deadline = time.monotonic() + min(5.0, server_module.ENCODER_REQ_TIMEOUT)
        async with self._mapping_condition:
            while (
                req_id not in self.req_id_to_rank or req_id in self._encode_pushing
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return {
                        "req_id": req_id,
                        "_error": f"Unknown req_id: {req_id}",
                        "_error_code": int(HTTPStatus.NOT_FOUND),
                    }
                try:
                    await asyncio.wait_for(
                        self._mapping_condition.wait(), timeout=remaining
                    )
                except asyncio.TimeoutError:
                    return {
                        "req_id": req_id,
                        "_error": f"Unknown req_id: {req_id}",
                        "_error_code": int(HTTPStatus.NOT_FOUND),
                    }
            rank = self.req_id_to_rank[req_id]

        if rank in self._dead_ranks:
            return {
                "req_id": req_id,
                "_error": f"DP worker rank={rank} died before metadata became ready",
                "_error_code": int(HTTPStatus.SERVICE_UNAVAILABLE),
            }

        key = self._metadata_req_key(req_id)
        future = asyncio.get_running_loop().create_future()
        self.pending_futures[rank][key] = future
        self._update_pending_gauge()
        worker_request = {
            **request,
            "_dp_type": "wait_metadata",
            "_dp_metadata_key": key,
        }
        ctrl_deadline = time.monotonic() + float(server_module.ENCODER_REQ_TIMEOUT)
        try:
            await self._send_on_rank(
                rank, wrap_as_pickle(worker_request), deadline=ctrl_deadline
            )
            return await self._await_with_deadline(future, ctrl_deadline)
        except asyncio.TimeoutError:
            self.pending_futures[rank].pop(key, None)
            self._maybe_retire_req_mapping(rank, req_id)
            self._clear_busy_since_if_idle(rank)
            self._update_pending_gauge()
            return self._timeout_envelope(
                req_id,
                "wait_metadata",
                f"Encoder DP rank={rank} metadata wait timed out after "
                f"{server_module.ENCODER_REQ_TIMEOUT}s",
            )
        except BaseException:
            self.pending_futures[rank].pop(key, None)
            self._maybe_retire_req_mapping(rank, req_id)
            self._clear_busy_since_if_idle(rank)
            self._update_pending_gauge()
            raise

    async def dispatch_send(self, request: dict) -> dict:
        req_id = request["req_id"]
        # /send arrived → stop tracking it for stale-mapping GC.
        self._pending_send_at.pop(req_id, None)
        if self._listener_failed:
            return {
                "req_id": req_id,
                "_error": "encoder DP result listener stopped; cannot route /send",
                "_error_code": int(HTTPStatus.SERVICE_UNAVAILABLE),
            }
        rank = self.req_id_to_rank.get(req_id)
        if rank is None:
            logger.warning(
                f"MM-Encoder dispatch_send: unknown req_id={req_id}, "
                f"cannot route to worker"
            )
            return {"req_id": req_id, "_error": f"Unknown req_id: {req_id}"}
        if rank in self._dead_ranks:
            # Worker died between encode and /send; embedding is gone.
            self._staged_generation.pop(req_id, None)
            self.req_id_to_rank.pop(req_id, None)
            return {
                "req_id": req_id,
                "_error": f"DP worker rank={rank} died before /send for req_id={req_id}",
                "_error_code": int(HTTPStatus.SERVICE_UNAVAILABLE),
            }
        key = self._send_req_key(req_id, request)
        future = asyncio.get_running_loop().create_future()
        self.pending_futures[rank][key] = future
        self._update_pending_gauge()
        request["_dp_type"] = "send"
        request["_dp_send_key"] = key
        logger.info(
            f"MM-Encoder DP dispatch_send: req_id={req_id}, "
            f"dp_rank={rank}, send_key={key}, pending={self.pending_counts}"
        )
        ctrl_deadline = time.monotonic() + float(server_module.ENCODER_REQ_TIMEOUT)
        try:
            await self._send_on_rank(
                rank, wrap_as_pickle(request), deadline=ctrl_deadline
            )
            return await self._await_with_deadline(future, ctrl_deadline)
        except asyncio.TimeoutError:
            self.pending_futures[rank].pop(key, None)
            self._clear_busy_since_if_idle(rank)
            self._update_pending_gauge()
            return self._timeout_envelope(
                req_id,
                "send",
                f"Encoder DP rank={rank} /send timed out after {server_module.ENCODER_REQ_TIMEOUT}s",
            )
        except BaseException:
            self.pending_futures[rank].pop(key, None)
            self._clear_busy_since_if_idle(rank)
            self._update_pending_gauge()
            raise
        finally:
            # A concurrent release removes the staged owner, not the live /send.
            if req_id in self._staged_generation:
                self._pending_send_at[req_id] = time.monotonic()
            else:
                self._maybe_retire_req_mapping(rank, req_id)

    async def broadcast(
        self,
        request: dict,
        timeout: Optional[float] = None,
        ranks: Optional[List[int]] = None,
    ) -> List[dict]:
        # Skip dead ranks: a PUSH to a gone worker would just buffer and then
        # surface as a spurious per-rank timeout. All dead → 503 (same as
        # dispatch), which the profile endpoints turn into an HTTP error.
        eff_timeout = (
            timeout if timeout is not None else server_module.ENCODER_REQ_TIMEOUT
        )
        alive_ranks = self.alive_ranks
        if not alive_ranks:
            raise server_module.MMError(
                "All encoder DP workers are dead.",
                code=HTTPStatus.SERVICE_UNAVAILABLE,
            )
        if ranks is not None:
            alive_set = set(alive_ranks)
            target_ranks = [r for r in ranks if r in alive_set]
            if not target_ranks:
                return []
        else:
            target_ranks = alive_ranks
        batch_id = self._broadcast_counter
        self._broadcast_counter += 1
        deadline = time.monotonic() + float(eff_timeout)
        rank_keys: List[Tuple[int, str]] = []
        tasks: List[asyncio.Task] = []
        dp_type = request.get("_dp_type", "unknown")

        async def _broadcast_one(
            rank: int, req_id: str, fut: asyncio.Future
        ) -> dict:
            request_copy = {**request, "req_id": req_id}
            try:
                await self._send_on_rank(
                    rank, wrap_as_pickle(request_copy), deadline=deadline
                )
                return await self._await_with_deadline(fut, deadline)
            except asyncio.TimeoutError:
                self._drop_pending_and_mapping(rank, req_id)
                return self._timeout_envelope(
                    req_id,
                    dp_type,
                    f"Encoder DP rank={rank} broadcast timed out "
                    f"after {eff_timeout}s",
                )
            except BaseException:
                self._drop_pending_and_mapping(rank, req_id)
                raise

        try:
            for rank in target_ranks:
                # Re-check right before pushing: if a real user encode arrived
                # on this rank, skip sending health_encode behind a potentially
                # multi-second video forward.
                if (
                    dp_type == "health_encode"
                    and not self._rank_requires_health_probe(rank)
                    and self._rank_user_pending_count(rank) > 0
                ):
                    continue
                req_id = f"_broadcast_{batch_id}_{rank}"
                future = asyncio.get_running_loop().create_future()
                self._broadcast_req_ids.add(req_id)
                if dp_type == "health_encode":
                    self._health_probe_sent_at[req_id] = time.monotonic()
                self.pending_futures[rank][req_id] = future
                self.req_id_to_rank[req_id] = rank
                rank_keys.append((rank, req_id))
                tasks.append(asyncio.create_task(_broadcast_one(rank, req_id, future)))
            if not tasks:
                return []
            # Concurrent per-rank send + wait under shared deadline so a blocked
            # rank PUSH cannot hang broadcast() or stall healthy ranks.
            outcomes = await asyncio.gather(*tasks, return_exceptions=True)
            results: List[dict] = []
            first_exc: Optional[BaseException] = None
            for outcome in outcomes:
                if isinstance(outcome, BaseException):
                    if first_exc is None:
                        first_exc = outcome
                else:
                    results.append(outcome)
            if first_exc is not None:
                for rank, req_id in rank_keys:
                    self._drop_pending_and_mapping(rank, req_id)
                raise first_exc
            return results
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            for rank, req_id in rank_keys:
                self._drop_pending_and_mapping(rank, req_id)
            raise

    async def _worker_watchdog(self) -> None:
        # proc.sentinel becomes readable on process exit; fail this rank's
        # pending futures so awaiters don't hang on a dead worker.
        loop = asyncio.get_running_loop()
        watch: Dict[int, asyncio.Future] = {}
        for rank, proc in enumerate(self.worker_processes):
            fut: asyncio.Future = loop.create_future()

            # add_reader is level-triggered, so remove_reader inside the
            # callback to avoid spinning every loop iteration.
            def _on_exit(r=rank, f=fut, p=proc, lp=loop):
                try:
                    lp.remove_reader(p.sentinel)
                except (ValueError, OSError):
                    pass
                if not f.done():
                    f.set_result(r)

            try:
                loop.add_reader(proc.sentinel, _on_exit)
            except (ValueError, OSError):
                continue
            watch[rank] = fut

        while watch:
            done, _ = await asyncio.wait(
                watch.values(), return_when=asyncio.FIRST_COMPLETED
            )
            for fut in done:
                rank = fut.result()
                proc = self.worker_processes[rank]
                logger.error(
                    f"DP worker rank={rank} (pid={proc.pid}) exited "
                    f"with code={proc.exitcode}; failing pending requests"
                )
                self._dead_ranks.add(rank)
                reason = f"DP worker rank={rank} died (exitcode={proc.exitcode})"
                self._fail_pending_for_rank(rank, reason, "WorkerDied")
                self.req_id_to_rank = {
                    r: rk for r, rk in self.req_id_to_rank.items() if rk != rank
                }
                watch.pop(rank, None)

    async def _result_listener(self) -> None:
        # Bounded back-off + give-up so a torn-down context exits in ~3s
        # rather than spinning forever on recv errors.
        consecutive_errors = 0
        while True:
            try:
                msg = await async_sock_recv(self.result_socket)
                consecutive_errors = 0
            except asyncio.CancelledError:
                raise
            except Exception:
                consecutive_errors += 1
                logger.error("_result_listener recv error", exc_info=True)
                if consecutive_errors >= 30:
                    logger.error(
                        "_result_listener giving up after 30 consecutive errors"
                    )
                    self._listener_failed = True
                    self._fail_all_pending(
                        "encoder DP result listener stopped after repeated recv errors",
                        "ResultListenerStopped",
                    )
                    return
                await asyncio.sleep(min(0.1 * consecutive_errors, 1.0))
                continue
            if not isinstance(msg, dict):
                logger.error(
                    "_result_listener received a non-dict envelope (%s); dropping",
                    type(msg).__name__,
                )
                continue
            self._handle_result_msg(msg)

    def _handle_result_msg(self, msg: dict) -> None:
        req_id = msg.get("req_id", "")
        dp_type = msg.get("_dp_type", "encode")
        if dp_type in ("encode", _DP_RELEASE_ACK):
            load = self.req_id_to_patches.get(req_id)
            if load is None or msg.get("_dp_generation") != load.generation:
                return
        if dp_type == _DP_RELEASE_ACK:
            self._retire_abandoned_accounting(
                req_id,
                clear_probe=False,
                made_forward_progress=not bool(msg.get("cancelled")),
            )
            return
        if dp_type == "send":
            key = msg.get("_dp_send_key")
            if key is None:
                # Workers always echo the key; never fall back to req_id,
                # which would wrongly resolve the encode future.
                logger.warning(
                    f"_result_listener: send envelope without _dp_send_key "
                    f"for req_id={req_id}, dropping"
                )
                return
        elif dp_type == "register_destinations":
            key = msg.get("_dp_register_key")
            if key is None:
                logger.warning(
                    f"_result_listener: URL registration envelope without "
                    f"_dp_register_key for req_id={req_id}, dropping"
                )
                return
        elif dp_type == "wait_metadata":
            key = msg.get("_dp_metadata_key")
            if key is None:
                logger.warning(
                    f"_result_listener: metadata envelope without "
                    f"_dp_metadata_key for req_id={req_id}, dropping"
                )
                return
        else:
            key = req_id
        rank = self.req_id_to_rank.get(req_id)
        if (rank is None or key not in self.pending_futures[rank]) and dp_type in (
            "send",
            "register_destinations",
            "wait_metadata",
        ):
            for candidate_rank in range(self.dp_size):
                if key in self.pending_futures[candidate_rank]:
                    rank = candidate_rank
                    break
        if rank is None or key not in self.pending_futures[rank]:
            if dp_type == "encode" and req_id in self._abandoned_req_to_rank:
                abandoned_entry = self._abandoned_req_to_rank.get(req_id)
                if msg.get("_dp_forward_still_active"):
                    # Dispatcher timed out or released first while the worker's
                    # GPU batch is still executing; keep rank load until
                    # _DP_RELEASE_ACK confirms batch_encode has finished.
                    if abandoned_entry is not None:
                        abandoned_rank = abandoned_entry[0]
                        self._rank_active_forwards(abandoned_rank).add(req_id)
                        self._require_health_probe(abandoned_rank)
                    return
                is_error = _is_error_envelope(msg)
                is_cancelled = bool(msg.get("_dp_cancelled"))
                if (
                    is_error
                    and not is_cancelled
                    and msg.get("_error_code") == int(HTTPStatus.GATEWAY_TIMEOUT)
                    and abandoned_entry is not None
                ):
                    self._require_health_probe(abandoned_entry[0])
                # Abandoned encode finished on the worker: retire its patch
                # accounting, but only clear probe / refresh busy_since when an
                # actual non-error forward completed and no active abandoned
                # forward still holds the lock on this rank.
                self._retire_abandoned_accounting(
                    req_id,
                    clear_probe=not is_error,
                    made_forward_progress=not is_error,
                )
                return
            logger.warning(
                f"_result_listener: no pending future for "
                f"req_id={req_id}, dp_type={dp_type}, key={key}, dropping"
            )
            return
        future = self.pending_futures[rank].pop(key)
        self._broadcast_req_ids.discard(key)
        probe_sent_at = self._health_probe_sent_at.pop(key, None)
        if dp_type == "encode" and msg.get("_dp_forward_still_active"):
            # Worker submit() timed out while GPU forward still holds the rank's
            # dispatch lock: unblock the HTTP caller immediately while keeping
            # inflight_patches and _rank_busy_since live until worker confirms
            # execution completion (_DP_RELEASE_ACK).
            self._require_health_probe(rank)
            self._abandon_dispatched_encode(
                rank, req_id, notify=False, forward_still_active=True
            )
            try:
                future.set_result(msg)
            except asyncio.InvalidStateError:
                logger.warning(
                    f"_result_listener: future already done for "
                    f"req_id={req_id}, dp_type={dp_type}, key={key}"
                )
            return
        if dp_type == "encode":
            self._release_inflight_patches(req_id)
            is_error = _is_error_envelope(msg)
            active_forwards = self._rank_active_forwards(rank)
            if not is_error:
                if not active_forwards:
                    self._rank_needs_health_probe.discard(rank)
                self._rank_busy_since[rank] = (
                    time.monotonic()
                    if (self._rank_has_active_work(rank) and not active_forwards)
                    else (
                        self._rank_busy_since[rank]
                        if self._rank_has_active_work(rank)
                        else None
                    )
                )
            else:
                if (
                    not msg.get("_dp_cancelled")
                    and msg.get("_error_code") == int(HTTPStatus.GATEWAY_TIMEOUT)
                ):
                    self._require_health_probe(rank)
                if not self._rank_has_active_work(rank):
                    self._rank_busy_since[rank] = None
        elif dp_type == "health_encode":
            if not _is_error_envelope(msg):
                probe_executed = bool(msg.get("_dp_health_probe_executed", True))
                if probe_executed and probe_sent_at is not None:
                    self._reconcile_rank_idle_after_probe(rank, before_ts=probe_sent_at)
        elif dp_type in ("send", "register_destinations", "wait_metadata"):
            if not self._rank_has_active_work(rank):
                self._rank_busy_since[rank] = None
        self._update_pending_gauge()
        # Each decoder TP rank sends against the same req_id, so dropping the
        # mapping on the first /send leaves the siblings unroutable. Refresh
        # the timestamp instead and let the stale-mapping sweep evict it.
        if dp_type == "encode" and msg.get("content") is not None:
            self._staged_generation[req_id] = load.generation
        if req_id in self._staged_generation and dp_type in ("encode", "send"):
            self._pending_send_at[req_id] = time.monotonic()
        if dp_type not in ("send", "register_destinations", "wait_metadata"):
            self._maybe_retire_req_mapping(rank, req_id)
        try:
            future.set_result(msg)

        except asyncio.InvalidStateError:
            logger.warning(
                f"_result_listener: future already done for "
                f"req_id={req_id}, dp_type={dp_type}, key={key}"
            )

        if dp_type in ("register_destinations", "wait_metadata"):
            self._maybe_retire_req_mapping(rank, req_id)

    async def _cleanup_stale_mappings(self) -> None:
        # Evict req_id->rank mappings whose /send never came. The worker frees
        # its own embedding via the send_timeout cleanup scheduled at encode,
        # so both sides key off the same timeout.
        ttl = envs.SGLANG_ENCODER_SEND_TIMEOUT.get()
        interval = max(ttl / 4, 30)
        while True:
            await asyncio.sleep(interval)
            now = time.monotonic()
            stale = [rid for rid, ts in self._pending_send_at.items() if now - ts > ttl]
            for rid in stale:
                self._pending_send_at.pop(rid, None)
                self._staged_generation.pop(rid, None)
                self.req_id_to_rank.pop(rid, None)
            if stale:
                logger.warning(
                    f"Evicted {len(stale)} stale encoder DP /send mapping(s) "
                    f"with no /send within {ttl}s"
                )
            abandoned_ttl = max(2.0 * float(server_module.ENCODER_REQ_TIMEOUT), ttl)
            stale_abandoned = [
                rid
                for rid, (_rk, ts) in list(self._abandoned_req_to_rank.items())
                if now - ts > abandoned_ttl
            ]
            for rid in stale_abandoned:
                self._retire_abandoned_accounting(rid, clear_probe=False)
            if stale_abandoned:
                logger.warning(
                    f"Reclaimed {len(stale_abandoned)} abandoned encoder DP "
                    f"accounting entry(ies) with no worker ack within {abandoned_ttl:.1f}s"
                )


async def _push_embedding_to_prefill(
    enc: MMEncoder,
    request: dict,
    *,
    background_url_send: bool = False,
) -> None:
    """Deliver a staged ZMQ result and release it after the send completes."""
    req_id = request["req_id"]
    backend = enc.transfer_backend

    if backend == "mooncake":
        return

    if backend == "zmq_to_scheduler" and request.get("embedding_port") is None:
        send_coro = enc.send_with_url(req_id=req_id)
        if background_url_send:
            enc._create_background_task(send_coro)
        else:
            await send_coro
        return

    if backend == "zmq_to_tokenizer":
        port = request.get("embedding_port")
        if not isinstance(port, int) or isinstance(port, bool) or port <= 0:
            raise server_module.MMError(
                "embedding_port must be a positive integer for --encoder-transfer-backend zmq_to_tokenizer",
                code=HTTPStatus.BAD_REQUEST,
            )
        try:
            sent = await enc.send(
                req_id=req_id,
                prefill_host=request["prefill_host"],
                embedding_port=port,
            )
            if sent is False:
                raise server_module.MMError(
                    f"no staged embedding for req_id={req_id} (already released)",
                    code=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
        finally:
            await enc.release_request(req_id)
        return

    if backend == "zmq_to_scheduler":
        ports = request["embedding_port"]
        if not isinstance(ports, list):
            raise server_module.MMError(
                "embedding_port must be a list for --encoder-transfer-backend zmq_to_scheduler",
                code=HTTPStatus.BAD_REQUEST,
            )
        try:
            results = await asyncio.gather(
                *(
                    enc.send(
                        req_id=req_id,
                        prefill_host=request["prefill_host"],
                        embedding_port=p,
                    )
                    for p in ports
                )
            )
            if any(sent is False for sent in results):
                raise server_module.MMError(
                    f"no staged embedding for req_id={req_id} (already released)",
                    code=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
        finally:
            await enc.release_request(req_id)


async def send_staged_embedding(
    enc: MMEncoder,
    request: dict,
    *,
    release_without_count: bool,
) -> bool:
    """Send one Mooncake embedding and retire its state on any failure."""
    req_id = request["req_id"]
    try:
        sent = await enc.send(
            req_id=req_id,
            prefill_host=request["prefill_host"],
            embedding_port=request["embedding_port"],
            session_id=request["session_id"],
            buffer_address=request["buffer_address"],
        )
        if not sent:
            return False

        receive_count = request.get("receive_count")
        if receive_count:
            destination_endpoint = NetworkAddress(
                request["prefill_host"], request["embedding_port"]
            ).to_host_port_str()
            await server_module.meta_registry.note_send_done(
                req_id, receive_count, destination_endpoint
            )
        elif release_without_count:
            await enc.release_request(req_id)
        return True
    except BaseException as error:
        try:
            await enc.release_request(req_id)
        except Exception as cleanup_error:
            if sys.version_info >= (3, 11):
                error.add_note(f"Failed to release encoder request: {cleanup_error}")
            else:
                logger.exception(
                    "Failed to release encoder request %s after send failure", req_id
                )
        raise


def _record_pipeline_result(modality: Modality, status: str) -> None:
    if server_module.encoder_metrics_collector is not None:
        server_module.encoder_metrics_collector.inc_requests_total(
            modality=modality.name.lower(), status=status
        )


async def _publish_pipeline_error(req_id: str, error_msg: str) -> bool:
    """Report a request error without letting reporting block cleanup."""
    try:
        await server_module.meta_registry.publish(req_id, 0, 0, 0, error=error_msg)
        return True
    except Exception:
        logger.exception("Failed to publish encoder error for req_id=%s", req_id)
        return False


async def _release_failed_request(
    enc: MMEncoder,
    req_id: str,
    *,
    preserve_metadata: bool = False,
) -> None:
    """Release request resources without hiding the original request error."""
    try:
        await enc.release_request(req_id, preserve_metadata=preserve_metadata)
    except Exception:
        logger.exception("Failed to release encoder resources for req_id=%s", req_id)


async def _run_dispatched_encode(
    enc: MMEncoder, request: dict, modality: Modality
) -> Tuple:
    """Finish TP encode collectives before propagating caller cancellation."""
    encode_task = asyncio.create_task(
        enc.encode(
            mm_items=request["mm_items"],
            modality=modality,
            req_id=request["req_id"],
            num_parts=request["num_parts"],
            part_idx=request["part_idx"],
            hashes=request.get("hashes"),
        )
    )
    return await await_task_completion_on_cancel(
        encode_task, f"Encoder request {request['req_id']}"
    )


async def execute_encode_pipeline(
    enc: MMEncoder,
    sched: Optional[EncoderScheduler],
    request: dict,
    *,
    send_sockets: Optional[List[zmq.Socket]] = None,
    media: Optional[MediaReservation] = None,
) -> Optional[dict]:
    """Run the shared HTTP/DP and Mooncake/ZMQ request lifecycle.

    Every backend publishes preprocess metadata. Mooncake has early consumers
    and keeps the result until follow-up /send calls complete. ZMQ has no early
    consumer: it waits for encode, sends the embedding, releases it, then returns.
    """
    if err := validate_encode_request(
        request, transfer_backend=getattr(enc, "transfer_backend", None)
    ):
        if "--encoder-transfer-backend" in err:
            raise server_module.MMError(err, code=HTTPStatus.MISDIRECTED_REQUEST)
        raise server_module.BadRequestError(err)
    req_id = request["req_id"]
    if req_id in getattr(enc, "abandoned_req_ids", ()):
        raise EncoderCancelledError(req_id=req_id)
    # A Mooncake request owns its staged result until the final /send or release.
    if enc.transfer_backend == "mooncake" and req_id in enc.req_states:
        raise _DuplicateRequest(f"Duplicate encoder request: {req_id}")
    time_stats_json = request.pop("time_stats_json", None)
    time_stats = EncoderReqTimeStats()
    if time_stats_json:
        time_stats.decode_json(time_stats_json)
    request["enter_time"] = time.time()
    stage = request.get(stage_metrics.STAGE_KEY)
    if stage is not None and "e_t_handler" in stage:
        stage["e_dispatch_ms"] = stage_metrics.ms(
            request["enter_time"] - stage.pop("e_t_handler")
        )
    encode_start = time.perf_counter()
    modality = Modality.from_str(request["modality"])
    modality_str = modality.name.lower()
    time_stats.modality = modality_str
    time_stats.set_metrics_collector(server_module.encoder_metrics_collector)
    backend = enc.transfer_backend

    if server_module.encoder_metrics_collector is not None:
        server_module.encoder_metrics_collector.inc_requests_received(
            modality=modality_str
        )

    time_stats.set_mm_encode_start_time()
    try:
        if sched is not None and modality in _SCHEDULABLE_MODALITIES:
            result = (
                await sched.submit(request, media=media)
                if media is not None
                else await sched.submit(request)
            )
        elif send_sockets is not None:
            # Non-scheduled requests still own their collective dispatch order
            # directly; scheduled requests take this lock inside EncoderScheduler.
            # Locking direct dispatch together with the rank0 await keeps its
            # NCCL launch order matching the ZMQ dispatch order rank>0 sees.
            async with _hold_encode_dispatch_lock(enc):
                if req_id in getattr(enc, "abandoned_req_ids", ()):
                    raise EncoderCancelledError(req_id=req_id)
                for socket in send_sockets:
                    sock_send(socket, wrap_as_pickle(request))
                result = await _run_dispatched_encode(enc, request, modality)
        else:
            async with _hold_encode_dispatch_lock(enc):
                if req_id in getattr(enc, "abandoned_req_ids", ()):
                    raise EncoderCancelledError(req_id=req_id)
                result = await enc.encode(
                    mm_items=request["mm_items"],
                    modality=modality,
                    req_id=request["req_id"],
                    num_parts=request["num_parts"],
                    part_idx=request["part_idx"],
                    hashes=request.get("hashes"),
                )
    except asyncio.CancelledError:
        error_msg = "encoder request cancelled"
        time_stats.trace_ctx.abort(abort_info={"reason": error_msg})
        try:
            await asyncio.shield(enc.release_request(req_id))
        except Exception:
            logger.exception("Failed to release cancelled encoder request %s", req_id)
        _record_pipeline_result(modality, "error")
        raise
    except _DuplicateRequest as exc:
        time_stats.trace_ctx.abort(abort_info={"reason": str(exc)})
        _record_pipeline_result(modality, "error")
        raise
    except asyncio.TimeoutError:
        error_msg = "encoder batch timed out"
        time_stats.trace_ctx.abort(abort_info={"reason": error_msg})
        error_published = await _publish_pipeline_error(req_id, error_msg)
        await _release_failed_request(
            enc,
            req_id,
            preserve_metadata=backend == "mooncake" and error_published,
        )
        _record_pipeline_result(modality, "error")
        raise
    except Exception as e:
        error_msg = str(e)
        time_stats.trace_ctx.abort(abort_info={"reason": error_msg})
        error_published = await _publish_pipeline_error(req_id, error_msg)
        await _release_failed_request(
            enc,
            req_id,
            preserve_metadata=backend == "mooncake" and error_published,
        )
        _record_pipeline_result(modality, "error")
        raise

    nbytes, embedding_len, embedding_dim, error_msg, error_code = result
    if error_msg:
        time_stats.trace_ctx.abort(abort_info={"reason": error_msg})
        error_published = await _publish_pipeline_error(req_id, error_msg)
        if backend == "mooncake":
            await _release_failed_request(
                enc,
                req_id,
                preserve_metadata=error_published,
            )
        else:
            try:
                await _push_embedding_to_prefill(
                    enc,
                    request,
                    background_url_send=True,
                )
            except Exception as send_err:
                logger.error(
                    f"Error-send failed for req_id={req_id}: {send_err}",
                    exc_info=True,
                )
                await _release_failed_request(enc, req_id)
        _record_pipeline_result(modality, "error")
        raise MMError(error_msg, code=error_code or HTTPStatus.INTERNAL_SERVER_ERROR)

    time_stats.set_mm_encode_end_time()
    if stage is not None:
        stage["e_encode_ms"] = stage_metrics.ms(time.perf_counter() - encode_start)
        stage["e_tokens"] = int(embedding_len)
        stage["e_out_bytes"] = int(nbytes)
    try:
        # Publish the actual result for every backend. ZMQ does not consume this
        # early and removes it when its synchronous send releases the request.
        await server_module.meta_registry.publish(
            req_id, nbytes, embedding_len, embedding_dim
        )

        if backend == "mooncake":
            request.pop("mm_items", None)
            request.update(
                embedding_size=nbytes,
                embedding_len=embedding_len,
                embedding_dim=embedding_dim,
            )
            content = request
        else:
            send_start = time.perf_counter()
            await _push_embedding_to_prefill(enc, request)
            if stage is not None:
                stage["e_send_ms"] = stage_metrics.ms(time.perf_counter() - send_start)
            content = None
    except Exception as e:
        time_stats.trace_ctx.abort(abort_info={"reason": str(e)})
        await enc.release_request(req_id)
        _record_pipeline_result(modality, "error")
        raise

    _record_pipeline_result(modality, "success")
    return content


async def _dp_worker_health_encode(
    enc: MMEncoder,
    sched: Optional[EncoderScheduler] = None,
    *,
    release_tracker: Optional["_DPWorkerReleaseTracker"] = None,
    _probe_executed: Optional[List[bool]] = None,
) -> None:
    """Functional health probe run on a DP worker.

    Process-liveness (proc.sentinel) can't see a worker that's alive but
    wedged — hung GPU, NCCL deadlock, stalled ZMQ, or a blocked event loop.
    When actively serving traffic within the encode hang budget, return
    healthy immediately without blocking on ``encode_dispatch_lock`` (so a
    2.5s video forward never stalls ``/health``). If the lock has been held
    past the hang budget, fail health immediately so the orchestrator can
    restart the wedged worker. When idle, run a tiny dummy encode to exercise
    the ViT forward. Raises on failure so the worker envelope carries
    ``_error`` back to the dispatcher.
    """
    # Control messages bypass the worker semaphore. Check the lock for hangs
    # first, then account for work not yet visible to EncoderScheduler.submit.
    if check_encoder_busy_or_wedged(enc, sched=sched) or (
        release_tracker is not None and release_tracker.has_pending_encodes()
    ):
        if _probe_executed is not None:
            _probe_executed[:] = [False]
        return None

    if enc.supports_modality(Modality.IMAGE):
        mm_items = [f"data:image/png;base64,{MINIMUM_PNG_PICTURE_BASE64}"]
        modality = Modality.IMAGE
    elif enc.supports_modality(Modality.AUDIO):
        mm_items = [f"data:audio/wav;base64,{MINIMUM_WAV_SILENCE_BASE64}"]
        modality = Modality.AUDIO
    else:
        # No processor → can't functionally probe; liveness alone is healthy.
        if _probe_executed is not None:
            _probe_executed[:] = [True]
        return None

    # uuid keeps rids unique across workers; a bare time.time() can collide.
    req_id = f"{HEALTH_CHECK_RID_PREFIX}_{uuid.uuid4().hex}"
    try:
        async with _hold_encode_dispatch_lock(enc):
            # Traffic may have started before the lock was acquired.
            if enc.has_pending_embeddings():
                if _probe_executed is not None:
                    _probe_executed[:] = [False]
                return None
            _, _, _, error_msg, error_code = await enc.encode(
                mm_items=mm_items,
                modality=modality,
                req_id=req_id,
                num_parts=1,
                part_idx=0,
            )
    finally:
        # Never leave the dummy embedding sitting in the send map.
        await enc.release_request(req_id)

    if error_msg:
        raise MMError(error_msg, code=error_code or HTTPStatus.INTERNAL_SERVER_ERROR)
    if _probe_executed is not None:
        _probe_executed[:] = [True]


async def _dp_worker_handle_profile(
    enc: MMEncoder, dp_rank: int, dp_type: str, request: dict
) -> dict:
    prefix = f"dp_rank={dp_rank}: "
    if dp_type == "start_profile":
        req = request.get("profile_req") or ProfileReq()
        req.req_type = ProfileReqType.START_PROFILE
        if enc.profiler is None:
            enc.profiler = EncoderProfiler(dp_rank)
        ok, msg = enc.profiler.start(req)
        detail = (
            f"started profiling, output_dir={enc.profiler.output_dir}" if ok else msg
        )
    else:  # stop_profile
        if enc.profiler is None:
            return {"ok": False, "msg": prefix + "profiling not initialized"}
        ok, msg = enc.profiler.stop()
        detail = "stopped profiling" if ok else msg
    return {"ok": ok, "msg": prefix + detail}


async def _dp_worker_handle_request(
    enc: MMEncoder,
    sched: EncoderScheduler,
    send_sock,
    send_lock: asyncio.Lock,
    dp_rank: int,
    request: dict,
    dp_type: str,
    release_tracker: Optional["_DPWorkerReleaseTracker"] = None,
) -> None:
    t0 = time.time()
    req_id = request.get("req_id", "")
    generation = request.pop("_dp_generation", None)
    health_probe_executed: Optional[List[bool]] = None
    try:
        if dp_type in ("start_profile", "stop_profile"):
            content = await _dp_worker_handle_profile(enc, dp_rank, dp_type, request)
        elif dp_type == "health_encode":
            health_probe_executed = [False]
            content = await _dp_worker_health_encode(
                enc,
                sched=sched,
                release_tracker=release_tracker,
                _probe_executed=health_probe_executed,
            )
        elif dp_type == "register_destinations":
            await enc.register_embedding_destinations(
                request["req_id"],
                request["receive_count"],
                [request["receive_url"]],
            )
            content = None
        elif dp_type == "wait_metadata":
            try:
                content = await server_module.meta_registry.wait(request["req_id"])
            except asyncio.TimeoutError as e:
                raise MMError(
                    "encode metadata not ready", code=HTTPStatus.GATEWAY_TIMEOUT
                ) from e
        elif dp_type == "send":
            req_id = request["req_id"]
            sent = await send_staged_embedding(
                enc,
                request,
                release_without_count=True,
            )
            if not sent:
                # Error envelope, not 200 + phantom count: the decoder must
                # fail fast instead of waiting for a ZMQ ack that never comes.
                raise MMError(
                    f"no staged embedding for /send req_id={req_id} (already released)"
                )
            content = None
        else:
            content = await execute_encode_pipeline(enc, sched, request)

        logger.info(
            f"MM-Encoder [dp_rank={dp_rank}] {dp_type} done: "
            f"req_id={request.get('req_id', '?')}, "
            f"modality={request.get('modality', 'image')}, "
            f"cost={(time.time() - t0) * 1000:.1f}ms"
        )
        envelope = {
            "req_id": request.get("req_id", ""),
            "_dp_type": dp_type,
            "content": content,
        }
        if dp_type == "health_encode" and health_probe_executed is not None:
            envelope["_dp_health_probe_executed"] = bool(health_probe_executed[0])
        if dp_type == "encode" and request.get(stage_metrics.STAGE_KEY) is not None:
            envelope["_epd_stage"] = request[stage_metrics.STAGE_KEY]
        if dp_type == "send" and request.get("_dp_send_key") is not None:
            envelope["_dp_send_key"] = request["_dp_send_key"]
        if (
            dp_type == "register_destinations"
            and request.get("_dp_register_key") is not None
        ):
            envelope["_dp_register_key"] = request["_dp_register_key"]
        if dp_type == "wait_metadata" and request.get("_dp_metadata_key") is not None:
            envelope["_dp_metadata_key"] = request["_dp_metadata_key"]
    except Exception as e:
        logger.error(
            f"DP worker {dp_rank} error on {dp_type} "
            f"req_id={request.get('req_id', '?')}: {e}",
            exc_info=True,
        )
        # Only MMError carries an HTTP status in this protocol. Third-party
        # exceptions may expose a callable ``code`` attribute (for example
        # gRPC errors), which must not make error reporting fail a second time.
        err_code = int(
            e.code
            if isinstance(e, MMError)
            else (
                HTTPStatus.GATEWAY_TIMEOUT
                if isinstance(e, asyncio.TimeoutError)
                else HTTPStatus.INTERNAL_SERVER_ERROR
            )
        )
        is_cancelled = isinstance(e, EncoderCancelledError)
        forward_still_active = bool(
            dp_type == "encode" and _sched_is_executing(sched, req_id)
        )
        envelope = {
            "req_id": req_id,
            "_dp_type": dp_type,
            "content": None,
            "_error": str(e) or type(e).__name__,
            "_error_type": type(e).__name__,
            "_error_code": err_code,
        }
        if is_cancelled:
            envelope["_dp_cancelled"] = True
        if forward_still_active:
            envelope["_dp_forward_still_active"] = True
            if release_tracker is not None:
                release_tracker.watch_executing_encode(req_id, generation)
        if dp_type == "send" and request.get("_dp_send_key") is not None:
            envelope["_dp_send_key"] = request["_dp_send_key"]
        if (
            dp_type == "register_destinations"
            and request.get("_dp_register_key") is not None
        ):
            envelope["_dp_register_key"] = request["_dp_register_key"]
        if dp_type == "wait_metadata" and request.get("_dp_metadata_key") is not None:
            envelope["_dp_metadata_key"] = request["_dp_metadata_key"]

    if dp_type == "encode":
        envelope["_dp_generation"] = generation
    # pyzmq async send isn't safe for concurrent senders.
    try:
        async with send_lock:
            await async_sock_send(send_sock, wrap_as_pickle(envelope))
    except Exception:
        logger.error(
            f"DP worker {dp_rank} failed to send envelope for "
            f"req_id={request.get('req_id', '?')}",
            exc_info=True,
        )


def _sched_is_executing(sched: Optional[EncoderScheduler], req_id: str) -> bool:
    if sched is None or not req_id:
        return False
    fn = getattr(sched, "is_executing", None)
    return bool(fn(req_id)) if callable(fn) else False


async def _sched_wait_execution_finished(
    sched: Optional[EncoderScheduler], req_id: str
) -> None:
    if sched is None or not req_id:
        return
    fn = getattr(sched, "wait_execution_finished", None)
    if callable(fn):
        await fn(req_id)


async def _retire_abandoned_encode(
    enc: MMEncoder,
    encode_task: Optional[asyncio.Task],
    req_id: str,
    sched: Optional[EncoderScheduler] = None,
) -> bool:
    """Retire an abandoned request, skipping queued ViT work when still pending.

    Returns ``True`` if the request was cancelled while still queued (before
    GPU ViT execution started), ``False`` otherwise.
    """
    try:
        if sched is not None and sched.cancel_queued(req_id):
            await enc.release_request(req_id)
            return True
        if encode_task is None or not encode_task.done():
            await enc.abandon_request(req_id)
        else:
            await enc.release_request(req_id)
    except Exception:
        logger.exception("Failed to release abandoned encoder DP request %s", req_id)
    return False


class _PendingEncodeQueue:
    """FIFO queue for DP worker encodes with O(1) cancellation drop.

    When a queued encode is cancelled while ``inflight_sem`` is saturated,
    removing its slot here immediately drops both the queue entry and the
    request payload reference so cancelled media cannot accumulate in memory.
    """

    def __init__(self) -> None:
        self._items: OrderedDict[
            int, Tuple[Optional[dict], str, Optional[dict]]
        ] = OrderedDict()
        self._seq = 0
        self._has_items = asyncio.Event()

    def put_nowait(
        self,
        request: dict,
        dp_type: str,
        queued_entry: Optional[dict],
    ) -> int:
        seq = self._seq
        self._seq += 1
        # Store the request payload only inside queued_entry["request"] when
        # tracked so cancellation drops the single reference immediately.
        payload = None if queued_entry is not None else request
        self._items[seq] = (payload, dp_type, queued_entry)
        self._has_items.set()
        return seq

    def remove(self, seq: int) -> None:
        self._items.pop(seq, None)
        if not self._items:
            self._has_items.clear()

    async def get(self) -> Tuple[Optional[dict], str, Optional[dict]]:
        while not self._items:
            self._has_items.clear()
            await self._has_items.wait()
        _seq, item = self._items.popitem(last=False)
        if not self._items:
            self._has_items.clear()
        return item

    def __len__(self) -> int:
        return len(self._items)


class _DPWorkerReleaseTracker:
    """Track in-flight, completed, and overtaken DP worker encode releases.

    Keeps ``enc.abandoned_req_ids`` leak-free when ``/release`` arrives after
    ``encode_task`` has already finished (hit in ``completed_req_ids``) or
    overtakes the encode envelope across independent ZMQ sockets
    (``pre_released_req_ids``).
    """

    def __init__(
        self,
        enc: MMEncoder,
        sched: Optional[EncoderScheduler],
        send_release_ack,
        *,
        max_recent: int = _DP_WORKER_RECENT_REQ_CAP,
    ) -> None:
        self.enc = enc
        self.sched = sched
        self._send_release_ack = send_release_ack
        self._max_recent = max_recent
        self.encode_tasks: Dict[str, Tuple[asyncio.Task, Optional[int]]] = {}
        self.queued_entries: Dict[str, dict] = {}
        self._queued_on_cancel: Dict[str, Callable[[], None]] = {}
        self.pre_released_req_ids: OrderedDict[str, Optional[int]] = OrderedDict()
        self.completed_req_ids: OrderedDict[str, Optional[int]] = OrderedDict()
        self._executing_watchers: Dict[str, asyncio.Task] = {}

    def has_pending_encodes(self) -> bool:
        # Dequeue and task registration happen without an intervening await.
        return bool(self.queued_entries or self.encode_tasks)

    def _remember_bounded(
        self, store: OrderedDict, req_id: str, generation: Optional[int]
    ) -> None:
        store[req_id] = generation
        store.move_to_end(req_id)
        while len(store) > self._max_recent:
            store.popitem(last=False)

    def mark_queued(
        self,
        req_id: str,
        request: dict,
        *,
        on_cancel: Optional[Callable[[], None]] = None,
    ) -> dict:
        entry = {"req_id": req_id, "request": request, "cancelled": False}
        self.queued_entries[req_id] = entry
        if on_cancel is not None:
            self._queued_on_cancel[req_id] = on_cancel
        else:
            self._queued_on_cancel.pop(req_id, None)
        return entry

    def set_queued_on_cancel(
        self, req_id: str, entry: dict, on_cancel: Callable[[], None]
    ) -> None:
        if self.queued_entries.get(req_id) is entry:
            self._queued_on_cancel[req_id] = on_cancel

    def discard_queued(self, req_id: str, entry: Optional[dict] = None) -> None:
        if entry is None or self.queued_entries.get(req_id) is entry:
            self.queued_entries.pop(req_id, None)
            self._queued_on_cancel.pop(req_id, None)

    def consume_pre_released(
        self, req_id: str, generation: Optional[int] = None
    ) -> bool:
        if (
            req_id in self.pre_released_req_ids
            and self.pre_released_req_ids[req_id] == generation
        ):
            self.pre_released_req_ids.pop(req_id)
            self.enc.clear_abandoned_request(req_id)
            return True
        return False

    def watch_executing_encode(
        self, req_id: str, generation: Optional[int] = None
    ) -> None:
        if not req_id or self.sched is None or req_id in self._executing_watchers:
            return

        async def _wait_and_ack() -> None:
            try:
                await _sched_wait_execution_finished(self.sched, req_id)
                try:
                    await self.enc.release_request(req_id)
                except Exception:
                    logger.exception(
                        "Failed to release timed-out executing DP request %s", req_id
                    )
                self.enc.clear_abandoned_request(req_id)
                await self._send_release_ack(
                    req_id, generation=generation, cancelled=False
                )
            finally:
                self._executing_watchers.pop(req_id, None)

        self._executing_watchers[req_id] = asyncio.create_task(_wait_and_ack())

    def register_encode_task(
        self, req_id: str, task: asyncio.Task, generation: Optional[int] = None
    ) -> None:
        self.encode_tasks[req_id] = (task, generation)

        def _forget_encode_task(
            completed_task: asyncio.Task, request_id: str = req_id
        ) -> None:
            if self.encode_tasks.get(request_id) != (completed_task, generation):
                return
            self.encode_tasks.pop(request_id)
            self._remember_bounded(self.completed_req_ids, request_id, generation)
            if not _sched_is_executing(self.sched, request_id):
                self.enc.clear_abandoned_request(request_id)

        task.add_done_callback(_forget_encode_task)

    async def handle_release(
        self, req_id: str, generation: Optional[int] = None
    ) -> None:
        encode_task, active_generation = self.encode_tasks.get(req_id, (None, None))
        queued = self.queued_entries.get(req_id)
        if queued is not None and queued["request"].get("_dp_generation") != generation:
            return
        if encode_task is not None and active_generation != generation:
            return
        completed = self.completed_req_ids.get(req_id)
        if completed is not None and (generation is None or generation < completed):
            return
        if encode_task is None:
            queued = self.queued_entries.pop(req_id, None)
            on_cancel = self._queued_on_cancel.pop(req_id, None)
            if queued is not None:
                queued["cancelled"] = True
                queued["request"] = None
                if on_cancel is not None:
                    on_cancel()
                self.enc.clear_abandoned_request(req_id)
                try:
                    await self.enc.release_request(req_id)
                except Exception:
                    logger.exception(
                        "Failed to release queued encoder DP request %s", req_id
                    )
                await self._send_release_ack(
                    req_id, generation=generation, cancelled=True
                )
                return
            if _sched_is_executing(self.sched, req_id):
                self.watch_executing_encode(req_id, generation)
                return
            if req_id in self.completed_req_ids and completed == generation:
                # Encode already finished and was popped from encode_tasks:
                # release any staged state without leaking into abandoned_req_ids.
                try:
                    await self.enc.release_request(req_id)
                except Exception:
                    logger.exception(
                        "Failed to release completed encoder DP request %s", req_id
                    )
                await self._send_release_ack(
                    req_id, generation=generation, cancelled=False
                )
                return
            # /release overtook the encode across independent ZMQ sockets:
            # record synchronously before any await so recv_sock drops it
            # before ViT runs, without leaking into enc.abandoned_req_ids.
            self._remember_bounded(self.pre_released_req_ids, req_id, generation)
            try:
                await self.enc.release_request(req_id)
            except Exception:
                logger.exception(
                    "Failed to release pre-released encoder DP request %s", req_id
                )
            return

        # Mark abandoned synchronously before any await so a task that was just
        # spawned (dequeued + registered) but has not yet entered sched.submit()
        # or GPU forward aborts immediately instead of entering batch_encode.
        if not encode_task.done() and not _sched_is_executing(self.sched, req_id):
            abandoned_ids = getattr(self.enc, "abandoned_req_ids", None)
            if isinstance(abandoned_ids, set):
                abandoned_ids.add(req_id)

        cancelled_queued = await _retire_abandoned_encode(
            self.enc, encode_task, req_id, sched=self.sched
        )
        if cancelled_queued:
            self.enc.clear_abandoned_request(req_id)
            await self._send_release_ack(req_id, generation=generation, cancelled=True)
            return
        if not encode_task.done() or _sched_is_executing(self.sched, req_id):
            # GPU forward is already running; watch_executing_encode (or normal
            # completion envelope) clears dispatcher accounting after GPU finishes.
            if _sched_is_executing(self.sched, req_id):
                self.watch_executing_encode(req_id, generation)
            return
        self.enc.clear_abandoned_request(req_id)
        await self._send_release_ack(req_id, generation=generation, cancelled=False)


async def _send_release_ack_with_retry(
    send_sock,
    send_lock: asyncio.Lock,
    dp_rank: int,
    req_id: str,
    *,
    cancelled: bool,
    generation: Optional[int] = None,
    max_attempts: int = 5,
    base_delay_s: float = 0.05,
) -> bool:
    """Idempotently deliver ``_DP_RELEASE_ACK`` with bounded exponential backoff."""
    envelope = {
        "req_id": req_id,
        "_dp_type": _DP_RELEASE_ACK,
        "cancelled": cancelled,
    }
    if generation is not None:
        envelope["_dp_generation"] = generation
    payload = wrap_as_pickle(envelope)
    attempts = max(1, int(max_attempts))
    for attempt in range(attempts):
        try:
            async with send_lock:
                await async_sock_send(send_sock, payload)
            return True
        except asyncio.CancelledError:
            raise
        except Exception:
            if attempt + 1 >= attempts:
                logger.error(
                    f"DP worker {dp_rank} failed to send release ack for "
                    f"req_id={req_id} after {attempts} attempts",
                    exc_info=True,
                )
                return False
            delay = min(base_delay_s * (2**attempt), 0.5)
            logger.warning(
                f"DP worker {dp_rank} failed to send release ack for "
                f"req_id={req_id} (attempt {attempt + 1}/{attempts}); "
                f"retrying in {delay:.3f}s",
                exc_info=True,
            )
            await asyncio.sleep(delay)
    return False


async def run_dp_worker(
    server_args: ServerArgs,
    dp_rank: int,
    gpu_id: int,
    dispatch_path: str,
    release_path: str,
    result_path: str,
):
    logger.info(
        f"DP worker {dp_rank} starting on gpu_id={gpu_id} "
        f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')})"
    )

    # gpu_id is the device chosen by maybe_reindex_device_id in the parent:
    # 0 when CVD is pinned to one GPU, else the absolute id.
    enc = MMEncoder(
        server_args,
        dist_init_method=f"tcp://127.0.0.1:{get_free_port()}",
        rank=0,
        gpu_id=gpu_id,
    )

    if get_observability().enable_metrics:
        set_prometheus_multiproc_dir()
        labels = {
            "model_name": get_serving().served_model_name,
            "dp_rank": str(dp_rank),
        }
        if get_observability().extra_metric_labels:
            labels.update(get_observability().extra_metric_labels)
        server_module.encoder_metrics_collector = EncoderMetricsCollector(labels)
        enc.dp_rank = dp_rank

    max_batch_size, coalesce_same_turn = _resolve_encoder_batch_policy(
        enc.model_type,
        ENCODER_MAX_BATCH_SIZE,
        ENCODER_MAX_BATCH_SIZE_EXPLICIT,
    )
    sched = EncoderScheduler(
        encoder=enc,
        send_sockets=[],
        max_batch_size=max_batch_size,
        coalesce_same_turn=coalesce_same_turn,
    )

    ctx = zmq.asyncio.Context(2)
    recv_sock = get_zmq_socket(ctx, zmq.PULL, dispatch_path, False)
    release_sock = get_zmq_socket(ctx, zmq.PULL, release_path, False)
    send_sock = get_zmq_socket(ctx, zmq.PUSH, result_path, False)
    send_lock = asyncio.Lock()
    inflight: Set[asyncio.Task] = set()
    release_tasks: Set[asyncio.Task] = set()

    async def _send_release_ack(
        req_id: str, *, cancelled: bool, generation: Optional[int]
    ) -> None:
        await _send_release_ack_with_retry(
            send_sock,
            send_lock,
            dp_rank,
            req_id,
            generation=generation,
            cancelled=cancelled,
        )

    release_tracker = _DPWorkerReleaseTracker(enc, sched, _send_release_ack)

    async def listen_for_releases() -> None:
        # Cleanup must not wait behind the bounded encode queue: under a
        # cancellation burst every normal worker slot may already be occupied.
        while True:
            try:
                request = await async_sock_recv(release_sock)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.error(f"DP worker {dp_rank} release recv error", exc_info=True)
                continue
            if not isinstance(request, dict) or not request.get("req_id"):
                logger.error(f"DP worker {dp_rank} received malformed release request")
                continue
            req_id = request["req_id"]
            task = asyncio.create_task(
                release_tracker.handle_release(req_id, request.get("_dp_generation"))
            )
            release_tasks.add(task)
            task.add_done_callback(release_tasks.discard)

    # Gate only encode requests with max_inflight; control messages (health_encode,
    # start/stop_profile, register_destinations, wait_metadata, send) bypass
    # inflight_sem and recv_sock continues draining into encode_queue so a queued
    # encode cannot head-of-line block health_encode.
    # max_inflight should be at least max_batch_size or batching degrades.
    max_inflight = envs.SGLANG_ENCODER_DP_WORKER_MAX_INFLIGHT.get()
    if max_inflight < max_batch_size:
        logger.warning(
            f"SGLANG_ENCODER_DP_WORKER_MAX_INFLIGHT={max_inflight} is below "
            f"the effective encoder max_batch_size={max_batch_size}; the encoder "
            f"will never assemble a full batch."
        )
    inflight_sem = asyncio.Semaphore(max_inflight)
    encode_queue = _PendingEncodeQueue()

    def _spawn_request_task(
        req: dict, dp_type: str, *, release_sem: bool = False
    ) -> asyncio.Task:
        async def _run():
            try:
                await _dp_worker_handle_request(
                    enc,
                    sched,
                    send_sock,
                    send_lock,
                    dp_rank,
                    req,
                    dp_type,
                    release_tracker=release_tracker,
                )
            finally:
                if release_sem:
                    inflight_sem.release()

        task = asyncio.create_task(_run())
        inflight.add(task)
        task.add_done_callback(inflight.discard)
        if dp_type == "encode":
            req_id = req.get("req_id")
            if req_id:
                release_tracker.register_encode_task(
                    req_id, task, req.get("_dp_generation")
                )
        return task

    def _queue_pre_released_ack(req_id: str, generation: Optional[int]) -> None:
        ack_task = asyncio.create_task(
            _send_release_ack(req_id, generation=generation, cancelled=True)
        )
        release_tasks.add(ack_task)
        ack_task.add_done_callback(release_tasks.discard)

    async def _dispatch_encodes() -> None:
        while True:
            # Acquire a slot before popping so a saturated semaphore never pins
            # a dequeued media payload on this coroutine's stack while releases
            # drain encode_queue.
            await inflight_sem.acquire()
            acquired = True
            try:
                payload, dp_type, queued_entry = await encode_queue.get()
                request = (
                    queued_entry.get("request")
                    if queued_entry is not None
                    else payload
                )
                req_id = (
                    queued_entry.get("req_id")
                    if queued_entry is not None
                    else (request.get("req_id") if isinstance(request, dict) else None)
                )
                if queued_entry is not None and (
                    queued_entry["cancelled"] or request is None
                ):
                    continue
                if queued_entry is not None and req_id:
                    release_tracker.discard_queued(req_id, queued_entry)
                if (
                    dp_type == "encode"
                    and req_id
                    and release_tracker.consume_pre_released(
                        req_id, request.get("_dp_generation")
                    )
                ):
                    _queue_pre_released_ack(req_id, request.get("_dp_generation"))
                    continue
                if request is None:
                    continue
                _spawn_request_task(request, dp_type, release_sem=True)
                acquired = False
            finally:
                # The task owns the request now. Do not pin its media in this
                # frame while waiting for the next slot or queue entry.
                payload = queued_entry = request = None
                if acquired:
                    inflight_sem.release()

    sched.start()
    release_listener_task = asyncio.create_task(listen_for_releases())
    encode_dispatcher_task = asyncio.create_task(_dispatch_encodes())
    logger.info(f"DP worker {dp_rank} ready")

    try:
        while True:
            try:
                request = await async_sock_recv(recv_sock)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.error(f"DP worker {dp_rank} recv error", exc_info=True)
                continue
            if not isinstance(request, dict):
                logger.error(
                    f"DP worker {dp_rank} received non-dict request "
                    f"({type(request).__name__}); dropping"
                )
                continue
            dp_type = request.pop("_dp_type", "encode")
            if dp_type in _DP_CONTROL_TYPES:
                _spawn_request_task(request, dp_type, release_sem=False)
                request = None
                continue
            req_id = request.get("req_id")
            if (
                dp_type == "encode"
                and req_id
                and release_tracker.consume_pre_released(
                    req_id, request.get("_dp_generation")
                )
            ):
                _queue_pre_released_ack(req_id, request.get("_dp_generation"))
                request = None
                continue
            queued_entry = (
                release_tracker.mark_queued(req_id, request)
                if dp_type == "encode" and req_id
                else None
            )
            seq = encode_queue.put_nowait(request, dp_type, queued_entry)
            if queued_entry is not None and req_id:
                release_tracker.set_queued_on_cancel(
                    req_id,
                    queued_entry,
                    lambda s=seq: encode_queue.remove(s),
                )
            # Drop the local stack reference immediately so cancelling the
            # queued entry before the next recv() makes the payload GC-eligible.
            request = None
            queued_entry = None
    finally:
        release_listener_task.cancel()
        encode_dispatcher_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await release_listener_task
        with contextlib.suppress(asyncio.CancelledError):
            await encode_dispatcher_task
        for task in list(inflight):
            task.cancel()
        for task in list(release_tasks):
            task.cancel()
        await asyncio.gather(*inflight, *release_tasks, return_exceptions=True)
        ctx.destroy(linger=0)


def launch_dp_worker(
    server_args: ServerArgs,
    dp_rank: int,
    gpu_id: int,
    dispatch_path: str,
    release_path: str,
    result_path: str,
):
    publish(server_args, role="encoder")
    try:
        configure_logger(server_args, prefix=f" encode_dp_worker[{dp_rank}]")
        asyncio.run(
            run_dp_worker(
                server_args,
                dp_rank,
                gpu_id,
                dispatch_path,
                release_path,
                result_path,
            )
        )
    except KeyboardInterrupt:
        logger.info(f"DP worker {dp_rank} exiting")
    except Exception:
        traceback.print_exc()


def launch_local_runtime(server_args: ServerArgs) -> EncoderRuntime:
    """Launch the current non-DP Scheduler and TP Encoder group.

    This function owns backend construction only.  HTTP/gRPC middleware,
    service registration, and network serving remain Transport concerns.
    """
    if get_parallel().num_dp_ranks > 1:
        raise ValueError(
            "launch_local_runtime requires a single DP rank; got "
            f"num_dp_ranks={get_parallel().num_dp_ranks}."
        )

    # Set up prometheus metrics.
    if get_observability().enable_metrics:
        set_prometheus_multiproc_dir()
        labels = {
            "model_name": get_serving().served_model_name,
            "dp_rank": "0",
        }
        if get_observability().extra_metric_labels:
            labels.update(get_observability().extra_metric_labels)
        server_module.encoder_metrics_collector = EncoderMetricsCollector(labels)

    process_context = mp.get_context("spawn")
    zmq_context = zmq.Context(10)
    ipc_path_prefix = random_uuid()
    port_args = PortArgs.init_new(server_args)
    if get_parallel().dist_init_addr:
        dist_init_method = NetworkAddress.parse(get_parallel().dist_init_addr).to_tcp()
    else:
        dist_init_method = NetworkAddress(
            get_serving().host or "127.0.0.1", port_args.nccl_port
        ).to_tcp()

    if get_observability().enable_trace:
        process_tracing_init(
            get_observability().otlp_traces_endpoint,
            get_observability().otlp_service_name,
            trace_modules=get_observability().trace_modules,
        )
        trace_set_thread_info("Encoder")

    send_sockets: List[zmq.Socket] = []
    tp_processes: List[mp.Process] = []
    for rank in range(1, get_parallel().tp_size):
        schedule_path = f"ipc:///tmp/{ipc_path_prefix}_schedule_{rank}"
        send_sockets.append(
            get_zmq_socket(zmq_context, zmq.PUSH, schedule_path, bind=False)
        )
        process = process_context.Process(
            target=launch_encoder,
            args=(server_args, schedule_path, dist_init_method, rank),
            daemon=True,
        )
        process.start()
        tp_processes.append(process)

    encoder = MMEncoder(server_args, dist_init_method=dist_init_method)
    max_batch_size, coalesce_same_turn = _resolve_encoder_batch_policy(
        encoder.model_type,
        ENCODER_MAX_BATCH_SIZE,
        ENCODER_MAX_BATCH_SIZE_EXPLICIT,
    )
    scheduler = EncoderScheduler(
        encoder,
        send_sockets,
        max_batch_size=max_batch_size,
        coalesce_same_turn=coalesce_same_turn,
    )
    return EncoderRuntime(
        encoder=encoder,
        scheduler=scheduler,
        send_sockets=send_sockets,
        zmq_context=zmq_context,
        tp_processes=tp_processes,
    )


def launch_dp_runtime(server_args: ServerArgs) -> DPDispatcher:
    """Launch the protocol-neutral DP backend and return its dispatcher.

    HTTP uses this entry point today.  gRPC can reuse it later without
    importing HTTP application state or Uvicorn.
    """
    if get_parallel().dp_size <= 1 or get_parallel().tp_size != 1:
        raise ValueError(
            "Encoder DP mode requires --dp-size > 1 and --tp-size 1; got "
            f"dp_size={get_parallel().dp_size}, tp_size={get_parallel().tp_size}."
        )
    num_dp_ranks = get_parallel().num_dp_ranks
    logger.info(f"Launching encoder in DP mode: num_dp_ranks={num_dp_ranks}")

    # DP mode: workers (subprocesses) write metrics to the shared multiproc dir;
    # the main process exposes the aggregated /metrics endpoint.
    if get_observability().enable_metrics:
        set_prometheus_multiproc_dir()

    ctx = mp.get_context("spawn")
    ipc_prefix = random_uuid()
    async_zmq_ctx = zmq.asyncio.Context(num_dp_ranks + 1)

    result_path = f"ipc:///tmp/{ipc_prefix}_dp_result"
    result_socket = get_zmq_socket(async_zmq_ctx, zmq.PULL, result_path, True)
    dispatch_sockets: List[zmq.asyncio.Socket] = [
        get_zmq_socket(
            async_zmq_ctx, zmq.PUSH, f"ipc:///tmp/{ipc_prefix}_dp_dispatch_{r}", True
        )
        for r in range(num_dp_ranks)
    ]
    release_sockets: List[zmq.asyncio.Socket] = [
        get_zmq_socket(
            async_zmq_ctx, zmq.PUSH, f"ipc:///tmp/{ipc_prefix}_dp_release_{r}", True
        )
        for r in range(num_dp_ranks)
    ]

    worker_processes: List[mp.Process] = []

    def _kill_workers():
        for process in worker_processes:
            if process.is_alive():
                process.kill()
        for process in worker_processes:
            process.join(timeout=5)

    # Register atexit BEFORE spawn loop so partial spawns get reaped on
    # exception (atexit holds the list ref and reads it at exit time).
    atexit.register(_kill_workers)

    for dp_rank in range(num_dp_ranks):
        gpu_id = get_device().base_gpu_id + dp_rank
        # Pin the device parent-side around spawn (same convention as the
        # scheduler launcher and DP controller) so the child inherits
        # CUDA_VISIBLE_DEVICES from its first instruction, before any import
        # can enumerate CUDA. No-op unless SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS
        # is set, in which case gpu_id is reindexed to 0 and CVD is pinned.
        with maybe_reindex_device_id(gpu_id) as gpu_id:
            process = ctx.Process(
                target=launch_dp_worker,
                args=(
                    server_args,
                    dp_rank,
                    gpu_id,
                    f"ipc:///tmp/{ipc_prefix}_dp_dispatch_{dp_rank}",
                    f"ipc:///tmp/{ipc_prefix}_dp_release_{dp_rank}",
                    result_path,
                ),
                daemon=False,
            )
            process.start()
        worker_processes.append(process)

    labels = {"model_name": get_serving().served_model_name}
    if get_observability().extra_metric_labels:
        labels.update(get_observability().extra_metric_labels)
    return DPDispatcher(
        num_dp_ranks,
        dispatch_sockets,
        release_sockets,
        result_socket,
        worker_processes,
        enable_metrics=get_observability().enable_metrics,
        labels=labels,
    )
