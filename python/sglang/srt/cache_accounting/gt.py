# SPDX-License-Identifier: Apache-2.0
"""Theoretical prompt-cache hits, shared by every user ("shadow ledger").

At a request's first output, one Redis script records which complete 256-token
prompt blocks appeared in any request during the statistics window
(SGLANG_CACHE_GT_WINDOW_HOURS, 2 to 24 hours, default 6) and makes this
request's blocks visible for the next window. Within that hit prefix it also
reports the blocks last seen during the previous two hours, hour and five
minutes; the 2-hour prefix and its concurrent blocks are those of a 2-hour
window, whatever the window. Workers sharing one Redis must use the same
window: each window keeps its own keys.

A non-streaming request's first output reaches the tokenizer only after
SGLANG_FORCE_STREAM_INTERVAL tokens (default 50) or at finish, so its decision
and its writes come that much later than a streaming request's: blocks others
write in between count as hits (and as concurrent). Results are observations
only: they never change billing or usage, and are exposed through the
internal ``X-Sgl-Cache-Gt`` header of OpenAI-compatible responses,
``meta_info`` of native ``/generate`` responses, and Prometheus metrics.

Blocks are chained exactly like ``page_cache.build_page_cache_plan`` (same text
and media encodings), with a separate domain and without a user identity. The
chain is computed page by page instead of token by token.
"""

import asyncio
import hashlib
import logging
import math
import struct
import time
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from sglang.srt.cache_accounting.page_cache import (
    CACHE_BLOCK_SIZE,
    CacheMediaSpan,
    _text,
    _validate_media_spans,
)

logger = logging.getLogger(__name__)

GT_HEADER = "X-Sgl-Cache-Gt"
# The window always covers the 2-hour hit prefix, the header's "h".
GT_MIN_WINDOW_HOURS = 2
GT_MAX_WINDOW_HOURS = 24
GT_DEFAULT_WINDOW_HOURS = 6  # SGLANG_CACHE_GT_WINDOW_HOURS when unset
# Keys of the 2-hour window; see gt_key_prefix.
GT_KEY_PREFIX = b"g1:"
GT_STATUSES = ("ok", "err", "media", "skip")
_HOUR_MS = 3_600_000
_TWO_HOURS_MS = 2 * _HOUR_MS
_GT_DOMAIN = b"sglang:cache-gt:v1\x00"
_ERROR_PAUSE_SECONDS = 5.0
# Connections opened before the first request needs one (see warm_up).
_WARM_CONNECTIONS = 4
# Text after the first media item: b"t" + big-endian uint32, as in page_cache.
_TYPED_TEXT = np.dtype([("t", "S1"), ("v", ">u4")])
# Same clock as sglang.srt.observability.req_time_stats.monotonic_time, which
# stamps GenerateReqInput.received_time.
_clock = time.perf_counter


def chain_page_digests(
    input_ids: Sequence[int],
    domain: bytes,
    identity: bytes,
    media_spans: Sequence[CacheMediaSpan] = (),
    page_size: int = CACHE_BLOCK_SIZE,
) -> list[bytes]:
    """Page-wise equivalent of ``build_page_cache_plan``'s cumulative encoding.

    With page_cache's ``_DOMAIN`` and its identity bytes, the hex digests equal
    the ledger's page keys. Partial final pages are excluded; every non-media
    token, including the tail, must be an unsigned 32-bit integer.
    """
    if type(page_size) is not int or page_size < 1:
        raise ValueError("page_size must be a positive integer")
    try:
        ids = np.asarray(input_ids)
    except (OverflowError, TypeError) as exc:
        raise ValueError("input_ids must contain integer tokens") from exc
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("input_ids must contain integer tokens")
    spans = _validate_media_spans(media_spans, len(ids))
    covered = np.zeros(len(ids), dtype=bool)
    for span in spans:
        covered[span.start : span.end] = True
    text = ids[~covered]
    if text.size and (int(text.min()) < 0 or int(text.max()) > 0xFFFFFFFF):
        raise ValueError("input_ids must contain unsigned 32-bit integer tokens")

    previous = hashlib.sha256(domain + identity + struct.pack(">Q", page_size)).digest()
    first_media = spans[0].start if spans else None
    digests = []
    span_index = 0
    for start in range(0, len(ids) // page_size * page_size, page_size):
        end = start + page_size
        # The page holding the first media token and every later page are typed.
        typed = first_media is not None and first_media < end
        page_hash = hashlib.sha256(
            domain + (b"media-page\x00" if typed else b"page\x00") + previous
        )
        if not typed:
            page_hash.update(ids[start:end].astype(">u4").tobytes())
        else:
            while span_index < len(spans) and spans[span_index].end <= start:
                span_index += 1
            position, index = start, span_index
            while position < end:
                span = spans[index] if index < len(spans) else None
                if span is not None and span.start <= position:
                    stop = min(span.end, end)
                    if position == span.start:
                        page_hash.update(
                            b"m"
                            + struct.pack(">Q", span.end - span.start)
                            + bytes.fromhex(span.digest)
                        )
                        position += 1
                    page_hash.update(b"c" * (stop - position))
                    position = stop
                    if stop == span.end:
                        index += 1
                else:
                    stop = min(span.start, end) if span is not None else end
                    rows = np.empty(stop - position, dtype=_TYPED_TEXT)
                    rows["t"] = b"t"
                    rows["v"] = ids[position:stop]
                    page_hash.update(rows.tobytes())
                    position = stop
        previous = page_hash.digest()
        digests.append(previous)
    return digests


def gt_key_prefix(window_hours: int) -> bytes:
    """Redis key prefix of the ledger kept over ``window_hours``.

    The script reads a block's last appearance back from its TTL, so workers
    with different windows must never share keys. The 2-hour window keeps the
    first version's prefix: an upgrade that keeps it changes nothing in Redis.
    """
    if window_hours == GT_MIN_WINDOW_HOURS:
        return GT_KEY_PREFIX
    return b"g%dh:" % window_hours


def build_gt_keys(
    input_ids: Sequence[int],
    namespace: str,
    media_spans: Sequence[CacheMediaSpan] = (),
    prefix: bytes = GT_KEY_PREFIX,
) -> tuple[bytes, ...]:
    """Redis keys of the complete 256-token blocks, in prefix order."""
    identity = _text("namespace", namespace)
    return tuple(
        prefix + digest[:16]
        for digest in chain_page_digests(input_ids, _GT_DOMAIN, identity, media_spans)
    )


def _text_keys(
    input_ids: Sequence[int], namespace: str, prefix: bytes
) -> Optional[tuple[bytes, ...]]:
    """Keys of a text prompt, or None (logged) when it is not a token sequence."""
    try:
        return build_gt_keys(input_ids, namespace, prefix=prefix)
    except (ValueError, TypeError, OverflowError) as exc:
        logger.warning(
            "Cache GT plan unavailable reason=invalid_input error_type=%s",
            type(exc).__name__,
        )
        return None


def _media_keys(
    metadata: Any, namespace: str, prompt_tokens: int, prefix: bytes
) -> tuple[bytes, ...]:
    """Keys from the Scheduler's final expanded input; ValueError if unusable."""
    if not isinstance(metadata, dict) or "input_ids" not in metadata:
        raise ValueError("Final multimodal input is unavailable")
    spans = [CacheMediaSpan(*span) for span in metadata["media_spans"]]
    if not spans:
        raise ValueError("Missing multimodal content identities")
    if len(metadata["input_ids"]) != prompt_tokens:
        raise ValueError("Final multimodal input length differs")
    return build_gt_keys(metadata["input_ids"], namespace, spans, prefix)


@dataclass(frozen=True)
class GtResult:
    """One request's outcome; token counts are whole 256-token blocks.

    ``hit_tokens`` is the prefix seen during the previous two hours, and
    ``hit_window_tokens`` the one seen during the ``window_hours`` window. A
    result without a window (``window_hours`` 0) reports only the former.
    """

    status: str
    prompt_tokens: int = 0
    hit_tokens: int = 0
    concurrent_tokens: int = 0
    hit_1h_tokens: int = 0
    hit_5m_tokens: int = 0
    window_hours: int = 0
    hit_window_tokens: int = 0

    def to_meta(self) -> dict:
        if self.status != "ok":
            return {"st": self.status}
        meta = {
            "st": "ok",
            "p": self.prompt_tokens,
            "h": self.hit_tokens,
            "c": self.concurrent_tokens,
            "h1": self.hit_1h_tokens,
            "m5": self.hit_5m_tokens,
        }
        if self.window_hours:
            meta["w"] = self.window_hours
            meta["hw"] = self.hit_window_tokens
        return meta


_LATE = GtResult("late")


def format_gt_header(meta: Any) -> Optional[str]:
    """Serialize ``meta_info["cache_gt"]`` for X-Sgl-Cache-Gt; None if absent."""
    if not isinstance(meta, dict) or meta.get("st") not in (*GT_STATUSES, "late"):
        return None
    if meta["st"] != "ok":
        return f"v=1;st={meta['st']}"
    fields = ("p", "h", "c", "h1", "m5")
    if "w" in meta or "hw" in meta:
        fields += ("w", "hw")
    if any(type(meta.get(name)) is not int or meta[name] < 0 for name in fields):
        return None
    return "v=1;st=ok;" + ";".join(f"{name}={meta[name]}" for name in fields)


# KEYS are the request's complete blocks in prefix order. ARGV: window (ms, whole
# hours from 2 to 24), milliseconds since the request reached this worker (the
# caller caps it at 2 hours). A block's TTL is last appearance + window, so the
# last appearance is now - (window - PTTL). Its value is the time (ms) it last
# entered a 2-hour ledger: blocks of the request's 2-hour hit prefix keep it,
# and the script writes the current time to every other block, as a 2-hour
# ledger would. Blocks of the 2-hour hit prefix that entered after the request
# arrived are concurrent. One request touches its whole prefix at once: earlier
# blocks are never older, which keeps hits a prefix without a root lock, and
# concurrently written blocks a suffix of the hits.
_GT_LUA = r"""
local w = tonumber(ARGV[1])
local elapsed = tonumber(ARGV[2])
if #ARGV ~= 2 or #KEYS < 1 or not w or w < 7200000 or w > 86400000
    or w % 3600000 ~= 0 or not elapsed or elapsed < 0
    or elapsed ~= math.floor(elapsed) then
    return redis.error_reply('invalid cache gt arguments')
end
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local arrival = now - elapsed
local hit, concurrent, hit_2h, hit_1h, hit_5m = 0, 0, 0, 0, 0
local i = 1
while i <= #KEYS do
    local pttl = redis.call('PTTL', KEYS[i])
    if pttl < 0 then
        break
    end
    local age = w - pttl
    local in_2h = hit_2h == hit and age <= 7200000
    local entered
    if in_2h then
        entered = tonumber(redis.call('GETEX', KEYS[i], 'PX', w))
    else
        entered = tonumber(redis.call('SET', KEYS[i], now, 'PX', w, 'GET'))
    end
    if not entered then
        -- Not written by this script: treat as missing and rewrite below.
        break
    end
    hit = hit + 1
    if in_2h then
        hit_2h = hit
        if entered > arrival then
            concurrent = concurrent + 1
        end
    end
    if hit_1h == hit - 1 and age <= 3600000 then
        hit_1h = hit
    end
    if hit_5m == hit - 1 and age <= 300000 then
        hit_5m = hit
    end
    i = i + 1
end
for j = i, #KEYS do
    redis.call('SET', KEYS[j], now, 'PX', w)
end
return {#KEYS, hit, concurrent, hit_2h, hit_1h, hit_5m}
"""


class CacheGtError(RuntimeError):
    """The theoretical-cache Redis operation did not return a usable result."""


class RedisGtStore:
    """Lazy async client for one standalone Redis; no retries, no cluster mode.

    A failed call drops the whole client, so the next call reconnects through
    the configured address. redis-py keeps a connection that got an error
    reply: one left on a demoted primary (its clients not killed, or a
    reconnect before the service moved) would answer READONLY to every write
    until the process restarts.
    """

    def __init__(
        self,
        redis_url: str,
        timeout_seconds: float = 0.5,
        username: Optional[str] = None,
        password: Optional[str] = None,
    ):
        if not isinstance(redis_url, str) or not redis_url:
            raise ValueError("redis_url must be nonempty")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be positive and finite")
        self._redis_url = redis_url
        self._timeout_seconds = timeout_seconds
        self._username = username
        self._password = password
        self._redis: Any = None
        self._script: Any = None
        self._standalone_checked = False

    def _client(self):
        if self._redis is None:
            from redis import asyncio as redis_async
            from redis.asyncio.retry import Retry
            from redis.backoff import NoBackoff

            self._redis = redis_async.from_url(
                self._redis_url,
                socket_timeout=self._timeout_seconds,
                socket_connect_timeout=self._timeout_seconds,
                decode_responses=False,
                retry=Retry(NoBackoff(), 0),
                retry_on_timeout=False,
                username=self._username,
                password=self._password,
                # redis-py 8 defaults to RESP3 with maintenance notifications:
                # each connect sends CLIENT MAINT_NOTIFICATIONS (Redis 7.4
                # answers ERR), and the pool stops replacing idle connections
                # the server closed, so every connection a failover killed
                # fails one call. RESP2 has neither.
                protocol=2,
            )
            self._script = self._redis.register_script(_GT_LUA)
        return self._redis, self._script

    async def account(
        self, keys: Sequence[bytes], *, elapsed_ms: int, window_ms: int
    ) -> tuple[int, int, int, int, int, int]:
        """Return block counts (total, hit_window, concurrent, hit_2h, hit_1h,
        hit_5m); concurrent blocks are counted within the 2-hour prefix.

        Raises CacheGtError when the outcome is unknown; a timed-out script may
        still have run.
        """
        if not keys:
            return (0, 0, 0, 0, 0, 0)
        client = None
        try:
            client, script = self._client()
            if not self._standalone_checked:
                await self._check_standalone(client)
            result = await asyncio.wait_for(
                script(keys=list(keys), args=[window_ms, elapsed_ms]),
                timeout=self._timeout_seconds,
            )
        except (asyncio.CancelledError, CacheGtError):
            raise
        except Exception as exc:
            await self._drop(client)
            raise CacheGtError(type(exc).__name__) from exc
        if (
            not isinstance(result, (list, tuple))
            or len(result) != 6
            or any(type(value) is not int for value in result)
        ):
            raise CacheGtError("invalid result")
        total, hit_window, concurrent, hit_2h, hit_1h, hit_5m = result
        if (
            total != len(keys)
            or not 0 <= hit_5m <= hit_1h <= hit_2h <= hit_window <= total
            or not 0 <= concurrent <= hit_2h
        ):
            raise CacheGtError("invalid result")
        return total, hit_window, concurrent, hit_2h, hit_1h, hit_5m

    async def _check_standalone(self, client) -> None:
        """Refuse a Redis Cluster: the multi-key script fails there (CROSSSLOT)."""
        from redis.exceptions import ResponseError

        try:
            info = await asyncio.wait_for(
                client.info("cluster"), timeout=self._timeout_seconds
            )
        except ResponseError:  # INFO not permitted, e.g. by an ACL: cannot check
            info = {}
        if info.get("cluster_enabled"):
            raise CacheGtError("Redis Cluster is unsupported; use a standalone Redis")
        self._standalone_checked = True

    async def warm_up(self, connections: int = _WARM_CONNECTIONS) -> None:
        """Open connections and load the script before requests need them.

        Otherwise a request's call on a new connection also pays the connect
        and the AUTH handshake, and on a server without the script (a new
        primary) NOSCRIPT and SCRIPT LOAD, which can exceed the header wait.
        """
        client = None
        try:
            client, _ = self._client()
            if not self._standalone_checked:
                await self._check_standalone(client)
            # Concurrent commands make the pool open one connection each.
            results = await asyncio.wait_for(
                asyncio.gather(
                    client.script_load(_GT_LUA),
                    *(client.ping() for _ in range(connections - 1)),
                    return_exceptions=True,
                ),
                timeout=self._timeout_seconds,
            )
            for result in results:
                if isinstance(result, Exception):
                    raise result
        except (asyncio.CancelledError, CacheGtError):
            raise
        except Exception as exc:
            await self._drop(client)
            raise CacheGtError(type(exc).__name__) from exc

    async def _drop(self, client) -> None:
        """Forget a failed client; the next call reconnects through the URL."""
        if client is None or client is not self._redis:
            return  # never created, or another call already replaced it
        self._redis = self._script = None
        try:
            await client.aclose()
        except Exception as exc:
            logger.debug(
                "Cache GT Redis close failed error_type=%s", type(exc).__name__
            )

    async def aclose(self) -> None:
        client, self._redis, self._script = self._redis, None, None
        if client is not None:
            await client.aclose()


@dataclass
class GtRequest:
    """Per-request shadow-ledger state, kept on the tokenizer's ReqState."""

    arrival: float  # _clock() seconds when the request reached this worker
    namespace: str
    multimodal: bool = False  # keys come from the Scheduler's final input
    status: Optional[str] = None  # decided without Redis ("skip")
    keys_task: Optional[asyncio.Task] = None  # text keys, hashed after dispatch
    task: Optional[asyncio.Task] = None
    started: float = 0.0
    result: Optional[GtResult] = None
    waited: bool = False

    @property
    def needs_input_metadata(self) -> bool:
        return self.status is None and self.multimodal


class CacheGtAccountant:
    """Runs one shadow-ledger decision per request beside the tokenizer.

    ``start`` is called from the batch-output receiver and never blocks it;
    ``attach`` lets a response wait at most ``wait_seconds`` after the first
    output before reporting "late". A late decision still completes and is
    counted in metrics, so later (non-streaming) outputs carry the real result.
    ``aclose`` waits at most ``close_wait_seconds`` for decisions in flight.
    ``window_hours`` selects the statistics window and, with it, the Redis keys.
    """

    def __init__(
        self,
        store: Any,
        *,
        wait_seconds: float,
        window_hours: int = GT_DEFAULT_WINDOW_HOURS,
        close_wait_seconds: float = 0.5,
        metrics: Any = None,
    ):
        for name, value in (
            ("wait_seconds", wait_seconds),
            ("close_wait_seconds", close_wait_seconds),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and nonnegative")
        if (
            type(window_hours) is not int
            or not GT_MIN_WINDOW_HOURS <= window_hours <= GT_MAX_WINDOW_HOURS
        ):
            raise ValueError(
                f"window_hours must be an integer from {GT_MIN_WINDOW_HOURS} "
                f"to {GT_MAX_WINDOW_HOURS}"
            )
        self._window_hours = window_hours
        self._window_ms = window_hours * _HOUR_MS
        self._key_prefix = gt_key_prefix(window_hours)
        self._store = store
        self._wait_seconds = wait_seconds
        self._close_wait_seconds = close_wait_seconds
        self._metrics = metrics
        self._tasks: set[asyncio.Task] = set()
        self._paused_until = 0.0
        self._closing = False
        self._warm = False  # the store's current client has been warmed up

    def track(
        self,
        *,
        arrival: Optional[float],
        supported: bool,
        multimodal: bool,
        namespace: str,
    ) -> GtRequest:
        """Decide before dispatch; multimodal requests need the final input.

        The first request, and the first one after a Redis error pause, also
        warms up the store in the background; its decision comes after prefill.
        """
        if not self._warm and not self._closing and _clock() >= self._paused_until:
            self._warm = True
            task = asyncio.create_task(self._warm_up())
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        return GtRequest(
            arrival=arrival if arrival is not None else _clock(),
            namespace=namespace,
            multimodal=multimodal,
            status=None if supported else "skip",
        )

    def prepare_text(
        self, request: GtRequest, input_ids: Optional[Sequence[int]]
    ) -> None:
        """Hash a text prompt in a worker thread without delaying dispatch.

        The first output needs the keys only after prefill, so the request is
        never held back for hashing. Pass the dispatched ``array("q")`` input
        so the thread reads its buffer instead of converting a Python list.
        """
        if self._closing or request.status is not None or request.multimodal:
            return
        if input_ids is None:
            request.status = "skip"
            return
        task = asyncio.create_task(
            asyncio.to_thread(
                _text_keys, input_ids, request.namespace, self._key_prefix
            )
        )
        request.keys_task = task
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        # A request aborted before its first output never awaits the keys.
        task.add_done_callback(lambda done: done.cancelled() or done.exception())

    def start(
        self,
        request: GtRequest,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        finish_reason: Any,
        input_metadata: Optional[dict] = None,
        rid: Optional[str] = None,
    ) -> None:
        """Begin the decision at the first output; same trigger as the ledger.

        For a non-streaming request that output comes after
        SGLANG_FORCE_STREAM_INTERVAL tokens or at finish, not at the first token.
        """
        if self._closing or request.task is not None or request.result is not None:
            return
        reason = finish_reason.get("type") if isinstance(finish_reason, dict) else None
        if reason in ("abort", "error"):
            return
        stopped_before_output = isinstance(finish_reason, dict) and bool(
            finish_reason.get("stop_excluded")
        )
        if completion_tokens <= 0 and not stopped_before_output:
            return
        request.started = _clock()
        if request.status is not None:
            request.result = GtResult(request.status)
            self._observe(request.result)
            return
        task = asyncio.create_task(
            self._decide(request, prompt_tokens, input_metadata, rid)
        )
        request.task = task
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _decide(
        self,
        request: GtRequest,
        prompt_tokens: int,
        input_metadata: Optional[dict],
        rid: Optional[str],
    ) -> GtResult:
        # Never fail a response because of this observation.
        try:
            result = await self._account(request, prompt_tokens, input_metadata, rid)
        except Exception as exc:
            logger.warning(
                "Cache GT failed rid=%s error_type=%s", rid, type(exc).__name__
            )
            result = GtResult("err")
        request.result = result
        self._observe(result)
        return result

    async def _account(
        self,
        request: GtRequest,
        prompt_tokens: int,
        input_metadata: Optional[dict],
        rid: Optional[str],
    ) -> GtResult:
        if request.multimodal:
            try:
                keys = await asyncio.to_thread(
                    _media_keys,
                    input_metadata,
                    request.namespace,
                    prompt_tokens,
                    self._key_prefix,
                )
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                logger.warning(
                    "Cache GT multimodal input unavailable rid=%s error_type=%s",
                    rid,
                    type(exc).__name__,
                )
                return GtResult("media")
        else:
            keys = await request.keys_task if request.keys_task is not None else None
            request.keys_task = None  # release the keys with the decision
        if keys is None or len(keys) != prompt_tokens // CACHE_BLOCK_SIZE:
            # Without a plan for the final prompt, writing would distort others.
            logger.warning(
                "Cache GT plan does not match the final prompt rid=%s prompt=%d",
                rid,
                prompt_tokens,
            )
            return GtResult("err")
        if keys and _clock() < self._paused_until:
            return GtResult("err")
        # Concurrent blocks are those of a 2-hour ledger, whatever the window:
        # a request that waited longer (or a client-supplied received_time)
        # counts the blocks that entered during the last 2 hours.
        elapsed_ms = min(
            _TWO_HOURS_MS, max(0, int((_clock() - request.arrival) * 1000))
        )
        counts = (0, 0, 0, 0, 0, 0)
        if keys:  # a prompt shorter than one block needs no Redis access
            counts = await self._redis_account(keys, elapsed_ms, rid)
            if isinstance(counts, GtResult):
                return counts
        _, hit_window, concurrent, hit_2h, hit_1h, hit_5m = counts
        return GtResult(
            "ok",
            prompt_tokens=prompt_tokens,
            hit_tokens=hit_2h * CACHE_BLOCK_SIZE,
            concurrent_tokens=concurrent * CACHE_BLOCK_SIZE,
            hit_1h_tokens=hit_1h * CACHE_BLOCK_SIZE,
            hit_5m_tokens=hit_5m * CACHE_BLOCK_SIZE,
            window_hours=self._window_hours,
            hit_window_tokens=hit_window * CACHE_BLOCK_SIZE,
        )

    async def _redis_account(
        self, keys: Sequence[bytes], elapsed_ms: int, rid: Optional[str]
    ):
        """Block counts from Redis, or an err result after pausing access."""
        started = _clock()
        try:
            counts = await self._store.account(
                keys, elapsed_ms=elapsed_ms, window_ms=self._window_ms
            )
        except CacheGtError as exc:
            self._paused_until = _clock() + _ERROR_PAUSE_SECONDS
            self._warm = False  # rewarm after the pause: the client may be gone
            self._observe_redis("error", _clock() - started)
            logger.warning(
                "Cache GT Redis failed rid=%s blocks=%d error=%s; pausing %.0fs",
                rid,
                len(keys),
                exc,
                _ERROR_PAUSE_SECONDS,
            )
            return GtResult("err")
        self._observe_redis("success", _clock() - started)
        return counts

    async def _warm_up(self) -> None:
        try:
            await self._store.warm_up()
        except CacheGtError as exc:
            self._paused_until = _clock() + _ERROR_PAUSE_SECONDS
            self._warm = False
            logger.warning(
                "Cache GT Redis warm-up failed error=%s; pausing %.0fs",
                exc,
                _ERROR_PAUSE_SECONDS,
            )
        except Exception as exc:  # observation only; never retried per request
            logger.warning(
                "Cache GT Redis warm-up failed error_type=%s", type(exc).__name__
            )

    async def attach(self, request: GtRequest, meta_info: Optional[dict]) -> None:
        """Put the decision into an output's meta_info, waiting once if needed."""
        if not isinstance(meta_info, dict):
            return
        result = request.result
        if result is None:
            task = request.task
            if task is None:
                return
            if not task.done() and not request.waited:
                request.waited = True
                remaining = self._wait_seconds - (_clock() - request.started)
                if remaining > 0:
                    try:
                        await asyncio.wait_for(asyncio.shield(task), remaining)
                    except asyncio.TimeoutError:
                        pass
                if not task.done() and self._metrics is not None:
                    self._metrics.observe_late()
            if not task.done():
                result = _LATE
            elif task.cancelled():
                result = GtResult("err")
            else:
                result = task.result()
        meta_info["cache_gt"] = result.to_meta()

    async def aclose(self) -> None:
        self._closing = True
        if self._tasks:
            # Shutdown must not wait long on an observation. Tasks still running
            # are not cancelled: a response may still be waiting for one.
            await asyncio.wait(tuple(self._tasks), timeout=self._close_wait_seconds)
        try:
            await self._store.aclose()
        except Exception as exc:  # the rest of the shutdown must still run
            logger.warning(
                "Cache GT Redis close failed error_type=%s", type(exc).__name__
            )

    def _observe(self, result: GtResult) -> None:
        if self._metrics is not None:
            self._metrics.observe_result(result)

    def _observe_redis(self, outcome: str, seconds: float) -> None:
        if self._metrics is not None:
            self._metrics.observe_redis(outcome, seconds)
