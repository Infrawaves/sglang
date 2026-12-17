"""Verdict and canonical form of Kimi K3 tool and response JSON schemas.

The Kimi Vendor Verifier holds vendors to Moonshot walle's verdicts: every tool
parameter schema and json_schema response format walle rejects gets a 400
(even when strict=False), and one that is grammar-constrained uses walle's
canonical form. Worker subprocesses run the official Walle v0.1.19 validator,
at the level a request's schema_validation_level names (default
SGLANG_KIMI_K3_WALLE_LEVEL).
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import importlib.metadata
import json
import logging
import subprocess
import sys
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

import msgspec

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.environ import ToolStrictLevel, envs
from sglang.srt.observability.req_time_stats import monotonic_time

logger = logging.getLogger(__name__)

_REQUIRED_WALLE_VERSION = "0.1.19"
# Walle's validateLevel values. Loose checks nothing and only canonicalizes.
WALLE_LEVELS = ("loose", "lite", "strict", "ultra")


class KimiK3ToolSchemaInternalError(Exception):
    """A server-side failure to produce a canonical tool parameter or
    response_format JSON schema; never the client's fault, so never a 4xx."""


def needs_canonical_parameters(tool: Tool) -> bool:
    """Whether the K3 grammar constrains this tool's arguments to its schema."""
    function = tool.function
    return isinstance(function.parameters, dict) and (
        function.strict
        or envs.SGLANG_TOOL_STRICT_LEVEL.get() >= ToolStrictLevel.PARAMETER
    )


def check_walle_installed() -> None:
    """Require the pinned Walle release and a working native library.

    Loads libwalle in a throwaway worker, never here: loading it in this
    process would start a Go runtime that every later fork inherits broken."""
    try:
        installed = importlib.metadata.version("walle")
    except importlib.metadata.PackageNotFoundError:
        installed = None
    if installed is None:
        problem = "the walle Python package is not installed"
    elif installed != _REQUIRED_WALLE_VERSION:
        problem = f"installed version is {installed}"
    else:
        try:
            _check_walle_worker_starts()
            return
        except RuntimeError as exc:
            problem = str(exc)
    raise RuntimeError(
        f"Kimi K3 tool validation requires Walle v{_REQUIRED_WALLE_VERSION}: {problem}. "
        "Install the Walle wheel built with libwalle.so for this platform."
    )


def check_walle_level() -> None:
    """Require SGLANG_KIMI_K3_WALLE_LEVEL to name a walle level."""
    level = envs.SGLANG_KIMI_K3_WALLE_LEVEL.get()
    if level not in WALLE_LEVELS:
        raise ValueError(
            f"SGLANG_KIMI_K3_WALLE_LEVEL must be one of {', '.join(WALLE_LEVELS)}, "
            f"got {level!r}"
        )


def resolve_walle_level(requested: Optional[str]) -> str:
    """The walle level a request's schema_validation_level names; unset or
    unknown falls back to SGLANG_KIMI_K3_WALLE_LEVEL."""
    if requested in WALLE_LEVELS:
        return requested
    default = envs.SGLANG_KIMI_K3_WALLE_LEVEL.get()
    if requested is not None:
        logger.warning(
            "Unknown schema_validation_level %r; validating at %s",
            requested[:64],
            default,
        )
    return default


_WORKER_SCRIPT = str(Path(__file__).with_name("walle_worker.py"))
_READY_LINE = b'{"ready": true}\n'
# A reply holds a whole canonical schema; walle rejects inputs over ~120 KB,
# but inlining a $ref can grow the output.
_REPLY_LIMIT_BYTES = 64 << 20
# Arbitrary; a worker measured ~50 ms from spawn to ready.
_WORKER_START_TIMEOUT_S = 30.0
# Arbitrary; a schema walle has not seen takes well under 10 ms. A wait this
# long means every worker was busy.
_QUEUE_WAIT_LOG_S = 0.1


def _worker_argv() -> tuple:
    # -P: the script's directory, sglang's function_call package, must not
    # shadow top-level modules.
    return (sys.executable, "-P", _WORKER_SCRIPT)


def run_walle_worker_once() -> None:
    """Start a worker with no input and require its ready line; raises
    RuntimeError naming why it did not start."""
    try:
        result = subprocess.run(
            _worker_argv(),
            input=b"",
            capture_output=True,
            timeout=_WORKER_START_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"a walle worker did not start within {_WORKER_START_TIMEOUT_S:g} s"
        ) from None
    if result.returncode != 0 or result.stdout != _READY_LINE:
        stderr = result.stderr.decode("utf-8", "replace").strip()[-2000:]
        raise RuntimeError(
            f"a walle worker failed to start (exit code {result.returncode}): "
            f"{stderr or result.stdout[:200]!r}"
        )


class WalleBusyError(Exception):
    """No walle worker became idle within the queue timeout."""


class WalleCrashError(Exception):
    """The worker could not start or deliver a usable reply."""


class WalleTimeoutError(Exception):
    """A walle worker did not answer within the execution timeout."""


class _ReplyTooLargeError(Exception):
    pass


# The worker is gone, or out of step with its pipe.
_WORKER_LOST_ERRORS = (EOFError, ConnectionError, msgspec.DecodeError)


class WalleReply(msgspec.Struct, frozen=True):
    """One worker answer; ``error`` is set when walle could not produce one."""

    canonical: Optional[str] = None
    warning: Optional[str] = None
    error: Optional[str] = None


def _worker_header(level: str, *, for_response: bool) -> str:
    """Identify the validation level and grammar in both the cache and the pipe."""
    return f"response:{level}" if for_response else level


class _WalleWorker:
    def __init__(self, process: asyncio.subprocess.Process):
        self.process = process

    @classmethod
    async def start(cls) -> _WalleWorker:
        process = await asyncio.create_subprocess_exec(
            *_worker_argv(),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            limit=_REPLY_LIMIT_BYTES,
        )
        worker = cls(process)
        try:
            async with asyncio.timeout(_WORKER_START_TIMEOUT_S):
                ready = await process.stdout.readline()
        except BaseException:
            worker.kill()
            raise
        if ready != _READY_LINE:
            worker.kill()
            raise RuntimeError(
                f"walle worker {process.pid} failed to start (see its stderr above)"
            )
        return worker

    async def call(
        self, schema_text: str, *, level: str, for_response: bool
    ) -> WalleReply:
        header = _worker_header(level, for_response=for_response)
        self.process.stdin.write(f"{header} {schema_text}\n".encode("utf-8"))
        await self.process.stdin.drain()
        try:
            line = await self.process.stdout.readline()
        except ValueError:
            # The reply overran the stream limit; its rest is still unread.
            raise _ReplyTooLargeError() from None
        if not line:
            raise EOFError(f"walle worker {self.process.pid} exited")
        return msgspec.json.decode(line, type=WalleReply)

    def exited(self) -> bool:
        return self.process.returncode is not None

    def kill(self) -> None:
        try:
            self.process.kill()
        except ProcessLookupError:
            pass


class WalleWorkerPool:
    """Walle workers bound to the running event loop, started on first use."""

    def __init__(
        self, *, num_workers: int, exec_timeout_s: float, queue_timeout_s: float
    ):
        self.exec_timeout_s = exec_timeout_s
        self.queue_timeout_s = queue_timeout_s
        # None is a slot whose worker has not started (or failed to restart).
        self._idle: Deque[Optional[_WalleWorker]] = deque([None] * num_workers)
        self._waiters: Deque[asyncio.Future] = deque()
        self._workers: Set[_WalleWorker] = set()
        self._replacements: Set[asyncio.Task] = set()

    async def canonical(
        self, schema_text: str, *, level: str, for_response: bool = False
    ) -> WalleReply:
        """Walle's answer for one schema at one validateLevel.

        Raises WalleBusyError on queue timeout, WalleTimeoutError on execution
        timeout, or WalleCrashError on worker startup or transport failure."""
        worker = await self._acquire()
        for attempt in (1, 2):
            if worker is None or worker.exited():
                if worker is not None:
                    await self._forget(worker)
                try:
                    worker = await _WalleWorker.start()
                except BaseException as exc:
                    self._release(None)
                    if isinstance(exc, Exception):
                        raise WalleCrashError(
                            f"Could not start a walle worker: {str(exc) or type(exc).__name__}"
                        ) from exc
                    raise
                self._workers.add(worker)
            try:
                async with asyncio.timeout(self.exec_timeout_s):
                    reply = await worker.call(
                        schema_text, level=level, for_response=for_response
                    )
            except TimeoutError:
                self._replace(worker)
                raise WalleTimeoutError(
                    f"schema validation timed out after {self.exec_timeout_s:g} s"
                ) from None
            except _ReplyTooLargeError:
                self._replace(worker)
                limit_mb = _REPLY_LIMIT_BYTES / (1 << 20)
                raise WalleCrashError(
                    f"walle's canonical form exceeds {limit_mb:g} MB"
                ) from None
            except _WORKER_LOST_ERRORS as exc:
                logger.error(
                    "walle worker %d lost on a schema (attempt %d): %r",
                    worker.process.pid,
                    attempt,
                    exc,
                )
                if attempt == 2:
                    self._replace(worker)
                    raise WalleCrashError(
                        "the schema validator crashed on this schema"
                    ) from None
                await self._forget(worker)
                worker = None
                continue
            except BaseException:
                # Cancelled mid-call: its reply would answer the next schema.
                self._replace(worker)
                raise
            self._release(worker)
            return reply

    def close(self) -> None:
        """Kill every worker; the pool is unusable afterwards."""
        for worker in self._workers:
            worker.kill()
        self._workers.clear()
        for task in self._replacements:
            task.cancel()

    async def _acquire(self) -> Optional[_WalleWorker]:
        if self._idle:
            return self._idle.popleft()
        loop = asyncio.get_running_loop()
        waiter = loop.create_future()
        self._waiters.append(waiter)
        started = loop.time()
        try:
            async with asyncio.timeout(self.queue_timeout_s):
                worker = await waiter
        except BaseException as exc:
            if waiter.done() and not waiter.cancelled():
                # Handed a worker just as this request gave up waiting.
                self._release(waiter.result())
            else:
                waiter.cancel()
            if isinstance(exc, TimeoutError):
                logger.warning(
                    "No walle worker became free within %g s; %d more schemas waiting",
                    self.queue_timeout_s,
                    self._waiting(),
                )
                raise WalleBusyError(
                    f"no schema validator became free within {self.queue_timeout_s:g} s"
                ) from None
            raise
        waited_s = loop.time() - started
        if waited_s >= _QUEUE_WAIT_LOG_S:
            logger.info(
                "Waited %.0f ms for a walle worker; %d more schemas waiting",
                waited_s * 1e3,
                self._waiting(),
            )
        return worker

    def _waiting(self) -> int:
        return sum(not waiter.done() for waiter in self._waiters)

    def _release(self, worker: Optional[_WalleWorker]) -> None:
        while self._waiters:
            waiter = self._waiters.popleft()
            if not waiter.done():
                waiter.set_result(worker)
                return
        self._idle.append(worker)

    async def _forget(self, worker: _WalleWorker) -> None:
        worker.kill()
        self._workers.discard(worker)
        await worker.process.wait()

    def _replace(self, worker: _WalleWorker) -> None:
        worker.kill()
        self._workers.discard(worker)
        task = asyncio.get_running_loop().create_task(self._start_replacement(worker))
        self._replacements.add(task)
        task.add_done_callback(self._replacements.discard)

    async def _start_replacement(self, dead: _WalleWorker) -> None:
        await dead.process.wait()
        replacement = None
        try:
            replacement = await _WalleWorker.start()
            self._workers.add(replacement)
        except Exception:
            logger.exception("Could not start a walle worker; retrying on next use")
        self._release(replacement)


# A library built for another architecture or libc only fails on load.
_check_walle_worker_starts = functools.cache(run_walle_worker_once)


def _invalid_schema_message(field_name: str, rejection: str) -> str:
    # Moonshot's official wording, so clients can match it.
    return (
        f"Invalid request: {field_name} is not a valid moonshot flavored json "
        f"schema, details: <{rejection}>"
    )


async def resolve_kimi_k3_tool_schemas(
    tools: List[Tool], *, level: str
) -> Tuple[List[Optional[Dict[str, Any]]], Optional[str]]:
    """Validate all tool parameter schemas at a walle level; return canonical
    parameters for strict tools (None where non-strict), or a 400 message.

    Raises WalleBusyError on queue timeout, WalleTimeoutError on execution
    timeout, or WalleCrashError on worker startup or transport failure."""
    canonical: List[Optional[dict]] = [None] * len(tools)
    schemas = {
        index: tool.function.parameters
        for index, tool in enumerate(tools)
        if tool.function.parameters is not None
    }
    if not schemas:
        return canonical, None
    # The official API's own check, made before Walle: {} is accepted.
    # Loose accepts whatever walle can canonicalize, so it skips this check too.
    if level != "loose":
        for schema in schemas.values():
            if not isinstance(schema, dict) or not schema:
                continue
            root_type = schema.get("type")
            if root_type is None:
                return [], (
                    "Invalid request: tools.function.parameters.type is required "
                    'and must be "object"'
                )
            if root_type != "object":
                if isinstance(root_type, list):  # Go %v, as measured: [object null]
                    root_type = "[" + " ".join(map(str, root_type)) + "]"
                return [], (
                    'Invalid request: tools.function.parameters.type must be "object", '
                    f"got {root_type}"
                )
    verdicts = await _process_walle_resolver().verdicts(schemas, level=level)
    for index, (parameters, rejection) in verdicts.items():
        if rejection is not None:
            return (
                [],
                _invalid_schema_message("tools.function.parameters", rejection),
            )
        if needs_canonical_parameters(tools[index]):
            canonical[index] = parameters
    return canonical, None


async def resolve_kimi_k3_response_schema(
    schema: Dict[str, Any],
    *,
    strict: Optional[bool],
    level: str,
    field_name: str = "response_format.json_schema",
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Validate a json_schema response format at a walle level; return its
    canonical form when strict is not False (None when strict is False), or a
    400 message.

    Raises WalleBusyError on queue timeout, WalleTimeoutError on execution
    timeout, or WalleCrashError on worker startup or transport failure."""
    # Prompt-only requests need the original verdict, even when expanding
    # the answer grammar for the same schema would exceed Walle's limits.
    verdicts = await _process_walle_resolver().verdicts(
        {0: schema}, level=level, for_response=strict is not False
    )
    canonical, rejection = verdicts[0]
    if rejection is not None:
        return None, _invalid_schema_message(field_name, rejection)
    return (canonical if strict is not False else None), None


# Per entry besides its text: the 32-byte key's bytes object, the OrderedDict
# slot and link node, and the verdict Struct; ~188 B by tracemalloc on CPython 3.12.
_CACHE_ENTRY_OVERHEAD_BYTES = 192


class _WalleVerdict(msgspec.Struct, frozen=True):
    canonical_text: Optional[str] = None
    rejection: Optional[str] = None

    def size_bytes(self) -> int:
        text = self.canonical_text if self.rejection is None else self.rejection
        return _CACHE_ENTRY_OVERHEAD_BYTES + sys.getsizeof(text)

    def result(self) -> Tuple[Optional[dict], Optional[str]]:
        if self.rejection is not None:
            return None, self.rejection
        return json.loads(self.canonical_text), None


def _walle_verdict(*, reply: WalleReply) -> _WalleVerdict:
    if reply.error is not None:
        return _WalleVerdict(rejection=reply.error)
    if reply.warning:
        logger.debug("walle repaired a schema: %s", reply.warning)
    return _WalleVerdict(canonical_text=reply.canonical)


class _WalleVerdictCache:
    def __init__(self, max_bytes: int):
        self.max_bytes = max_bytes
        self.size_bytes = 0
        self._entries: OrderedDict[bytes, _WalleVerdict] = OrderedDict()

    def get(self, key: bytes) -> Optional[_WalleVerdict]:
        verdict = self._entries.get(key)
        if verdict is not None:
            self._entries.move_to_end(key)
        return verdict

    def put(self, *, key: bytes, verdict: _WalleVerdict) -> None:
        size = verdict.size_bytes()
        if size > self.max_bytes or key in self._entries:
            return
        self._entries[key] = verdict
        self.size_bytes += size
        while self.size_bytes > self.max_bytes:
            _, evicted = self._entries.popitem(last=False)
            self.size_bytes -= evicted.size_bytes()


class _WalleSchemaResolver:
    def __init__(self, *, pool: WalleWorkerPool, cache: _WalleVerdictCache):
        self.loop = asyncio.get_running_loop()
        self.pool = pool
        self.cache = cache
        self._inflight: Dict[bytes, asyncio.Task] = {}

    async def verdicts(
        self, schemas: Dict[int, object], *, level: str, for_response: bool = False
    ) -> Dict[int, Tuple[Optional[dict], Optional[str]]]:
        found = {}
        missing = {}
        # The same input can have different tool and answer grammars.
        header = _worker_header(level, for_response=for_response)
        for index, parameters in schemas.items():
            text = json.dumps(parameters, ensure_ascii=False)
            key = hashlib.sha256(f"{header} {text}".encode("utf-8")).digest()
            verdict = self.cache.get(key)
            if verdict is None:
                missing[index] = (key, text)
            elif verdict.rejection is not None:
                return {index: verdict.result()}
            else:
                found[index] = verdict

        if missing:
            asked = await asyncio.gather(
                *(
                    self._shared_ask(
                        key=key, text=text, level=level, for_response=for_response
                    )
                    for key, text in missing.values()
                )
            )
            found.update(zip(missing, asked))
        return {index: verdict.result() for index, verdict in found.items()}

    async def _shared_ask(
        self, *, key: bytes, text: str, level: str, for_response: bool
    ) -> _WalleVerdict:
        task = self._inflight.get(key)
        if task is None:
            task = self.loop.create_task(
                self._ask_walle(
                    key=key, text=text, level=level, for_response=for_response
                )
            )
            self._inflight[key] = task
            task.add_done_callback(lambda _: self._inflight.pop(key, None))
        # A cancelled request must not cancel the call others may share.
        return await asyncio.shield(task)

    async def _ask_walle(
        self, *, key: bytes, text: str, level: str, for_response: bool
    ) -> _WalleVerdict:
        started = monotonic_time()
        try:
            reply = await self.pool.canonical(
                text, level=level, for_response=for_response
            )
        except (WalleCrashError, WalleTimeoutError) as exc:
            logger.info(
                "walle tool schema %s at %s: %s in %.1f ms",
                key.hex()[:16],
                level,
                exc,
                (monotonic_time() - started) * 1e3,
            )
            raise
        verdict = _walle_verdict(reply=reply)
        self.cache.put(key=key, verdict=verdict)
        # Prefill and decode each ask walle; the hash lines up their verdicts.
        logger.info(
            "walle tool schema %s at %s: %s in %.1f ms",
            key.hex()[:16],
            level,
            "accepted" if verdict.rejection is None else verdict.rejection,
            (monotonic_time() - started) * 1e3,
        )
        return verdict


_PROCESS_WALLE_RESOLVER: Optional[_WalleSchemaResolver] = None
_PROCESS_VERDICT_CACHE: Optional[_WalleVerdictCache] = None


def _process_walle_resolver() -> _WalleSchemaResolver:
    global _PROCESS_WALLE_RESOLVER, _PROCESS_VERDICT_CACHE
    resolver = _PROCESS_WALLE_RESOLVER
    if resolver is not None and resolver.loop is asyncio.get_running_loop():
        return resolver
    if resolver is not None:
        # Workers are bound to the loop that started them.
        resolver.pool.close()
    if _PROCESS_VERDICT_CACHE is None:
        _PROCESS_VERDICT_CACHE = _WalleVerdictCache(
            envs.SGLANG_KIMI_K3_WALLE_CACHE_MB.get() << 20
        )
    resolver = _WalleSchemaResolver(
        pool=WalleWorkerPool(
            num_workers=envs.SGLANG_KIMI_K3_WALLE_WORKERS.get(),
            exec_timeout_s=envs.SGLANG_KIMI_K3_WALLE_TIMEOUT_S.get(),
            queue_timeout_s=envs.SGLANG_KIMI_K3_WALLE_QUEUE_TIMEOUT_S.get(),
        ),
        cache=_PROCESS_VERDICT_CACHE,
    )
    _PROCESS_WALLE_RESOLVER = resolver
    return resolver
