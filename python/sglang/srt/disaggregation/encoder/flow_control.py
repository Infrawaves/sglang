"""Event-loop-local flow control for binary encoder requests.

Count encoded media, not expanded pixels, embeddings or GPU allocations. P can
wait before packing an upload. E must decide before reading the request body:
queueing there would move the backlog into HTTP buffers and tie up P sockets.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import AsyncIterator

from sglang.srt.environ import envs

OVERLOAD_HEADER = "X-SGLang-Encoder-Overloaded"


class WindowFull(Exception):
    """Local capacity pressure, not a failure of the selected encoder."""


@dataclass(slots=True)
class DispatchBudget:
    """One remote materialization, including queueing, routing and retries."""

    deadline: float
    retries_left: int

    _selecting: int = field(default=0, init=False)
    _settled: asyncio.Event = field(default_factory=asyncio.Event, init=False)

    def remaining(self) -> float:
        remaining = self.deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise asyncio.TimeoutError
        return remaining

    def retry_possible(self) -> bool:
        return self.retries_left > 0 or self._selecting > 0

    @asynccontextmanager
    async def reserve_retry(self, last_error: Exception | None):
        if last_error is None:
            yield
            return
        # An in-progress allocation may still return its permit. Only wait
        # while another worker is selecting, bounded by the shared deadline.
        while not self.retries_left:
            if not self._selecting:
                raise last_error
            self._settled.clear()
            await self._settled.wait()
        self.retries_left -= 1
        self._selecting += 1
        try:
            yield
        except BaseException:
            self.retries_left += 1
            raise
        finally:
            self._selecting -= 1
            self._settled.set()


class MediaReservation:
    """One charge shared by the HTTP handler and its outstanding worker(s)."""

    def __init__(self, window: MediaWindow, size: int):
        self._window = window
        self._size = size
        self._owners = 1
        self._items = 1

    def reserve_split(self, parts: int) -> None:
        """Charge all DP children atomically; their media bytes are already held."""
        assert self._owners == 1 and self._items == 1 and parts > 1
        extra = parts - 1
        if self._window.items + extra > self._window.max_items:
            self._window.rejections += 1
            raise WindowFull("Encoder media window full")
        self._window.items += extra
        self._items = parts

    def retain(self) -> MediaReservation:
        assert self._owners > 0
        self._owners += 1
        return self

    def release(self) -> None:
        assert self._owners > 0
        self._owners -= 1
        if not self._owners:
            self._window._release(self._size, self._items)


class MediaWindow:
    """Bound both small-item fanout and large-video bytes without polling."""

    def __init__(self, max_items: int, max_bytes: int):
        self.max_items = max(1, max_items)
        self.max_bytes = max(1, max_bytes)
        self.items = 0
        self.bytes = 0
        self.rejections = 0
        self._turn = asyncio.Lock()
        self._changed = asyncio.Event()

    @classmethod
    def uploads(cls) -> MediaWindow:
        return cls(
            envs.SGLANG_ENCODER_UPLOAD_MAX_ITEMS.get(),
            envs.SGLANG_ENCODER_UPLOAD_MAX_MB.get() << 20,
        )

    @classmethod
    def ingress(cls, dp_size: int) -> MediaWindow:
        return cls(
            max(1, dp_size) * envs.SGLANG_ENCODER_DP_WORKER_MAX_INFLIGHT.get(),
            envs.SGLANG_ENCODER_INGRESS_MAX_MB.get() << 20,
        )

    def _fits(self, size: int) -> bool:
        return self.items < self.max_items and self.bytes + size <= self.max_bytes

    def _release(self, size: int, items: int) -> None:
        self.items -= items
        self.bytes -= size
        self._changed.set()

    @asynccontextmanager
    async def reserve(
        self, size: int, *, wait: bool
    ) -> AsyncIterator[MediaReservation]:
        if size < 0:
            raise ValueError("Negative media size")
        if size > self.max_bytes or (not wait and not self._fits(size)):
            self.rejections += 1
            raise WindowFull("Encoder media window full")
        if wait:
            # FIFO: only the oldest waiter wakes on release. Cancelled waiters
            # never own capacity, and small images cannot starve a large upload.
            async with self._turn:
                while not self._fits(size):
                    self._changed.clear()
                    await self._changed.wait()
        # No suspension between checking capacity and taking ownership.
        reservation = MediaReservation(self, size)
        self.items += 1
        self.bytes += size
        try:
            yield reservation
        finally:
            reservation.release()
