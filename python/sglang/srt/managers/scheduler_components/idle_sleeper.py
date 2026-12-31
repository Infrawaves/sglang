from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import zmq

from sglang.srt.constants import GIB_BYTES
from sglang.srt.environ import envs
from sglang.srt.observability.req_time_stats import real_time
from sglang.srt.platforms import current_platform

if TYPE_CHECKING:
    from sglang.srt.rust_server.server import RustServer


logger = logging.getLogger(__name__)


@dataclass
class IdleMemoryReclaim:
    """Rank-local CUDA cache policy, independent of the ingress rank's sleep loop."""

    threshold_gib: float
    interval_s: float
    next_check: float = 0.0

    def maybe_reclaim(self, now: float, idle_since: float) -> None:
        if now < self.next_check or now < idle_since + 0.2:
            return
        self.next_check = now + self.interval_s
        free, _ = torch.cuda.mem_get_info()
        if free >= self.threshold_gib * GIB_BYTES:
            return

        # Slack includes non-releasable blocks, so measure the actual change.
        reserved = torch.cuda.memory_reserved()
        if reserved - torch.cuda.memory_allocated() < 4 * GIB_BYTES:
            return

        start = time.monotonic()
        torch.cuda.empty_cache()
        end = time.monotonic()
        self.next_check = end + max(self.interval_s, 30 * 60)
        logger.info(
            "Idle CUDA cache reclaim: free_before=%.2f GiB, released=%.2f GiB, elapsed=%.2f ms",
            free / GIB_BYTES,
            (reserved - torch.cuda.memory_reserved()) / GIB_BYTES,
            (end - start) * 1000,
        )


class IdleSleeper:
    """
    In setups which have long inactivity periods it is desirable to reduce
    system power consumption when sglang does nothing. This would lead not only
    to power savings, but also to more CPU thermal headroom when a request
    eventually comes. This is important in cases when multiple GPUs are connected
    as each GPU would otherwise pin one thread at 100% CPU usage.

    The simplest solution is to use zmq.Poller on all sockets that may receive
    data that needs handling immediately.
    """

    def __init__(self, sockets, can_empty_cache=None):
        self.poller = zmq.Poller()
        self.last_empty_time = real_time()
        self.can_empty_cache = can_empty_cache
        for s in sockets:
            self.poller.register(s, zmq.POLLIN)

        self.empty_cache_interval = envs.SGLANG_EMPTY_CACHE_INTERVAL.get()

    def maybe_sleep(self):
        self.poller.poll(1000)
        if (
            self.empty_cache_interval > 0
            and real_time() - self.last_empty_time > self.empty_cache_interval
        ):
            self.last_empty_time = real_time()
            if self.can_empty_cache is None or self.can_empty_cache():
                current_platform.empty_cache()


class RustServerIdleSleeper:
    """Idle sleeper for the embedded Rust server.

    The Rust ingress is an in-process request ring, not a zmq socket.
    Instead park directly on the ring: ``wait_request`` blocks until
    a request is pushed — the request ring wakes the parked thread
    the instant a producer pushes, so there's no added latency for real
    requests — or the timeout elapses.
    """

    def __init__(
        self, rust_server: RustServer, timeout_ms: int = 1000, can_empty_cache=None
    ):
        self.rust_server = rust_server
        self.timeout_ms = timeout_ms
        self.last_empty_time = real_time()
        self.can_empty_cache = can_empty_cache
        self.empty_cache_interval = envs.SGLANG_EMPTY_CACHE_INTERVAL.get()

    def maybe_sleep(self):
        self.rust_server.wait_request(self.timeout_ms)
        if (
            self.empty_cache_interval > 0
            and real_time() - self.last_empty_time > self.empty_cache_interval
        ):
            self.last_empty_time = real_time()
            if self.can_empty_cache is None or self.can_empty_cache():
                current_platform.empty_cache()
