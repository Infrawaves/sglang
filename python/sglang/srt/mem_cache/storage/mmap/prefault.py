"""Ephemeral, rank-local CPU reservations. No CUDA calls in the worker."""

import logging
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar

logger = logging.getLogger(__name__)
_current = ContextVar("hicache_prefault", default=None)


class _Reservations:
    def __init__(self):
        self.pending = deque()

    def take(self, size):
        if not self.pending:
            return None
        if self.pending[0][0] != size:
            # Never reuse storage with a different extent, and never retain
            # a stale plan while allocating a second set of pools.
            logger.warning("HiCache prefault size changed, discarding unused plan")
            self.close()
            return None
        _, future = self.pending.popleft()
        start = time.perf_counter()
        try:
            mapping = future.result()
        except OSError:
            self.close()
            logger.warning("Prefault failed; retrying synchronously", exc_info=True)
            return None
        logger.info(
            "[startup-timing] hicache_prefault_take bytes=%d wait_s=%.4f",
            size,
            time.perf_counter() - start,
        )
        return mapping

    def close(self):
        for _, future in self.pending:
            future.cancel()
        while self.pending:
            _, future = self.pending.popleft()
            if not future.cancelled():
                try:
                    future.result().close()
                except Exception:
                    logger.warning("Unused HiCache prefault failed", exc_info=True)


def take_mapping(size):
    reservations = _current.get()
    return reservations.take(size) if reservations is not None else None


@contextmanager
def prefault_scope(sizes, budget, allocate):
    """Sequentially prefault anonymous CPU buffers while graphs are captured."""
    if (
        not sizes
        or any(size <= 0 for size in sizes)
        or sum(sizes) > budget
        or _current.get() is not None
    ):
        raise ValueError("Invalid or over-budget HiCache prefault plan")
    reservations = _Reservations()
    with ThreadPoolExecutor(1, thread_name_prefix="hicache-prefault") as pool:
        token = _current.set(reservations)
        try:
            for size in sizes:
                reservations.pending.append((size, pool.submit(allocate, size)))
            yield
        finally:
            _current.reset(token)
            reservations.close()
