# TODO(yhz): temporary startup timing for prefill-start-opt; remove after analysis.
import contextlib
import logging
import time

import torch

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def startup_timer(name: str):
    # Sync on exit so queued kernels are charged to the step that launched them.
    tic = time.perf_counter()
    logger.info("[startup-timing] %s begin", name)
    try:
        yield
    finally:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
        logger.info(
            "[startup-timing] %s end elapsed=%.3fs", name, time.perf_counter() - tic
        )


class StartupCheckpoints:
    """Log the time between consecutive marks of a straight-line CPU init block."""

    def __init__(self, prefix: str):
        self._prefix = prefix
        self._start = self._last = time.perf_counter()

    def mark(self, name: str) -> None:
        now = time.perf_counter()
        logger.info(
            "[startup-timing] %s.%s elapsed=%.3fs since_start=%.3fs",
            self._prefix,
            name,
            now - self._last,
            now - self._start,
        )
        self._last = now
