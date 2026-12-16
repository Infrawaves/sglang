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
