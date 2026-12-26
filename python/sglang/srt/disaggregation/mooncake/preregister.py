"""One-shot GPU registration during prefill startup. Never used to transfer data."""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

logger = logging.getLogger(__name__)


def registerable_regions(args, *, include_aux=True):
    """Preserve wire ordering, skip elided entries and deduplicate shared buffers."""
    regions = {}
    groups = [(args.kv_data_ptrs, args.kv_data_lens)]
    if include_aux:
        groups.append((args.aux_data_ptrs, args.aux_data_lens))
    groups.extend(zip(args.state_data_ptrs, args.state_data_lens))
    for ptrs, lengths in groups:
        for ptr, length in zip(ptrs or (), lengths or ()):
            if length:
                regions[(ptr, length)] = None
    return list(regions)


def _register(engine, regions):
    ptrs, lengths = zip(*regions)
    rc = engine.batch_register(list(ptrs), list(lengths))
    if rc != 0:
        # A failed batch may have registered a subset. Never retry or advertise
        # that engine. The scheduler process must exit and release its context.
        raise RuntimeError(f"Mooncake startup registration failed ({rc=})")


class _PendingRegistration:
    def __init__(self, engine, regions):
        self.engine = engine
        self.regions = frozenset(regions)
        self.claimed = False
        self.registered = False

    def _run(self, bind_device, gpu_id, regions):
        bind_device(gpu_id)
        self.started = time.perf_counter()
        _register(self.engine, regions)
        self.registered = True
        self.finished = time.perf_counter()

    def wait_before_pinning(self):
        """When CPU prefault is already done there is no CPU work to hide
        the registrations behind. Finish GPU registration before locking the
        much larger host mappings in the same process.
        """
        started = time.perf_counter()
        self.future.result()
        logger.info(
            "[startup-timing] pd_before_host_pin wait_s=%.4f",
            time.perf_counter() - started,
        )

    def finish(self, engine, args):
        """Validate the final pool layout before transferring ownership to PD."""
        if self.claimed:
            raise RuntimeError("Mooncake registration already consumed")
        before_join = time.perf_counter()
        self.future.result()
        joined = time.perf_counter()
        if engine is not self.engine or self.regions != frozenset(
            registerable_regions(args, include_aux=False)
        ):
            raise RuntimeError("Mooncake engine or GPU regions changed during startup")
        remaining = [
            pair for pair in registerable_regions(args) if pair not in self.regions
        ]
        if remaining:
            _register(engine, remaining)
        self.claimed = True
        logger.info(
            "[startup-timing] mooncake_prereg_summary tp_rank=%d gpu_regions=%d "
            "remaining=%d gpu_s=%.3f join_s=%.3f remaining_s=%.3f overlap_s=%.3f",
            args.engine_rank,
            len(self.regions),
            len(remaining),
            self.finished - self.started,
            joined - before_join,
            time.perf_counter() - joined,
            max(0.0, min(before_join, self.finished) - self.started),
        )


@contextmanager
def preregister(engine, args, gpu_id, bind_device):
    """Keep pools alive until the worker stops, including on cache init failure."""
    regions = registerable_regions(args, include_aux=False)
    if engine is None or not regions:
        yield None
        return
    pending = _PendingRegistration(engine, regions)
    try:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="pd-prereg") as pool:
            pending.future = pool.submit(pending._run, bind_device, gpu_id, regions)
            yield pending
            if not pending.claimed:
                pending.future.result()
                raise RuntimeError("Unconsumed Mooncake startup registration")
    finally:
        # Executor shutdown has joined the worker. Only roll back our own
        # confirmed batch, never another manager's registration.
        if pending.registered and not pending.claimed:
            try:
                rc = engine.batch_deregister([ptr for ptr, _ in regions])
                if rc != 0:
                    logger.error("Mooncake startup rollback failed: %s", rc)
            except Exception:
                logger.exception("Mooncake startup rollback failed")
