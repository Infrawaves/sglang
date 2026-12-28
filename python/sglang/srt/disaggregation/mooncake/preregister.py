"""Mooncake PD startup registrations and staging buffer ownership."""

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


def register_pd_regions(engine, regions):
    if engine.pd_registration_failed:
        raise RuntimeError(
            "Mooncake PD registration previously failed; restart required"
        )
    ptrs, lengths = zip(*regions)
    try:
        rc = engine.batch_register(list(ptrs), list(lengths))
        if rc != 0:
            raise RuntimeError(f"Mooncake startup registration failed ({rc=})")
    except Exception:
        # A failed batch may have registered an unknown subset. Never retry it
        # or unregister unconfirmed pointers on this process's shared engine.
        engine.pd_registration_failed = True
        raise


class StagingRegistrations:
    """Keep staging memory live on the engine until deregistration succeeds."""

    def __init__(self, engine):
        self.engine = engine
        self.confirmed = []

    def register(self, ptr, size, owner):
        engine = self.engine
        if ptr in engine.pd_staging_owners:
            raise RuntimeError("Mooncake staging address already registered")
        # A failed call may have registered the address. Keep its owner but
        # only roll back addresses that the engine confirmed.
        engine.pd_staging_owners[ptr] = (owner, size)
        register_pd_regions(engine, [(ptr, size)])
        self.confirmed.append(ptr)

    def release(self):
        engine = self.engine
        failed = False
        for ptr in self.confirmed:
            try:
                rc = engine.batch_deregister([ptr])
                if rc != 0:
                    raise RuntimeError(
                        f"Mooncake staging deregistration failed ({rc=})"
                    )
            except Exception:
                engine.pd_registration_failed = True
                failed = True
                logger.exception("Retaining Mooncake staging buffer at %#x", ptr)
            else:
                del engine.pd_staging_owners[ptr]
        self.confirmed.clear()
        if failed:
            raise RuntimeError(
                "Mooncake staging deregistration failed; restart required"
            )


class _PendingRegistration:
    def __init__(self, engine, regions):
        self.engine = engine
        self.regions = frozenset(regions)
        self.claimed = False
        self.registered = False
        self.before_pin_wait_s = 0.0
        self.before_capture_wait_s = 0.0
        self._first_join = None

    def _run(self, bind_device, gpu_id, regions):
        bind_device(gpu_id)
        self.started = time.perf_counter()
        register_pd_regions(self.engine, regions)
        self.registered = True
        self.finished = time.perf_counter()

    def wait_before_capture(self):
        self.before_capture_wait_s = self._wait()

    def wait_before_pinning(self):
        self.before_pin_wait_s = self._wait()

    def _wait(self):
        started = time.perf_counter()
        if self._first_join is None:
            self._first_join = started
        self.future.result()
        return time.perf_counter() - started

    def finish(self, engine, args):
        """Validate the final pool layout before transferring ownership to PD."""
        if self.claimed:
            raise RuntimeError("Mooncake registration already consumed")
        join_s = self._wait()
        if engine is not self.engine or self.regions != frozenset(
            registerable_regions(args, include_aux=False)
        ):
            raise RuntimeError("Mooncake engine or GPU regions changed during startup")
        remaining = [
            pair for pair in registerable_regions(args) if pair not in self.regions
        ]
        remaining_s = 0.0
        if remaining:
            start = time.perf_counter()
            register_pd_regions(engine, remaining)
            remaining_s = time.perf_counter() - start
        self.claimed = True
        logger.info(
            "[startup-timing] mooncake_prereg_summary tp_rank=%d gpu_regions=%d "
            "remaining=%d gpu_s=%.4f join_s=%.4f remaining_s=%.4f overlap_s=%.4f "
            "before_pin_wait_s=%.4f before_capture_wait_s=%.4f",
            args.engine_rank,
            len(self.regions),
            len(remaining),
            self.finished - self.started,
            join_s,
            remaining_s,
            max(0.0, min(self._first_join, self.finished) - self.started),
            self.before_pin_wait_s,
            self.before_capture_wait_s,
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
                    engine.pd_registration_failed = True
                    logger.error("Mooncake startup rollback failed: %s", rc)
            except Exception:
                engine.pd_registration_failed = True
                logger.exception("Mooncake startup rollback failed")
