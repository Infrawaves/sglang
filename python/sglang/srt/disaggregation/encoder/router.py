"""Control-plane router for EPD encoders.

Prefill (P) workers configured with ``--encoder-router-url`` ask this service
which encoder (E) should run each encode item. The router keeps one global
ledger of leased patches per encoder, so every P sees the load the others put
on each E. Media bytes never pass through here: P posts ``/encode_bin`` to the
returned encoder directly, and E pushes embeddings back to P over ZMQ.

Encoders register exactly as with :class:`EncoderBootstrapServer` (point their
``--encoder-register-urls`` at the router). The router alone probes E
``/health``, so the probe count no longer scales with the number of P workers,
and each probe's reported ``inflight_patches`` recalibrates the ledger.

Endpoints, in addition to the bootstrap ones:

* ``POST /allocate`` ``{req_id, patch_count, timeout_s?, exclude_urls?, allow_overflow_reject?}`` ->
  ``{encoder_url, lease_id, lease_ttl_s}``, or 503 (``no_encoder_available`` or
  ``encoder_overloaded`` when every candidate meets ``max_inflight_patches`` and
  ``allow_overflow_reject`` is true).
* ``POST /release`` ``{lease_id | req_id, outcome?}`` -> ``{released}``.
  ``outcome`` (``success`` / ``failure``) feeds the request circuit breaker.
* ``GET /encoder_loads`` -> per-encoder ledger snapshot.

Run with ``python -m sglang.srt.disaggregation.encoder.router``.
"""

import argparse
import asyncio
import heapq
import logging
import math
import random
import signal
import time
import uuid
from dataclasses import dataclass
from http import HTTPStatus
from typing import Dict, List, Optional, Tuple

from fastapi import FastAPI
from fastapi.responses import ORJSONResponse

from sglang.srt.disaggregation.encoder.receiver import EncoderBootstrapServer
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# How often expired leases are swept (allocate also sweeps lazily).
_LEASE_SWEEP_INTERVAL_S = 1.0


@dataclass
class EncoderLease:
    lease_id: str
    url: str
    req_id: str
    patches: int
    created_at: float
    expires_at: float


@dataclass
class AllocationOutcome:
    lease: Optional[EncoderLease]
    healthy_count: int
    overloaded: bool = False
    min_load_patches: Optional[int] = None
    max_inflight_patches: int = 0


def _positive_number(value) -> Optional[float]:
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    ):
        return float(value)
    return None


class EncoderRouter(EncoderBootstrapServer):
    """Encoder registry + global patch ledger handing out per-item leases.

    Load of an encoder is the patch count it reported on its last ``/health``
    probe plus the patches of leases created since that probe started. Leases
    created before the probe are already part of the reported number (queued
    or running on E) or finished, so a lease whose ``/release`` was lost stops
    counting at the next probe. When no fresh report exists the load falls back
    to the sum of live leases. Leases expire ``SGLANG_ENCODER_ROUTER_LEASE_GRACE_S``
    after the item timeout, which reclaims leases of a crashed P.
    """

    def __init__(
        self,
        host: str,
        port: int,
        urls: Optional[List[str]] = None,
        health_check_interval: Optional[float] = None,
        health_check_timeout: Optional[float] = None,
        evicted_ttl: Optional[float] = None,
        max_inflight_patches: Optional[int] = None,
    ):
        self._leases: Dict[str, EncoderLease] = {}
        self._lease_id_by_req: Dict[str, str] = {}
        self._leases_by_url: Dict[str, Dict[str, EncoderLease]] = {}
        self._total_patches_by_url: Dict[str, int] = {}
        self._post_probe_patches_by_url: Dict[str, int] = {}
        self._expiry_heap: List[Tuple[float, str]] = []
        # url -> (reported inflight patches, monotonic time the probe started)
        self._reported_load: Dict[str, Tuple[int, float]] = {}
        self._lease_grace_s = max(
            0.0, float(envs.SGLANG_ENCODER_ROUTER_LEASE_GRACE_S.get())
        )
        self._max_inflight_patches: Optional[int] = (
            max(0, int(max_inflight_patches))
            if max_inflight_patches is not None
            else None
        )
        if health_check_interval is None:
            health_check_interval = envs.SGLANG_ENCODER_ROUTER_HEALTH_CHECK_INTERVAL.get()
        # A report older than a few probe periods means probes are failing;
        # stop trusting it and count live leases instead.
        self._report_stale_s = max(3.0 * float(health_check_interval), 5.0)
        super().__init__(
            host,
            port,
            urls=urls,
            health_check_interval=health_check_interval,
            health_check_timeout=health_check_timeout,
            evicted_ttl=evicted_ttl,
        )

    # ------------------------------------------------------------------ #
    # Ledger (thread-safe; shares the registry lock)                     #
    # ------------------------------------------------------------------ #
    def _ensure_ledger_indices_locked(self) -> None:
        """Lazily initialize O(1) ledger indices (e.g. for object.__new__ tests)."""
        if hasattr(self, "_leases_by_url"):
            return
        self._leases_by_url = {}
        self._total_patches_by_url = {}
        self._post_probe_patches_by_url = {}
        self._expiry_heap = []
        for lease in self._leases.values():
            self._leases_by_url.setdefault(lease.url, {})[lease.lease_id] = lease
            self._total_patches_by_url[lease.url] = (
                self._total_patches_by_url.get(lease.url, 0) + lease.patches
            )
            report = self._reported_load.get(lease.url)
            if report is not None and lease.created_at >= report[1]:
                self._post_probe_patches_by_url[lease.url] = (
                    self._post_probe_patches_by_url.get(lease.url, 0) + lease.patches
                )
            self._expiry_heap.append((lease.expires_at, lease.lease_id))
        heapq.heapify(self._expiry_heap)

    def _add_lease_locked(self, lease: EncoderLease) -> None:
        self._ensure_ledger_indices_locked()
        self._leases[lease.lease_id] = lease
        self._lease_id_by_req[lease.req_id] = lease.lease_id
        self._leases_by_url.setdefault(lease.url, {})[lease.lease_id] = lease
        self._total_patches_by_url[lease.url] = (
            self._total_patches_by_url.get(lease.url, 0) + lease.patches
        )
        report = self._reported_load.get(lease.url)
        if report is not None and lease.created_at >= report[1]:
            self._post_probe_patches_by_url[lease.url] = (
                self._post_probe_patches_by_url.get(lease.url, 0) + lease.patches
            )
        heapq.heappush(self._expiry_heap, (lease.expires_at, lease.lease_id))

    def _expire_leases_locked(self, now: float) -> List[EncoderLease]:
        self._ensure_ledger_indices_locked()
        expired: List[EncoderLease] = []
        heap = self._expiry_heap
        while heap and heap[0][0] <= now:
            _, lease_id = heapq.heappop(heap)
            lease = self._leases.get(lease_id)
            if lease is not None and lease.expires_at <= now:
                self._drop_lease_locked(lease)
                expired.append(lease)
        return expired

    def _drop_lease_locked(self, lease: EncoderLease) -> None:
        self._ensure_ledger_indices_locked()
        self._leases.pop(lease.lease_id, None)
        if self._lease_id_by_req.get(lease.req_id) == lease.lease_id:
            self._lease_id_by_req.pop(lease.req_id, None)
        bucket = self._leases_by_url.get(lease.url)
        if bucket is not None:
            bucket.pop(lease.lease_id, None)
            if not bucket:
                self._leases_by_url.pop(lease.url, None)
        rem_total = self._total_patches_by_url.get(lease.url, 0) - lease.patches
        if rem_total > 0:
            self._total_patches_by_url[lease.url] = rem_total
        else:
            self._total_patches_by_url.pop(lease.url, None)
        report = self._reported_load.get(lease.url)
        if report is not None and lease.created_at >= report[1]:
            rem_post = self._post_probe_patches_by_url.get(lease.url, 0) - lease.patches
            if rem_post > 0:
                self._post_probe_patches_by_url[lease.url] = rem_post
            else:
                self._post_probe_patches_by_url.pop(lease.url, None)
        # Bound stale entries left in the min-heap by normal /release calls.
        if len(self._expiry_heap) > max(1024, 4 * len(self._leases)):
            self._expiry_heap = [
                (live.expires_at, live.lease_id) for live in self._leases.values()
            ]
            heapq.heapify(self._expiry_heap)

    def _load_locked(self, url: str, now: float) -> int:
        self._ensure_ledger_indices_locked()
        report = self._reported_load.get(url)
        if report is None or now - report[1] > self._report_stale_s:
            return self._total_patches_by_url.get(url, 0)
        return report[0] + self._post_probe_patches_by_url.get(url, 0)

    def _effective_max_inflight_patches(self) -> int:
        override = getattr(self, "_max_inflight_patches", None)
        if override is not None:
            return max(0, int(override))
        return max(
            0, int(envs.SGLANG_ENCODER_ROUTER_MAX_INFLIGHT_PATCHES.get() or 0)
        )

    def allocate_ex(
        self,
        req_id: str,
        patch_count: int,
        *,
        timeout_s: Optional[float] = None,
        exclude_urls: Optional[List[str]] = None,
        allow_overflow_reject: bool = False,
        now: Optional[float] = None,
    ) -> AllocationOutcome:
        """Lease the least-loaded healthy encoder not in ``exclude_urls``.

        When ``allow_overflow_reject`` is True and a positive
        ``max_inflight_patches`` watermark is configured, rejects immediately
        with ``overloaded=True`` once every candidate encoder already meets or
        exceeds the watermark (checked against pre-allocation ``min_load`` so an
        idle encoder never refuses a single oversized image/video item).
        """
        now = time.monotonic() if now is None else float(now)
        excluded = {self._normalize_url(u) for u in (exclude_urls or ())}
        item_timeout = _positive_number(timeout_s) or float(
            envs.SGLANG_ENCODER_ITEM_TIMEOUT_S.get()
        )
        watermark = self._effective_max_inflight_patches()
        with self._lock:
            self._expire_leases_locked(now)
            healthy = list(self._urls)
            candidates = [u for u in healthy if u not in excluded]
            if not candidates:
                return AllocationOutcome(
                    lease=None,
                    healthy_count=len(healthy),
                    max_inflight_patches=watermark,
                )
            loads = {u: self._load_locked(u, now) for u in candidates}
            min_load = min(loads.values())
            if allow_overflow_reject and watermark > 0 and min_load >= watermark:
                return AllocationOutcome(
                    lease=None,
                    healthy_count=len(healthy),
                    overloaded=True,
                    min_load_patches=min_load,
                    max_inflight_patches=watermark,
                )
            url = random.choice([u for u in candidates if loads[u] == min_load])
            previous = self._lease_id_by_req.get(req_id)
            if previous is not None and previous in self._leases:
                # The same attempt id re-allocating supersedes its old lease.
                self._drop_lease_locked(self._leases[previous])
            lease = EncoderLease(
                lease_id=uuid.uuid4().hex,
                url=url,
                req_id=req_id,
                patches=max(0, int(patch_count)),
                created_at=now,
                expires_at=now + item_timeout + self._lease_grace_s,
            )
            self._add_lease_locked(lease)
        return AllocationOutcome(
            lease=lease,
            healthy_count=len(healthy),
            min_load_patches=min_load,
            max_inflight_patches=watermark,
        )

    def allocate(
        self,
        req_id: str,
        patch_count: int,
        *,
        timeout_s: Optional[float] = None,
        exclude_urls: Optional[List[str]] = None,
        allow_overflow_reject: bool = False,
        now: Optional[float] = None,
    ) -> Tuple[Optional[EncoderLease], int]:
        """Lease the least-loaded healthy encoder not in ``exclude_urls``.

        Returns ``(lease, healthy_count)``; ``lease`` is None when every
        healthy encoder is excluded, none is registered, or overflow shedding
        rejected the allocation.
        """
        outcome = self.allocate_ex(
            req_id,
            patch_count,
            timeout_s=timeout_s,
            exclude_urls=exclude_urls,
            allow_overflow_reject=allow_overflow_reject,
            now=now,
        )
        return outcome.lease, outcome.healthy_count

    def release(
        self,
        *,
        lease_id: Optional[str] = None,
        req_id: Optional[str] = None,
        outcome: Optional[str] = None,
    ) -> bool:
        """Idempotently drop a lease and feed ``outcome`` to the breaker."""
        with self._lock:
            if lease_id is None and req_id is not None:
                lease_id = self._lease_id_by_req.get(req_id)
            lease = self._leases.get(lease_id) if lease_id is not None else None
            if lease is not None:
                self._drop_lease_locked(lease)
        if lease is None:
            return False
        if outcome == "success":
            self.record_request_success(lease.url)
        elif outcome == "failure":
            self.record_request_failure(lease.url)
        return True

    def record_reported_load(
        self, url: str, inflight_patches: int, probe_started: float
    ) -> None:
        norm = self._normalize_url(url)
        probe_ts = float(probe_started)
        with self._lock:
            self._ensure_ledger_indices_locked()
            self._reported_load[norm] = (
                max(0, int(inflight_patches)),
                probe_ts,
            )
            post_sum = sum(
                lease.patches
                for lease in self._leases_by_url.get(norm, {}).values()
                if lease.created_at >= probe_ts
            )
            if post_sum > 0:
                self._post_probe_patches_by_url[norm] = post_sum
            else:
                self._post_probe_patches_by_url.pop(norm, None)

    def load_snapshot(self, now: Optional[float] = None) -> Dict[str, dict]:
        now = time.monotonic() if now is None else float(now)
        with self._lock:
            self._expire_leases_locked(now)
            snapshot = {}
            for url in self._urls:
                report = self._reported_load.get(url)
                snapshot[url] = {
                    "load_patches": self._load_locked(url, now),
                    "reported_inflight_patches": report[0] if report else None,
                    "report_age_s": now - report[1] if report else None,
                    "leases": len(self._leases_by_url.get(url, ())),
                }
            return snapshot

    # ------------------------------------------------------------------ #
    # Health probe with load calibration                                 #
    # ------------------------------------------------------------------ #
    async def _probe(self, session, url: str) -> bool:
        probe_started = time.monotonic()
        try:
            async with session.get(f"{url}/health") as resp:
                if resp.status != 200:
                    return False
                try:
                    body = await resp.json(content_type=None)
                except Exception:
                    body = None
        except Exception:
            return False
        inflight = body.get("inflight_patches") if isinstance(body, dict) else None
        if isinstance(inflight, (int, float)) and not isinstance(inflight, bool):
            self.record_reported_load(url, int(inflight), probe_started)
        return True

    async def _lease_sweep_loop(self) -> None:
        while True:
            await asyncio.sleep(_LEASE_SWEEP_INTERVAL_S)
            with self._lock:
                expired = self._expire_leases_locked(time.monotonic())
            if expired:
                logger.warning(
                    "Encoder router reclaimed %d expired lease(s) "
                    "(no /release from P within item timeout + %.1fs)",
                    len(expired),
                    self._lease_grace_s,
                )

    def _background_coroutines(self) -> list:
        return super()._background_coroutines() + [self._lease_sweep_loop()]

    # ------------------------------------------------------------------ #
    # HTTP routes                                                        #
    # ------------------------------------------------------------------ #
    def _install_routes(self, app: FastAPI) -> None:
        @app.post("/allocate")
        async def _allocate(data: dict):
            req_id = data.get("req_id")
            patch_count = data.get("patch_count", 0)
            exclude_urls = data.get("exclude_urls") or []
            allow_overflow_reject = data.get("allow_overflow_reject", False)
            if (
                not isinstance(req_id, str)
                or not req_id
                or not isinstance(patch_count, int)
                or isinstance(patch_count, bool)
                or patch_count < 0
                or not isinstance(exclude_urls, list)
                or not all(isinstance(u, str) for u in exclude_urls)
                or not isinstance(allow_overflow_reject, bool)
            ):
                return ORJSONResponse(
                    {
                        "error": "invalid_request",
                        "message": "expected req_id: str, patch_count: int >= 0, "
                        "exclude_urls: list[str], allow_overflow_reject: bool",
                    },
                    status_code=HTTPStatus.BAD_REQUEST,
                )
            outcome = self.allocate_ex(
                req_id,
                patch_count,
                timeout_s=data.get("timeout_s"),
                exclude_urls=exclude_urls,
                allow_overflow_reject=allow_overflow_reject,
            )
            if outcome.lease is None:
                if outcome.overloaded:
                    return ORJSONResponse(
                        {
                            "error": "encoder_overloaded",
                            "healthy_count": outcome.healthy_count,
                            "min_load_patches": outcome.min_load_patches,
                            "max_inflight_patches": outcome.max_inflight_patches,
                        },
                        status_code=HTTPStatus.SERVICE_UNAVAILABLE,
                    )
                return ORJSONResponse(
                    {
                        "error": "no_encoder_available",
                        "healthy_count": outcome.healthy_count,
                    },
                    status_code=HTTPStatus.SERVICE_UNAVAILABLE,
                )
            lease = outcome.lease
            return ORJSONResponse(
                {
                    "encoder_url": lease.url,
                    "lease_id": lease.lease_id,
                    "lease_ttl_s": lease.expires_at - lease.created_at,
                }
            )

        @app.post("/release")
        async def _release(data: dict):
            lease_id = data.get("lease_id")
            req_id = data.get("req_id")
            outcome = data.get("outcome")
            if not (isinstance(lease_id, str) and lease_id) and not (
                isinstance(req_id, str) and req_id
            ):
                return ORJSONResponse(
                    {"error": "invalid_request", "message": "missing lease_id or req_id"},
                    status_code=HTTPStatus.BAD_REQUEST,
                )
            released = self.release(
                lease_id=lease_id if isinstance(lease_id, str) else None,
                req_id=req_id if isinstance(req_id, str) else None,
                outcome=outcome if isinstance(outcome, str) else None,
            )
            return ORJSONResponse({"released": released})

        @app.get("/encoder_loads")
        async def _encoder_loads():
            return ORJSONResponse(
                {
                    "encoders": self.load_snapshot(),
                    "max_inflight_patches": self._effective_max_inflight_patches(),
                }
            )


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Control-plane router for EPD encoders."
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8997)
    parser.add_argument(
        "--encoder-urls",
        nargs="*",
        default=[],
        help="Static encoder URLs; encoders may also register dynamically.",
    )
    parser.add_argument(
        "--health-check-interval",
        type=float,
        default=None,
        help="Seconds between /health probes "
        "(default SGLANG_ENCODER_ROUTER_HEALTH_CHECK_INTERVAL).",
    )
    parser.add_argument(
        "--max-inflight-patches",
        type=int,
        default=None,
        help="Soft per-encoder inflight patch watermark for proactive overflow "
        "shedding (0 disables; default SGLANG_ENCODER_ROUTER_MAX_INFLIGHT_PATCHES).",
    )
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(),
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    )

    router = EncoderRouter(
        host=args.host,
        port=args.port,
        urls=list(args.encoder_urls),
        health_check_interval=args.health_check_interval,
        max_inflight_patches=args.max_inflight_patches,
    )

    def _stop(*_):
        router.close()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    while router.thread.is_alive():
        router.thread.join(timeout=1.0)


if __name__ == "__main__":
    main()
