"""Stateless active-active control-plane router for EPD encoders.

Prefill (P) workers configured with ``--encoder-router-url`` ask any router
replica via ``POST /allocate`` which encoder (E) should run each encode item.
Media bytes never pass through the router: P posts ``/encode_bin`` directly to
the chosen E, and E pushes embeddings back to P over ZMQ.

Designed for stateless multi-replica deployment (for example, 3 replicas
behind a Kubernetes ``ClusterIP`` Service with no leader election or external
state store), modeled on ``sgl-router``:

* **Discovery**: Each replica independently discovers encoders via Kubernetes
  ``EndpointSlice`` watching (``--service-discovery``, Pod-UID keyed so pod
  reincarnation sheds stale breaker/load state), static ``--encoder-urls``, or
  optional dynamic ``/register_encoder_url`` registration.
* **Engine-reported load sync**: E streams real-time ``inflight_patches`` and
  rank counts over ZMQ PUB (auto-discovered via ``load_pub_port``) with fast
  pure-memory ``GET /load`` polling fallback and ``/health`` calibration.
* **Time-decayed optimistic delta + Admission + P2C**: Between engine reports,
  each replica adds only a short exponentially decaying local delta
  (``SGLANG_ENCODER_ROUTER_LOCAL_DELTA_TAU_S``), applies overflow watermark
  admission (``max_inflight_patches`` when ``allow_overflow_reject=True``),
  and picks via Power-of-Two-Choices (``p2c``) so concurrent replicas do not
  herd onto one global minimum. No stateful ``lease_id`` or ``/release``
  affinity is required.
* **Independent circuit breaker**: Each replica runs periodic ``/health``
  probes and accepts stateless ``POST /report_outcome`` reports to evict and
  automatically revive failing encoders.

Run with ``python -m sglang.srt.disaggregation.encoder.router``.
"""

import argparse
import asyncio
import contextlib
import json
import logging
import math
import os
import random
import signal
import ssl
import time
from collections import deque
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

import aiohttp
import zmq
import zmq.asyncio
from fastapi import FastAPI

from sglang.srt.disaggregation.encoder.receiver import EncoderBootstrapServer
from sglang.srt.environ import envs
from sglang.srt.utils.json_response import ORJSONResponse

logger = logging.getLogger(__name__)

_DEFAULT_K8S_SA_DIR = "/var/run/secrets/kubernetes.io/serviceaccount"
_LOAD_ZMQ_STALE_FACTOR = 2.0


@dataclass
class ReportedLoad:
    inflight_patches: int
    ts: float
    min_rank_inflight_patches: Optional[int] = None
    pending_requests: int = 0
    dp_size: Optional[int] = None
    alive_ranks: Optional[int] = None
    source: str = "health"


@dataclass
class DiscoveredEndpoint:
    worker_id: str
    url: str


@dataclass
class AllocationOutcome:
    encoder_url: Optional[str]
    healthy_count: int
    overloaded: bool = False
    min_load_patches: Optional[int] = None
    max_inflight_patches: int = 0
    policy: str = "p2c"


def _normalize_selector(terms: Optional[List[str]]) -> str:
    if not terms:
        return ""
    parts: List[str] = []
    for raw in terms:
        for piece in str(raw).split(","):
            piece = piece.strip()
            if piece:
                parts.append(piece)
    return ",".join(parts)


def _positive_int(value: Any) -> Optional[int]:
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    ):
        return int(value)
    return None


def _nonneg_int(value: Any) -> Optional[int]:
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    ):
        return int(value)
    return None


def _zmq_endpoint_for_url(http_url: str, pub_port: int) -> Optional[str]:
    parsed = urlparse(http_url)
    host = parsed.hostname
    if not host:
        return None
    if ":" in host and not host.startswith("["):
        return f"tcp://[{host}]:{int(pub_port)}"
    return f"tcp://{host}:{int(pub_port)}"


def _k8s_slice_key(es: Dict[str, Any]) -> str:
    meta = es.get("metadata") or {}
    uid = meta.get("uid")
    if isinstance(uid, str) and uid:
        return uid
    ns = meta.get("namespace") or ""
    name = meta.get("name") or ""
    return f"{ns}/{name}"


def extract_endpoints_from_slice(
    es: Dict[str, Any], default_port: int = 30000
) -> Dict[str, DiscoveredEndpoint]:
    """Convert one Kubernetes EndpointSlice dict into ``worker_id -> DiscoveredEndpoint``.

    Matches ``sgl-router/src/discovery/k8s.rs``:
    * Skips endpoints where ``conditions.ready`` is explicitly ``False``.
    * Port comes from ``ports[0].port`` (defaulting to ``default_port``).
    * Keys each endpoint by ``{ns}/{targetRef.uid}`` when available so Pod
      reincarnation at the same IP sheds stale breaker/load state.
    """
    ports = es.get("ports") or []
    port = int(default_port)
    if isinstance(ports, list) and ports:
        first = ports[0]
        if isinstance(first, dict) and isinstance(first.get("port"), int):
            if first["port"] > 0:
                port = int(first["port"])

    meta = es.get("metadata") or {}
    ns = str(meta.get("namespace") or "")
    slice_name = str(meta.get("name") or "")
    is_v6 = es.get("addressType") == "IPv6"

    out: Dict[str, DiscoveredEndpoint] = {}
    for ep in es.get("endpoints") or ():
        if not isinstance(ep, dict):
            continue
        cond = ep.get("conditions") or {}
        if isinstance(cond, dict) and cond.get("ready") is False:
            continue
        target_ref = ep.get("targetRef") or {}
        pod_uid = target_ref.get("uid") if isinstance(target_ref, dict) else None
        for addr in ep.get("addresses") or ():
            if not isinstance(addr, str) or not addr:
                continue
            host = (
                f"[{addr}]"
                if (is_v6 or (":" in addr and not addr.startswith("[")))
                else addr
            )
            url = EncoderBootstrapServer._normalize_url(f"http://{host}:{port}")
            wid = (
                f"{ns}/{pod_uid}"
                if isinstance(pod_uid, str) and pod_uid
                else f"{ns}/{slice_name}/{addr}:{port}"
            )
            out[f"{wid}|{url}"] = DiscoveredEndpoint(worker_id=wid, url=url)
    return out


class EncoderRouter(EncoderBootstrapServer):
    """Stateless control-plane encoder router using Admission + P2C + live load sync."""

    def __init__(
        self,
        host: str,
        port: int,
        urls: Optional[List[str]] = None,
        health_check_interval: Optional[float] = None,
        health_check_timeout: Optional[float] = None,
        evicted_ttl: Optional[float] = None,
        max_inflight_patches: Optional[int] = None,
        *,
        policy: Optional[str] = None,
        policy_choices: Optional[int] = None,
        load_poll_interval: Optional[float] = None,
        local_delta_tau_s: Optional[float] = None,
        service_discovery: bool = False,
        service_discovery_namespace: Optional[str] = None,
        encoder_selector: Optional[str] = None,
        encoder_default_port: int = 30000,
        k8s_api_server: Optional[str] = None,
        k8s_token: Optional[str] = None,
        k8s_ca_cert: Optional[str] = None,
    ):
        self._reported_load: Dict[str, ReportedLoad] = {}
        self._local_dispatches: Dict[str, deque] = {}
        self._load_pub_info: Dict[str, Tuple[str, bytes]] = {}
        self._load_endpoint_unsupported: Set[str] = set()
        self._load_endpoint_unsupported_until: Dict[str, float] = {}
        self._load_503_woken: Set[str] = set()
        self._zmq_last_cursor: Dict[str, Tuple[Optional[str], int]] = {}
        self._manual_urls: Set[str] = set()
        self._k8s_per_slice: Dict[str, Dict[str, DiscoveredEndpoint]] = {}
        self._k8s_urls: Dict[str, str] = {}

        self._max_inflight_patches: Optional[int] = (
            max(0, int(max_inflight_patches))
            if max_inflight_patches is not None
            else None
        )
        self._policy_override: Optional[str] = (
            policy.strip().lower() if isinstance(policy, str) and policy.strip() else None
        )
        self._policy_choices_override: Optional[int] = (
            max(1, int(policy_choices)) if policy_choices is not None else None
        )
        self._load_poll_interval_override: Optional[float] = (
            max(0.0, float(load_poll_interval))
            if load_poll_interval is not None
            else None
        )
        self._local_delta_tau_override: Optional[float] = (
            max(0.0, float(local_delta_tau_s))
            if local_delta_tau_s is not None
            else None
        )

        self._service_discovery = bool(service_discovery)
        self._service_discovery_synced = not self._service_discovery
        self._service_discovery_namespace = service_discovery_namespace
        self._encoder_selector = (encoder_selector or "").strip()
        self._encoder_default_port = max(1, int(encoder_default_port))
        self._k8s_api_server = (
            k8s_api_server.rstrip("/") if isinstance(k8s_api_server, str) and k8s_api_server else None
        )
        self._k8s_token = k8s_token
        self._k8s_ca_cert = k8s_ca_cert
        self._load_sub_wake: Optional[asyncio.Event] = None

        if health_check_interval is None:
            health_check_interval = envs.SGLANG_ENCODER_ROUTER_HEALTH_CHECK_INTERVAL.get()
        effective_poll = (
            self._load_poll_interval_override
            if self._load_poll_interval_override is not None
            else float(envs.SGLANG_ENCODER_ROUTER_LOAD_POLL_INTERVAL_S.get())
        )
        cadence = max(float(health_check_interval or 0.0), effective_poll, 0.5)
        self._report_stale_s = max(3.0 * cadence, 5.0)
        if (
            self._service_discovery
            and not self._encoder_selector
            and not urls
        ):
            logger.warning(
                "K8s service discovery enabled without --encoder-selector: "
                "watching all EndpointSlices in namespace %r",
                self._service_discovery_namespace or "<default>",
            )
        super().__init__(
            host,
            port,
            urls=urls,
            health_check_interval=health_check_interval,
            health_check_timeout=health_check_timeout,
            evicted_ttl=evicted_ttl,
        )

    # ------------------------------------------------------------------ #
    # Internal state & configuration helpers                             #
    # ------------------------------------------------------------------ #
    def _ensure_router_state_locked(self) -> None:
        if not hasattr(self, "_reported_load"):
            self._reported_load = {}
        if not hasattr(self, "_local_dispatches"):
            self._local_dispatches = {}
        if not hasattr(self, "_load_pub_info"):
            self._load_pub_info = {}
        if not hasattr(self, "_load_endpoint_unsupported"):
            self._load_endpoint_unsupported = set()
        if not hasattr(self, "_load_endpoint_unsupported_until"):
            self._load_endpoint_unsupported_until = {}
        if not hasattr(self, "_load_503_woken"):
            self._load_503_woken = set()
        if not hasattr(self, "_zmq_last_cursor"):
            self._zmq_last_cursor = {}
        if not hasattr(self, "_manual_urls"):
            self._manual_urls = set()
        if not hasattr(self, "_k8s_per_slice"):
            self._k8s_per_slice = {}
        if not hasattr(self, "_k8s_urls"):
            self._k8s_urls = {}

    def _effective_max_inflight_patches(self) -> int:
        override = getattr(self, "_max_inflight_patches", None)
        if override is not None:
            return max(0, int(override))
        return max(
            0, int(envs.SGLANG_ENCODER_ROUTER_MAX_INFLIGHT_PATCHES.get() or 0)
        )

    def _effective_policy(self) -> str:
        override = getattr(self, "_policy_override", None)
        val = override or str(envs.SGLANG_ENCODER_ROUTER_POLICY.get() or "p2c").strip().lower()
        return val if val in ("p2c", "min_load") else "p2c"

    def _effective_policy_choices(self) -> int:
        override = getattr(self, "_policy_choices_override", None)
        if override is not None:
            return max(1, int(override))
        return max(1, int(envs.SGLANG_ENCODER_ROUTER_POLICY_CHOICES.get() or 2))

    def _effective_load_poll_interval(self) -> float:
        override = getattr(self, "_load_poll_interval_override", None)
        if override is not None:
            return max(0.0, float(override))
        return max(0.0, float(envs.SGLANG_ENCODER_ROUTER_LOAD_POLL_INTERVAL_S.get()))

    def _effective_local_delta_tau(self) -> float:
        override = getattr(self, "_local_delta_tau_override", None)
        if override is not None:
            return max(0.0, float(override))
        return max(0.0, float(envs.SGLANG_ENCODER_ROUTER_LOCAL_DELTA_TAU_S.get()))

    def _wake_load_sub_manager(self) -> None:
        ev = getattr(self, "_load_sub_wake", None)
        if ev is not None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            ev_loop = getattr(self, "_load_sub_loop", None)
            if loop is not None and loop is ev_loop:
                ev.set()
            elif ev_loop is not None and not ev_loop.is_closed():
                with contextlib.suppress(RuntimeError):
                    ev_loop.call_soon_threadsafe(ev.set)

    # ------------------------------------------------------------------ #
    # Registration & Kubernetes EndpointSlice reconciliation           #
    # ------------------------------------------------------------------ #
    def register(self, url: str, *, heartbeat: bool = False) -> bool:
        norm = self._normalize_url(url)
        with self._lock:
            self._ensure_router_state_locked()
            if norm not in getattr(self, "_static_urls", ()):
                self._manual_urls.add(norm)
        added = super().register(url, heartbeat=heartbeat)
        if added:
            self._wake_load_sub_manager()
        return added

    def unregister(self, url: str) -> bool:
        norm = self._normalize_url(url)
        removed = super().unregister(url)
        with self._lock:
            self._ensure_router_state_locked()
            self._manual_urls.discard(norm)
            self._forget_url_state_locked(norm)
        self._wake_load_sub_manager()
        return removed

    def _forget_url_state_locked(self, url: str) -> None:
        self._reported_load.pop(url, None)
        self._local_dispatches.pop(url, None)
        self._load_pub_info.pop(url, None)
        self._load_endpoint_unsupported.discard(url)
        self._load_endpoint_unsupported_until.pop(url, None)
        self._load_503_woken.discard(url)
        self._zmq_last_cursor.pop(url, None)

    def _drop_url_completely_locked(self, url: str) -> None:
        if url in self._urls:
            self._urls.remove(url)
        self._evicted_urls.pop(url, None)
        self._health_fail_counts.pop(url, None)
        if hasattr(self, "_req_fail_timestamps"):
            self._req_fail_timestamps.pop(url, None)
        self._forget_url_state_locked(url)

    def _reconcile_k8s_union_locked(self) -> Tuple[List[str], List[str]]:
        """Diff global K8s EndpointSlice union against previous ``_k8s_urls``.

        Handles pod-UID changes at the same IP as Removed -> Added so old
        breaker and reported-load state is cleanly shed.
        """
        self._ensure_router_state_locked()
        new_union: Dict[str, str] = {}
        for slice_eps in self._k8s_per_slice.values():
            for ep in slice_eps.values():
                # Keep deterministic worker_id if an address appears in overlapping slices.
                if ep.url not in new_union or ep.worker_id < new_union[ep.url]:
                    new_union[ep.url] = ep.worker_id

        static_or_manual = getattr(self, "_static_urls", set()) | self._manual_urls
        added: List[str] = []
        removed: List[str] = []

        # 1. Dropped or UID-rotated URLs.
        for old_url, old_wid in list(self._k8s_urls.items()):
            new_wid = new_union.get(old_url)
            if new_wid is None:
                if old_url not in static_or_manual:
                    self._drop_url_completely_locked(old_url)
                    removed.append(old_url)
            elif new_wid != old_wid:
                # Pod restarted on same IP -> shed stale breaker / load state before re-add.
                self._evicted_urls.pop(old_url, None)
                self._health_fail_counts.pop(old_url, None)
                if hasattr(self, "_req_fail_timestamps"):
                    self._req_fail_timestamps.pop(old_url, None)
                self._forget_url_state_locked(old_url)
                if old_url not in self._urls:
                    self._urls.append(old_url)
                added.append(old_url)

        # 2. Brand new K8s URLs.
        for new_url, new_wid in new_union.items():
            if new_url not in self._k8s_urls:
                if new_url not in self._urls and new_url not in self._evicted_urls:
                    self._urls.append(new_url)
                added.append(new_url)

        self._k8s_urls = new_union
        self._service_discovery_synced = True
        return added, removed

    def reconcile_endpointslices(self, slices: List[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
        """Replace the full K8s EndpointSlice snapshot atomically and diff."""
        per_slice: Dict[str, Dict[str, DiscoveredEndpoint]] = {}
        default_port = getattr(self, "_encoder_default_port", 30000)
        for es in slices:
            if not isinstance(es, dict):
                continue
            key = _k8s_slice_key(es)
            per_slice[key] = extract_endpoints_from_slice(es, default_port=default_port)
        with self._lock:
            self._ensure_router_state_locked()
            self._k8s_per_slice = per_slice
            added, removed = self._reconcile_k8s_union_locked()
        if added or removed:
            self._wake_load_sub_manager()
        return added, removed

    def apply_k8s_watch_event(self, event_type: str, obj: Dict[str, Any]) -> Tuple[List[str], List[str]]:
        """Apply one K8s WATCH event (``ADDED``, ``MODIFIED``, ``DELETED``)."""
        if not isinstance(obj, dict):
            return [], []
        key = _k8s_slice_key(obj)
        default_port = getattr(self, "_encoder_default_port", 30000)
        etype = (event_type or "").upper()
        with self._lock:
            self._ensure_router_state_locked()
            if etype == "DELETED":
                self._k8s_per_slice.pop(key, None)
            elif etype in ("ADDED", "MODIFIED"):
                self._k8s_per_slice[key] = extract_endpoints_from_slice(
                    obj, default_port=default_port
                )
            else:
                return [], []
            added, removed = self._reconcile_k8s_union_locked()
        if added or removed:
            self._wake_load_sub_manager()
        return added, removed

    def is_ready(self) -> bool:
        with self._lock:
            if getattr(self, "_service_discovery", False) and not getattr(
                self, "_service_discovery_synced", False
            ):
                return False
            return len(self._urls) > 0

    # ------------------------------------------------------------------ #
    # Load model: engine-reported gauge + short time-decayed local delta #
    # ------------------------------------------------------------------ #
    def _local_delta_locked(
        self, url: str, now: float, *, min_ts: Optional[float]
    ) -> float:
        dq = self._local_dispatches.get(url)
        if not dq:
            return 0.0
        tau = self._effective_local_delta_tau()
        if tau <= 0:
            dq.clear()
            self._local_dispatches.pop(url, None)
            return 0.0
        max_age = max(5.0 * tau, 2.0)
        cutoff = now - max_age
        if min_ts is not None and min_ts > cutoff:
            cutoff = min_ts
        while dq and dq[0][0] < cutoff:
            dq.popleft()
        if not dq:
            self._local_dispatches.pop(url, None)
            return 0.0
        delta = 0.0
        for created_at, patches in dq:
            if created_at < cutoff:
                continue
            dt = max(0.0, now - created_at)
            delta += patches * math.exp(-dt / tau)
        return delta

    def _record_local_dispatch_locked(
        self, url: str, patch_count: int, now: float
    ) -> None:
        self._ensure_router_state_locked()
        tau = self._effective_local_delta_tau()
        if tau <= 0 or patch_count <= 0:
            return
        dq = self._local_dispatches.setdefault(url, deque())
        dq.append((now, int(patch_count)))
        # Keep the per-URL delta queue bounded on extreme bursts.
        max_len = 2048
        while len(dq) > max_len:
            dq.popleft()

    def _load_locked(self, url: str, now: float) -> int:
        self._ensure_router_state_locked()
        report = self._reported_load.get(url)
        if report is None:
            return int(round(self._local_delta_locked(url, now, min_ts=None)))
        delta = self._local_delta_locked(url, now, min_ts=report.ts)
        return int(round(report.inflight_patches + delta))

    def _has_zero_alive_ranks_locked(self, url: str) -> bool:
        report = self._reported_load.get(url)
        return report is not None and report.alive_ranks == 0

    def record_reported_load(
        self,
        url: str,
        inflight_patches: int,
        probe_started: float,
        *,
        min_rank_inflight_patches: Optional[int] = None,
        pending_requests: Optional[int] = None,
        dp_size: Optional[int] = None,
        alive_ranks: Optional[int] = None,
        source: str = "health",
        load_pub_port: Optional[int] = None,
        load_pub_topic: Optional[str] = None,
    ) -> None:
        norm = self._normalize_url(url)
        probe_ts = float(probe_started)
        pub_changed = False
        with self._lock:
            self._ensure_router_state_locked()
            prev = self._reported_load.get(norm)
            # Never overwrite a newer reading (e.g. concurrent ZMQ push vs slow HTTP probe).
            if prev is None or probe_ts >= prev.ts:
                self._reported_load[norm] = ReportedLoad(
                    inflight_patches=max(0, int(inflight_patches)),
                    min_rank_inflight_patches=(
                        max(0, int(min_rank_inflight_patches))
                        if min_rank_inflight_patches is not None
                        else None
                    ),
                    pending_requests=(
                        max(0, int(pending_requests))
                        if pending_requests is not None
                        else 0
                    ),
                    dp_size=_positive_int(dp_size),
                    alive_ranks=_nonneg_int(alive_ranks),
                    ts=probe_ts,
                    source=source,
                )
                dq = self._local_dispatches.get(norm)
                if dq:
                    while dq and dq[0][0] < probe_ts:
                        dq.popleft()
                    if not dq:
                        self._local_dispatches.pop(norm, None)

            if load_pub_port is not None and int(load_pub_port) > 0:
                tcp_ep = _zmq_endpoint_for_url(norm, int(load_pub_port))
                topic_bytes = (
                    (load_pub_topic or "encoder_load").encode("utf-8")
                    if isinstance(load_pub_topic, str)
                    else b"encoder_load"
                )
                if tcp_ep is not None:
                    new_pub = (tcp_ep, topic_bytes)
                    if self._load_pub_info.get(norm) != new_pub:
                        self._load_pub_info[norm] = new_pub
                        pub_changed = True
        if pub_changed:
            self._wake_load_sub_manager()

    # ------------------------------------------------------------------ #
    # Admission + Power-of-Two-Choices (P2C) selection                   #
    # ------------------------------------------------------------------ #
    def _pick_from_admitted_locked(
        self, admitted: List[str], loads: Dict[str, int], now: float
    ) -> Tuple[str, str]:
        policy = self._effective_policy()
        if len(admitted) == 1:
            return admitted[0], policy

        if policy == "p2c":
            k = min(self._effective_policy_choices(), len(admitted))
            pool = admitted if k >= len(admitted) else random.sample(admitted, k)
        else:
            pool = admitted

        reports = [self._reported_load.get(u) for u in pool]
        is_stale = [
            r is not None and (now - r.ts) > self._report_stale_s for r in reports
        ]
        fresh_reports = [
            r for r, stale in zip(reports, is_stale) if not stale
        ]
        use_per_rank = bool(fresh_reports) and all(
            r is not None and r.alive_ranks is not None and r.alive_ranks > 0
            for r in fresh_reports
        )
        scores = {}
        for u, r, stale in zip(pool, reports, is_stale):
            stale_tier = 1 if stale else 0
            if (
                use_per_rank
                and r is not None
                and r.alive_ranks is not None
                and r.alive_ranks > 0
            ):
                primary = loads[u] / float(r.alive_ranks)
            else:
                primary = float(loads[u])
            scores[u] = (stale_tier, primary, loads[u])

        best_score = min(scores.values())
        best = [u for u in pool if scores[u] == best_score]
        return random.choice(best), policy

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
        """Select a healthy encoder not in ``exclude_urls`` using Admission + P2C.

        Stateful per-request leases are not created; short-window optimistic
        local dispatches fill only the sub-second gap before E's next ZMQ PUB or
        ``GET /load`` report.
        """
        del timeout_s  # Kept in signature & HTTP contract for client compatibility.
        now = time.monotonic() if now is None else float(now)
        excluded = {self._normalize_url(u) for u in (exclude_urls or ())}
        watermark = self._effective_max_inflight_patches()
        policy = self._effective_policy()
        with self._lock:
            self._ensure_router_state_locked()
            healthy = list(self._urls)
            alive_healthy = [
                u for u in healthy if not self._has_zero_alive_ranks_locked(u)
            ]
            candidates = [u for u in alive_healthy if u not in excluded]
            if not candidates:
                return AllocationOutcome(
                    encoder_url=None,
                    healthy_count=len(alive_healthy),
                    max_inflight_patches=watermark,
                    policy=policy,
                )
            loads = {u: self._load_locked(u, now) for u in candidates}
            min_load = min(loads.values())
            if allow_overflow_reject and watermark > 0:
                admitted = [u for u in candidates if loads[u] < watermark]
                if not admitted:
                    return AllocationOutcome(
                        encoder_url=None,
                        healthy_count=len(alive_healthy),
                        overloaded=True,
                        min_load_patches=min_load,
                        max_inflight_patches=watermark,
                        policy=policy,
                    )
            else:
                admitted = candidates

            url, chosen_policy = self._pick_from_admitted_locked(admitted, loads, now)
            self._record_local_dispatch_locked(url, max(0, int(patch_count)), now)
        return AllocationOutcome(
            encoder_url=url,
            healthy_count=len(alive_healthy),
            min_load_patches=min_load,
            max_inflight_patches=watermark,
            policy=chosen_policy,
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
    ) -> Tuple[Optional[str], int]:
        """Return ``(encoder_url, healthy_count)`` from ``allocate_ex``."""
        outcome = self.allocate_ex(
            req_id,
            patch_count,
            timeout_s=timeout_s,
            exclude_urls=exclude_urls,
            allow_overflow_reject=allow_overflow_reject,
            now=now,
        )
        return outcome.encoder_url, outcome.healthy_count

    def report_outcome(
        self, encoder_url: str, outcome: str, *, now: Optional[float] = None
    ) -> bool:
        """Stateless circuit-breaker feedback for ``encoder_url``."""
        if not isinstance(encoder_url, str) or not encoder_url:
            return False
        if outcome == "success":
            self.record_request_success(encoder_url)
            return True
        if outcome == "failure":
            self.record_request_failure(encoder_url, now=now)
            return True
        return False

    def load_snapshot(self, now: Optional[float] = None) -> Dict[str, dict]:
        now = time.monotonic() if now is None else float(now)
        with self._lock:
            self._ensure_router_state_locked()
            snapshot = {}
            for url in self._urls:
                report = self._reported_load.get(url)
                delta = self._local_delta_locked(
                    url, now, min_ts=report.ts if report is not None else None
                )
                load_val = (
                    int(round(report.inflight_patches + delta))
                    if report is not None
                    else int(round(delta))
                )
                snapshot[url] = {
                    "load_patches": load_val,
                    "reported_inflight_patches": (
                        report.inflight_patches if report is not None else None
                    ),
                    "min_rank_inflight_patches": (
                        report.min_rank_inflight_patches
                        if report is not None
                        else None
                    ),
                    "pending_requests": (
                        report.pending_requests if report is not None else 0
                    ),
                    "dp_size": report.dp_size if report is not None else None,
                    "alive_ranks": report.alive_ranks if report is not None else None,
                    "report_age_s": (
                        now - report.ts if report is not None else None
                    ),
                    "report_source": report.source if report is not None else None,
                    "local_delta_patches": round(delta, 1),
                    "leases": 0,
                }
            return snapshot

    # ------------------------------------------------------------------ #
    # Probes, fast GET /load fallback, ZMQ SUB, and K8s discovery loops  #
    # ------------------------------------------------------------------ #
    def _ingest_load_body(
        self, url: str, body: Any, probe_started: float, *, source: str
    ) -> bool:
        if not isinstance(body, dict):
            return False
        inflight = _nonneg_int(body.get("inflight_patches"))
        if inflight is None:
            return False
        self.record_reported_load(
            url,
            inflight,
            probe_started,
            min_rank_inflight_patches=_nonneg_int(
                body.get("min_rank_inflight_patches")
            ),
            pending_requests=_nonneg_int(body.get("pending_requests")),
            dp_size=_positive_int(body.get("dp_size")),
            alive_ranks=_nonneg_int(body.get("alive_ranks")),
            source=source,
            load_pub_port=_positive_int(body.get("load_pub_port")),
            load_pub_topic=(
                body.get("load_pub_topic")
                if isinstance(body.get("load_pub_topic"), str)
                else None
            ),
        )
        return True

    def _wake_health_check_on_503(self, url: str) -> None:
        with self._lock:
            self._ensure_router_state_locked()
            if url in self._load_503_woken:
                return
            self._load_503_woken.add(url)
        ev = getattr(self, "_health_wake", None)
        ev_loop = getattr(self, "_health_wake_loop", None)
        if ev is not None and ev_loop is not None and not ev_loop.is_closed():
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is ev_loop:
                ev.set()
            else:
                with contextlib.suppress(RuntimeError):
                    ev_loop.call_soon_threadsafe(ev.set)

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
        with self._lock:
            self._ensure_router_state_locked()
            self._load_503_woken.discard(url)
        self._ingest_load_body(url, body, probe_started, source="health")
        return True

    async def _poll_one_load(self, session: aiohttp.ClientSession, url: str) -> None:
        probe_started = time.monotonic()
        try:
            async with session.get(f"{url}/load") as resp:
                if resp.status == 200:
                    body = await resp.json(content_type=None)
                    self._ingest_load_body(url, body, probe_started, source="load")
                    with self._lock:
                        self._ensure_router_state_locked()
                        self._load_503_woken.discard(url)
                elif resp.status == 503:
                    body = None
                    try:
                        body = await resp.json(content_type=None)
                    except Exception:
                        body = None
                    ingested = self._ingest_load_body(
                        url, body, probe_started, source="load"
                    )
                    alive = (
                        _nonneg_int(body.get("alive_ranks"))
                        if isinstance(body, dict)
                        else None
                    )
                    if not ingested or alive == 0:
                        self.record_request_failure(url)
                    self._wake_health_check_on_503(url)
                elif resp.status in (404, 405, 501):
                    with self._lock:
                        self._ensure_router_state_locked()
                        self._load_endpoint_unsupported.add(url)
                        self._load_endpoint_unsupported_until[url] = (
                            time.monotonic() + 60.0
                        )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("Fast /load poll failed for %s", url, exc_info=True)

    async def _load_poll_loop(self) -> None:
        poll_timeout = aiohttp.ClientTimeout(
            total=min(2.0, max(0.3, self._health_check_timeout))
        )
        interval = self._effective_load_poll_interval()
        if interval <= 0:
            return
        await asyncio.sleep(random.uniform(0.0, min(0.1, interval)))
        async with aiohttp.ClientSession(timeout=poll_timeout) as session:
            while True:
                try:
                    interval = self._effective_load_poll_interval()
                    if interval <= 0:
                        return
                    now = time.monotonic()
                    zmq_fresh_window = max(1.0, _LOAD_ZMQ_STALE_FACTOR * interval)
                    with self._lock:
                        self._ensure_router_state_locked()
                        targets = []
                        for url in self._urls:
                            unsupported_until = self._load_endpoint_unsupported_until.get(url)
                            if unsupported_until is not None:
                                if now < unsupported_until:
                                    continue
                                self._load_endpoint_unsupported_until.pop(url, None)
                                self._load_endpoint_unsupported.discard(url)
                            elif url in self._load_endpoint_unsupported:
                                continue
                            rep = self._reported_load.get(url)
                            # When ZMQ load PUB pushed recently, skip redundant HTTP GET /load.
                            if (
                                rep is not None
                                and rep.source == "zmq"
                                and (now - rep.ts) <= zmq_fresh_window
                            ):
                                continue
                            targets.append(url)
                    if targets:
                        await asyncio.gather(
                            *(self._poll_one_load(session, u) for u in targets),
                            return_exceptions=True,
                        )
                    await asyncio.sleep(interval)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.debug("Encoder router /load poll error", exc_info=True)
                    await asyncio.sleep(interval)

    async def _run_load_subscriber(
        self, url: str, tcp_endpoint: str, topic: bytes
    ) -> None:
        ctx = zmq.asyncio.Context.instance()
        backoff = 0.1
        while True:
            sock = ctx.socket(zmq.SUB)
            try:
                sock.setsockopt(zmq.LINGER, 0)
                sock.setsockopt(zmq.RCVHWM, 32)
                if "[" in tcp_endpoint and hasattr(zmq, "IPV6"):
                    with contextlib.suppress(Exception):
                        sock.setsockopt(zmq.IPV6, 1)
                sock.setsockopt(zmq.SUBSCRIBE, topic)
                sock.connect(tcp_endpoint)
                backoff = 0.1
                while True:
                    frames = await asyncio.wait_for(
                        sock.recv_multipart(), timeout=5.0
                    )
                    if len(frames) < 3:
                        continue
                    try:
                        payload = json.loads(frames[2])
                    except Exception:
                        continue
                    if not isinstance(payload, dict):
                        continue
                    epoch = payload.get("epoch")
                    seq = payload.get("seq")
                    if isinstance(seq, int) and not isinstance(seq, bool):
                        with self._lock:
                            self._ensure_router_state_locked()
                            prev_cursor = self._zmq_last_cursor.get(url)
                            if (
                                prev_cursor is not None
                                and prev_cursor[0] == epoch
                                and seq <= prev_cursor[1]
                            ):
                                continue
                            self._zmq_last_cursor[url] = (
                                epoch if isinstance(epoch, str) else None,
                                seq,
                            )
                    self._ingest_load_body(
                        url, payload, time.monotonic(), source="zmq"
                    )
            except asyncio.CancelledError:
                raise
            except asyncio.TimeoutError:
                logger.debug(
                    "Load ZMQ SUB timeout for %s (%s); reconnecting in %.2fs",
                    url,
                    tcp_endpoint,
                    backoff,
                )
                await asyncio.sleep(backoff)
                backoff = min(2.0, backoff * 2.0)
            except Exception:
                logger.debug(
                    "Load ZMQ SUB error for %s (%s); retrying in %.2fs",
                    url,
                    tcp_endpoint,
                    backoff,
                    exc_info=True,
                )
                await asyncio.sleep(backoff)
                backoff = min(2.0, backoff * 2.0)
            finally:
                with contextlib.suppress(Exception):
                    sock.close(linger=0)

    async def _load_sub_manager_loop(self) -> None:
        self._load_sub_loop = asyncio.get_running_loop()
        self._load_sub_wake = asyncio.Event()
        active: Dict[str, Tuple[Tuple[str, bytes], asyncio.Task]] = {}
        try:
            while True:
                with self._lock:
                    self._ensure_router_state_locked()
                    live_urls = set(self._urls)
                    desired = {
                        url: info
                        for url, info in self._load_pub_info.items()
                        if url in live_urls
                    }
                for url in list(active):
                    info, task = active[url]
                    if desired.get(url) != info or task.done():
                        task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await task
                        active.pop(url, None)
                for url, info in desired.items():
                    if url not in active:
                        tcp_ep, topic = info
                        task = asyncio.create_task(
                            self._run_load_subscriber(url, tcp_ep, topic)
                        )
                        active[url] = (info, task)
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self._load_sub_wake.wait(), timeout=2.0)
                self._load_sub_wake.clear()
        finally:
            for _info, task in active.values():
                task.cancel()
            for _info, task in active.values():
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    def _resolve_k8s_client_config(
        self,
    ) -> Optional[Tuple[str, str, Optional[ssl.SSLContext], str]]:
        api_server = self._k8s_api_server
        token = self._k8s_token
        ca_cert = self._k8s_ca_cert
        namespace = self._service_discovery_namespace

        if api_server is None:
            host = os.environ.get("KUBERNETES_SERVICE_HOST")
            port = os.environ.get("KUBERNETES_SERVICE_PORT", "443")
            if host:
                fmt_host = f"[{host}]" if ":" in host and not host.startswith("[") else host
                api_server = f"https://{fmt_host}:{port}"
        if not api_server:
            return None

        if token is None:
            token_path = os.path.join(_DEFAULT_K8S_SA_DIR, "token")
            if os.path.isfile(token_path):
                with open(token_path, "r", encoding="utf-8") as f:
                    token = f.read().strip()

        if namespace is None:
            ns_path = os.path.join(_DEFAULT_K8S_SA_DIR, "namespace")
            if os.path.isfile(ns_path):
                with open(ns_path, "r", encoding="utf-8") as f:
                    namespace = f.read().strip()
            else:
                namespace = ""

        ssl_ctx: Optional[ssl.SSLContext] = None
        if api_server.startswith("https://"):
            if ca_cert is None:
                default_ca = os.path.join(_DEFAULT_K8S_SA_DIR, "ca.crt")
                if os.path.isfile(default_ca):
                    ca_cert = default_ca
            ssl_ctx = (
                ssl.create_default_context(cafile=ca_cert)
                if ca_cert
                else ssl.create_default_context()
            )
        return api_server, token or "", ssl_ctx, namespace

    async def _k8s_discovery_loop(self) -> None:
        healthy_watch_s = 10.0
        max_backoff_s = 5.0
        backoff = 0.5
        relist_backoff = 0.5
        eof_backoff = 0.5
        while True:
            cfg = self._resolve_k8s_client_config()
            if cfg is None:
                logger.warning(
                    "K8s service discovery enabled but no KUBERNETES_SERVICE_HOST "
                    "or k8s_api_server available; retrying in %.1fs",
                    backoff,
                )
                await asyncio.sleep(backoff)
                backoff = min(max_backoff_s, backoff * 2.0)
                continue

            api_server, token, ssl_ctx, namespace = cfg
            base_path = (
                f"/apis/discovery.k8s.io/v1/namespaces/{namespace}/endpointslices"
                if namespace
                else "/apis/discovery.k8s.io/v1/endpointslices"
            )
            headers = {"Accept": "application/json"}
            if token:
                headers["Authorization"] = f"Bearer {token}"
            base_params: Dict[str, str] = {}
            if self._encoder_selector:
                base_params["labelSelector"] = self._encoder_selector

            connector = aiohttp.TCPConnector(ssl=ssl_ctx) if ssl_ctx is not None else None
            watch_timeout = aiohttp.ClientTimeout(total=320.0, sock_read=310.0)
            watch_started: Optional[float] = None
            try:
                async with aiohttp.ClientSession(
                    connector=connector, headers=headers
                ) as session:
                    async with session.get(
                        f"{api_server}{base_path}",
                        params=base_params,
                        timeout=aiohttp.ClientTimeout(total=15.0),
                    ) as resp:
                        if resp.status != 200:
                            body_text = await resp.text()
                            raise RuntimeError(
                                f"K8s LIST {base_path} returned {resp.status}: {body_text[:200]}"
                            )
                        listing = await resp.json(content_type=None)
                    self.reconcile_endpointslices(listing.get("items") or [])
                    rv = str((listing.get("metadata") or {}).get("resourceVersion") or "")

                    while True:
                        watch_params = {
                            **base_params,
                            "watch": "1",
                            "allowWatchBookmarks": "true",
                            "timeoutSeconds": "295",
                        }
                        if rv:
                            watch_params["resourceVersion"] = rv
                        watch_started = time.monotonic()
                        async with session.get(
                            f"{api_server}{base_path}",
                            params=watch_params,
                            timeout=watch_timeout,
                        ) as wresp:
                            if wresp.status == 410:
                                raise _K8sRelistRequired("HTTP 410")
                            if wresp.status != 200:
                                raise RuntimeError(
                                    f"K8s WATCH returned HTTP {wresp.status}"
                                )
                            buf = b""
                            async for chunk in wresp.content.iter_chunked(65536):
                                buf += chunk
                                while b"\n" in buf:
                                    raw_line, buf = buf.split(b"\n", 1)
                                    line = raw_line.strip()
                                    if not line:
                                        continue
                                    try:
                                        ev = json.loads(line)
                                    except Exception:
                                        continue
                                    etype = str(ev.get("type") or "").upper()
                                    obj = ev.get("object")
                                    if etype == "ERROR":
                                        code = obj.get("code") if isinstance(obj, dict) else None
                                        if code == 410:
                                            raise _K8sRelistRequired("410 Expired")
                                        raise RuntimeError(f"K8s WATCH error: {obj}")
                                    if isinstance(obj, dict):
                                        obj_rv = (obj.get("metadata") or {}).get("resourceVersion")
                                        if obj_rv:
                                            rv = str(obj_rv)
                                        if etype in ("ADDED", "MODIFIED", "DELETED"):
                                            self.apply_k8s_watch_event(etype, obj)
                        watch_elapsed = time.monotonic() - watch_started
                        if watch_elapsed >= healthy_watch_s:
                            backoff = 0.5
                            relist_backoff = 0.5
                            eof_backoff = 0.5
                            await asyncio.sleep(random.uniform(0.0, 0.05))
                        else:
                            delay = eof_backoff * random.uniform(0.8, 1.2)
                            logger.debug(
                                "K8s EndpointSlice watch stream ended rapidly (%.2fs); "
                                "reconnecting in %.2fs",
                                watch_elapsed,
                                delay,
                            )
                            await asyncio.sleep(delay)
                            eof_backoff = min(max_backoff_s, eof_backoff * 2.0)
            except _K8sRelistRequired as exc:
                if (
                    watch_started is not None
                    and (time.monotonic() - watch_started) >= healthy_watch_s
                ):
                    backoff = 0.5
                    relist_backoff = 0.5
                    eof_backoff = 0.5
                delay = relist_backoff * random.uniform(0.8, 1.2)
                logger.info(
                    "K8s EndpointSlice watch expired (%s); relisting in %.2fs",
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)
                relist_backoff = min(max_backoff_s, relist_backoff * 2.0)
                continue
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if (
                    watch_started is not None
                    and (time.monotonic() - watch_started) >= healthy_watch_s
                ):
                    backoff = 0.5
                    relist_backoff = 0.5
                    eof_backoff = 0.5
                delay = backoff * random.uniform(0.8, 1.2)
                logger.warning(
                    "K8s EndpointSlice watcher error (%s); retrying in %.2fs",
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)
                backoff = min(max_backoff_s, backoff * 2.0)

    def _background_coroutines(self) -> list:
        coros = list(super()._background_coroutines())
        if self._effective_load_poll_interval() > 0:
            coros.append(self._load_poll_loop())
        coros.append(self._load_sub_manager_loop())
        if getattr(self, "_service_discovery", False):
            coros.append(self._k8s_discovery_loop())
        return coros

    # ------------------------------------------------------------------ #
    # HTTP routes                                                        #
    # ------------------------------------------------------------------ #
    def _install_routes(self, app: FastAPI) -> None:
        @app.get("/healthz")
        async def _healthz():
            return ORJSONResponse({"status": "ok"})

        @app.get("/readyz")
        async def _readyz():
            healthy_count = len(self.list_urls())
            if self.is_ready():
                return ORJSONResponse(
                    {"status": "ready", "healthy_count": healthy_count}
                )
            return ORJSONResponse(
                {"status": "not_ready", "healthy_count": healthy_count},
                status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            )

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
            if outcome.encoder_url is None:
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
            return ORJSONResponse(
                {
                    "encoder_url": outcome.encoder_url,
                    "policy": outcome.policy,
                }
            )

        @app.post("/report_outcome")
        async def _report_outcome(data: dict):
            encoder_url = data.get("encoder_url") if isinstance(data, dict) else None
            outcome = data.get("outcome") if isinstance(data, dict) else None
            if (
                not isinstance(encoder_url, str)
                or not encoder_url
                or outcome not in ("success", "failure")
            ):
                return ORJSONResponse(
                    {
                        "error": "invalid_request",
                        "message": "expected encoder_url: str and outcome in ('success', 'failure')",
                    },
                    status_code=HTTPStatus.BAD_REQUEST,
                )
            recorded = self.report_outcome(encoder_url, outcome)
            return ORJSONResponse({"recorded": recorded})

        @app.post("/release")
        async def _release(data: dict):
            """Stateless compatibility shim for older clients calling /release."""
            encoder_url = (
                (data.get("encoder_url") or data.get("url"))
                if isinstance(data, dict)
                else None
            )
            outcome = data.get("outcome") if isinstance(data, dict) else None
            lease_id = data.get("lease_id") if isinstance(data, dict) else None
            req_id = data.get("req_id") if isinstance(data, dict) else None
            if (
                not (isinstance(encoder_url, str) and encoder_url)
                and not (isinstance(lease_id, str) and lease_id)
                and not (isinstance(req_id, str) and req_id)
            ):
                return ORJSONResponse(
                    {
                        "error": "invalid_request",
                        "message": "missing encoder_url, lease_id, or req_id",
                    },
                    status_code=HTTPStatus.BAD_REQUEST,
                )
            recorded = False
            if isinstance(encoder_url, str) and encoder_url and isinstance(outcome, str):
                recorded = self.report_outcome(encoder_url, outcome)
            return ORJSONResponse(
                {"released": False, "recorded": recorded, "stateless": True}
            )

        @app.get("/encoder_loads")
        async def _encoder_loads():
            encs = self.load_snapshot()
            return ORJSONResponse(
                {
                    "encoders": encs,
                    "max_inflight_patches": self._effective_max_inflight_patches(),
                    "policy": self._effective_policy(),
                    "healthy_count": len(encs),
                }
            )


class _K8sRelistRequired(Exception):
    pass


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Stateless control-plane router for EPD encoders."
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8997)
    parser.add_argument(
        "--encoder-urls",
        nargs="*",
        default=[],
        help="Static encoder URLs; can be combined with service discovery or /register_encoder_url.",
    )
    parser.add_argument(
        "--service-discovery",
        action="store_true",
        help="Discover encoder pods by watching Kubernetes EndpointSlices.",
    )
    parser.add_argument(
        "--service-discovery-namespace",
        default=None,
        help="Kubernetes namespace for EndpointSlice watch (defaults to pod SA namespace).",
    )
    parser.add_argument(
        "--encoder-selector",
        nargs="*",
        default=[],
        help="Kubernetes EndpointSlice label selector (e.g. app=k3p1 pd_role=encoder).",
    )
    parser.add_argument(
        "--encoder-default-port",
        type=int,
        default=30000,
        help="Fallback encoder HTTP port when EndpointSlice omits ports (default 30000).",
    )
    parser.add_argument(
        "--policy",
        choices=["p2c", "min_load"],
        default=None,
        help="Selection policy (default SGLANG_ENCODER_ROUTER_POLICY = p2c).",
    )
    parser.add_argument(
        "--min-load-choices",
        type=int,
        default=None,
        help="Power-of-K choices sample size (default SGLANG_ENCODER_ROUTER_POLICY_CHOICES = 2).",
    )
    parser.add_argument(
        "--health-check-interval",
        type=float,
        default=None,
        help="Seconds between /health functionality probes "
        "(default SGLANG_ENCODER_ROUTER_HEALTH_CHECK_INTERVAL).",
    )
    parser.add_argument(
        "--load-poll-interval",
        type=float,
        default=None,
        help="Seconds between lightweight GET /load polls when ZMQ load stream is absent "
        "(default SGLANG_ENCODER_ROUTER_LOAD_POLL_INTERVAL_S).",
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
        policy=args.policy,
        policy_choices=args.min_load_choices,
        load_poll_interval=args.load_poll_interval,
        service_discovery=args.service_discovery,
        service_discovery_namespace=args.service_discovery_namespace,
        encoder_selector=_normalize_selector(args.encoder_selector),
        encoder_default_port=args.encoder_default_port,
    )

    def _stop(*_):
        router.close()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    while router.thread.is_alive():
        router.thread.join(timeout=1.0)


if __name__ == "__main__":
    main()
