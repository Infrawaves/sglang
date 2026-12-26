"""Stateless multi-replica encoder router, E /load & ZMQ load sync, K8s
EndpointSlice discovery, P2C + overflow shedding, and P-side fallback tests.
"""

from __future__ import annotations

import asyncio
import json
import math
import pickle
import random
import threading
import time
from unittest.mock import AsyncMock, patch

import aiohttp
import aiohttp.web
import pytest
import requests
import torch
import zmq
import zmq.asyncio

from sglang.srt.disaggregation.encoder import http_server
from sglang.srt.disaggregation.encoder import runtime as encoder_runtime
from sglang.srt.disaggregation.encoder.receiver import (
    EmbeddingData,
    EncodeItemSpec,
    EncoderOverloadedError,
    MMReceiverHTTP,
)
from sglang.srt.disaggregation.encoder.router import EncoderRouter, _normalize_selector
from sglang.srt.disaggregation.encoder.runtime import DPDispatcher
from sglang.srt.disaggregation.encoder.wire import unpack_encode_bin
from sglang.srt.environ import envs
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_context
from sglang.srt.utils.network import get_free_port
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

E1 = "http://e1:8000"
E2 = "http://e2:8000"
E3 = "http://e3:8000"
E4 = "http://e4:8000"


def _make_stateless_router(
    urls: list[str],
    interval: float = 2.0,
    *,
    policy: str = "p2c",
    policy_choices: int = 2,
    local_delta_tau_s: float = 0.35,
) -> EncoderRouter:
    """EncoderRouter state without its uvicorn thread."""
    router = object.__new__(EncoderRouter)
    router._urls = list(urls)
    router._static_urls = set(urls)
    router._lock = threading.Lock()
    router._health_check_interval = interval
    router._health_check_timeout = 2.0
    router._evicted_ttl = 600.0
    router._health_fail_threshold = 3
    router._health_fail_counts = {}
    router._evicted_urls = {}
    router._req_fail_timestamps = {}
    router._reported_load = {}
    router._local_dispatches = {}
    router._load_pub_info = {}
    router._load_endpoint_unsupported = set()
    router._zmq_last_cursor = {}
    router._manual_urls = set()
    router._k8s_per_slice = {}
    router._k8s_urls = {}
    router._service_discovery = False
    router._service_discovery_synced = True
    router._encoder_default_port = 30000
    router._max_inflight_patches = None
    router._policy_override = policy
    router._policy_choices_override = policy_choices
    router._load_poll_interval_override = 0.25
    router._local_delta_tau_override = local_delta_tau_s
    router._report_stale_s = max(3.0 * interval, 5.0)
    router._load_sub_wake = None
    return router


def _start_router(urls: list[str], **kwargs) -> tuple[EncoderRouter, str]:
    """Real EncoderRouter on a free port."""
    port = get_free_port()
    kwargs.setdefault("health_check_interval", 0)
    kwargs.setdefault("load_poll_interval", 0)
    router = EncoderRouter("127.0.0.1", port, urls=list(urls), **kwargs)
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            if requests.get(f"{url}/healthz", timeout=0.5).status_code == 200:
                return router, url
        except Exception:
            time.sleep(0.05)
    router.close()
    raise RuntimeError("encoder router did not start")


def _make_bare_receiver(urls: list[str], router_url: str | None) -> MMReceiverHTTP:
    r = MMReceiverHTTP.__new__(MMReceiverHTTP)
    r.host = "127.0.0.1"
    r.encode_urls = urls
    r.bootstrap_server = None
    r.recv_timeout = 10.0
    r._active_parts = {}
    r._tokenizer_recv_socket = None
    r._tokenizer_recv_port = None
    r._tokenizer_recv_task = None
    r._http_session = None
    r._dropped_stale_embeddings = 0
    r.router_url = router_url
    r._router_failures = 0
    r._router_open_until = 0.0
    r._router_breaker_open = False
    r._router_probe_inflight = False
    return r


def _make_mock_e_server(behavior, *, load_state: dict | None = None):
    """aiohttp encoder answering /encode_bin, /health, /load and pushing ZMQ."""
    encode_ids: list[str] = []
    state = load_state if load_state is not None else {"inflight_patches": 1234, "pending_requests": 3}

    async def handle_encode_bin(request: aiohttp.web.Request):
        req = unpack_encode_bin(await request.read())
        encode_ids.append(req["req_id"])
        action = await behavior(req)
        if action["status"] != 200:
            return aiohttp.web.json_response(
                {"status": "error", "message": "err"}, status=action["status"]
            )
        emb: torch.Tensor = action["embedding"]
        meta = EmbeddingData(
            req_id=req["req_id"],
            num_parts=1,
            part_idx=0,
            grid_dim=torch.tensor([[1, 2, 2]], dtype=torch.int64),
            modality=Modality.IMAGE,
            embedding=emb,
        )
        push = zmq.asyncio.Context.instance().socket(zmq.PUSH)
        push.setsockopt(zmq.LINGER, 1000)
        try:
            push.connect(f"tcp://{req['prefill_host']}:{req['embedding_port']}")
            await push.send_multipart(
                [pickle.dumps(meta.copy_without_embedding()), emb.contiguous().numpy()]
            )
        finally:
            push.close(linger=1000)
        return aiohttp.web.json_response({"status": "ok"})

    async def handle_release(_request: aiohttp.web.Request):
        return aiohttp.web.json_response({"status": "ok"})

    async def handle_load(_request: aiohttp.web.Request):
        return aiohttp.web.json_response(
            {
                "inflight_patches": int(state.get("inflight_patches", 0)),
                "min_rank_inflight_patches": int(
                    state.get("min_rank_inflight_patches", state.get("inflight_patches", 0))
                ),
                "pending_requests": int(state.get("pending_requests", 0)),
                "dp_size": int(state.get("dp_size", 8)),
                "alive_ranks": int(state.get("alive_ranks", 8)),
            }
        )

    app = aiohttp.web.Application()
    app.router.add_post("/encode_bin", handle_encode_bin)
    app.router.add_post("/release", handle_release)
    app.router.add_get("/health", handle_load)
    app.router.add_get("/load", handle_load)
    return app, encode_ids


async def _serve(app) -> tuple[aiohttp.web.AppRunner, str]:
    runner = aiohttp.web.AppRunner(app)
    await runner.setup()
    site = aiohttp.web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"


def _spec(patch_count: int = 4) -> EncodeItemSpec:
    return EncodeItemSpec(
        item_index=0,
        modality=Modality.IMAGE,
        payload=b"img-bytes",
        expected_grid_thw=(1, 2, 2),
        patch_count=patch_count,
    )


# ---------------------------------------------------------------------------
# 1. Stateless P2C load selection, decayed local delta, and report calibration
# ---------------------------------------------------------------------------


def test_router_stateless_decayed_delta_calibration_and_exclude_urls():
    router = _make_stateless_router([E1, E2], local_delta_tau_s=0.5)
    with patch(
        "sglang.srt.disaggregation.encoder.router.random.choice",
        side_effect=lambda seq: seq[0],
    ):
        big_url, healthy = router.allocate("r:0#a0", 90000, now=10.0)
        assert healthy == 2 and big_url == E1
        # Optimistic delta keeps subsequent bursts away from E1 onto E2.
        small1_url, _ = router.allocate("r:1#a0", 1000, now=10.0)
        small2_url, _ = router.allocate("r:2#a0", 1000, now=10.0)
        assert small1_url == E2 and small2_url == E2
        assert router.load_snapshot(now=10.0)[E1]["load_patches"] == 90000
        assert router.load_snapshot(now=10.0)[E2]["load_patches"] == 2000

        # exclude_urls steers the retry away from the encoder that failed.
        retry_url, _ = router.allocate(
            "r:2#a1", 1000, exclude_urls=[E2 + "/"], now=10.0
        )
        assert retry_url == E1
        none_url, healthy = router.allocate(
            "r:3#a0", 1, exclude_urls=[E1, E2], now=10.0
        )
        assert none_url is None and healthy == 2

    # Exponential decay naturally drains local optimistic delta without /release!
    decayed_e1 = router.load_snapshot(now=10.5)[E1]["load_patches"]
    expected_e1 = round(91000 * math.exp(-0.5 / 0.5))
    assert abs(decayed_e1 - expected_e1) <= 2
    assert router.load_snapshot(now=13.5)[E1]["load_patches"] == 0
    assert router.load_snapshot(now=13.5)[E2]["load_patches"] == 0

    # Calibration: E reports 500 at t=110. Pre-probe local dispatches are pruned;
    # post-probe local dispatches sit on top until the next engine report.
    with patch(
        "sglang.srt.disaggregation.encoder.router.random.choice",
        side_effect=lambda seq: seq[0],
    ):
        before_url, _ = router.allocate("before:0#a0", 7000, now=109.9)
        assert before_url == E1
        router.record_reported_load(E1, 500, probe_started=110.0, source="load")
        router.record_reported_load(E2, 900, probe_started=110.0, source="load")
        assert E1 not in router._local_dispatches
        after_url, _ = router.allocate("after:0#a0", 300, now=110.0)
        assert after_url == E1
        snap = router.load_snapshot(now=110.0)[E1]
        assert snap["load_patches"] == 800
        assert snap["report_source"] == "load"
        # After _report_stale_s, stale reported load is preserved while local delta decays to 0.
        assert router.load_snapshot(now=130.0)[E1]["load_patches"] == 500

    async def probe():
        app, _ = _make_mock_e_server(None)
        runner, url = await _serve(app)
        try:
            async with aiohttp.ClientSession() as session:
                assert await router._probe(session, url) is True
                await router._poll_one_load(session, url)
        finally:
            await runner.cleanup()
        return url

    url = asyncio.run(probe())
    assert router._reported_load[url].inflight_patches == 1234
    assert router._reported_load[url].source == "load"


    # P2C (choices=2) across 4 uneven encoders prevents global argmin herd:
    # non-minimum admitted encoders (E2/E3) still receive draws rather than
    # 100% converging on E1.
    p2c_router = _make_stateless_router(
        [E1, E2, E3, E4], policy="p2c", policy_choices=2, local_delta_tau_s=0.0
    )
    for i, url_i in enumerate((E1, E2, E3, E4), start=1):
        p2c_router.record_reported_load(url_i, i * 100, probe_started=50.0, source="load")
    picks = {
        p2c_router.allocate(f"p2c-{k}#a0", 10, now=50.1)[0] for k in range(40)
    }
    assert E1 in picks and len(picks) >= 2 and E4 not in picks
    assert _normalize_selector(["app=k3p1", "pd_role=encoder,role=e"]) == "app=k3p1,pd_role=encoder,role=e"


# ---------------------------------------------------------------------------
# 2. Stateless /report_outcome circuit breaker + /release compat shim
# ---------------------------------------------------------------------------


def test_router_stateless_report_outcome_breaker_and_release_compat():
    router = _make_stateless_router([E1, E2], interval=2.0)
    with (
        envs.SGLANG_ENCODER_FAIL_EVICT_THRESHOLD.override(2),
        envs.SGLANG_ENCODER_FAIL_EVICT_WINDOW_S.override(30.0),
    ):
        # Single failure does not evict yet; success clears the window.
        assert router.report_outcome(E1 + "/", "failure", now=100.0) is True
        assert E1 in router.list_urls()
        assert router.report_outcome(E1, "success", now=101.0) is True
        assert router._req_fail_timestamps.get(E1) is None

        # Two failures within window evict E1 without needing any lease_id.
        assert router.report_outcome(E1, "failure", now=102.0) is True
        assert E1 in router.list_urls()
        assert router.report_outcome(E1, "failure", now=103.0) is True
        assert E1 not in router.list_urls()
        assert E1 in router._evicted_urls

    # HTTP route validation for /report_outcome and /release shim.
    live_router, rurl = _start_router([E1, E2])
    try:
        bad = requests.post(
            f"{rurl}/report_outcome",
            json={"encoder_url": E1, "outcome": "unknown"},
            timeout=2.0,
        )
        assert bad.status_code == 400
        ok = requests.post(
            f"{rurl}/report_outcome",
            json={"encoder_url": E1, "outcome": "failure"},
            timeout=2.0,
        )
        assert ok.status_code == 200 and ok.json() == {"recorded": True}
        compat = requests.post(
            f"{rurl}/release",
            json={"encoder_url": E1, "outcome": "success"},
            timeout=2.0,
        )
        assert compat.status_code == 200
        assert compat.json() == {"released": False, "recorded": True, "stateless": True}
    finally:
        live_router.close()


# ---------------------------------------------------------------------------
# 3. 3-replica stateless active-active ClusterIP routing + P2C anti-herd
# ---------------------------------------------------------------------------


def test_three_stateless_router_replicas_balance_burst_via_p2c():
    """Three completely independent EncoderRouter replicas (no shared state, no HA)
    serving concurrent P requests randomly distributed like K8s ClusterIP:
    * Fast GET /load + P2C keeps all 4 E nodes balanced under mixed bursts.
    * Post-drain load_patches returns to 0 on all 3 replicas without /release.
    * Failover report_outcome works even when sent to a different router replica."""

    async def run():
        emb_ok = torch.full((4, 8), 2.0, dtype=torch.float32)
        e_states = [
            {"inflight_patches": 0, "min_rank_inflight_patches": 0, "pending_requests": 0, "dp_size": 8, "alive_ranks": 8}
            for _ in range(4)
        ]
        patch_totals = [0, 0, 0, 0]
        runners = []
        e_urls = []

        for idx in range(4):
            state = e_states[idx]

            async def _make_behavior(i=idx, st=state):
                async def _behavior(req):
                    if "fail-e0" in req["req_id"] and i == 0:
                        return {"status": 503}
                    # Simulate non-zero GPU work so GET /load reflects live E backlog
                    # across all 3 stateless router replicas simultaneously.
                    pc = int(req.get("patch_count") or 4)
                    st["inflight_patches"] += pc
                    st["min_rank_inflight_patches"] = st["inflight_patches"] // 8
                    st["pending_requests"] += 1
                    patch_totals[i] += pc
                    try:
                        await asyncio.sleep(0.03)
                    finally:
                        st["inflight_patches"] = max(0, st["inflight_patches"] - pc)
                        st["min_rank_inflight_patches"] = st["inflight_patches"] // 8
                        st["pending_requests"] = max(0, st["pending_requests"] - 1)
                    return {"status": 200, "embedding": emb_ok}

                return _behavior

            app, _ = _make_mock_e_server(await _make_behavior(), load_state=state)
            runner, u = await _serve(app)
            runners.append(runner)
            e_urls.append(u)

        routers = []
        router_urls = []
        for _ in range(3):
            r, ru = _start_router(
                e_urls,
                health_check_interval=0.5,
                load_poll_interval=0.05,
                policy="p2c",
                policy_choices=2,
            )
            routers.append(r)
            router_urls.append(ru)

        receivers = [_make_bare_receiver([], router_urls[i % 3]) for i in range(6)]
        # Make each receiver hit a random router replica for every single call,
        # directly proving allocate on R_i and /report_outcome on R_j requires zero affinity.
        for rec in receivers:
            def _wrap_pick(r=rec):
                orig_alloc = r._router_allocate
                orig_outcome = r._fire_and_forget_router_outcome

                async def _rand_alloc(*args, **kwargs):
                    r.router_url = random.choice(router_urls)
                    return await orig_alloc(*args, **kwargs)

                def _rand_outcome(encoder_url, outcome):
                    r.router_url = random.choice(router_urls)
                    return orig_outcome(encoder_url, outcome)

                r._router_allocate = _rand_alloc
                r._fire_and_forget_router_outcome = _rand_outcome

            _wrap_pick()

        try:
            # Wait briefly so all 3 replicas run at least one /health & /load cycle.
            await asyncio.sleep(0.15)
            # Send 24 concurrent mixed heavy (40k patches) and light (2k patches) items.
            tasks = []
            for idx in range(24):
                patches = 40000 if idx % 3 == 0 else 2000
                tasks.append(
                    asyncio.create_task(
                        receivers[idx % len(receivers)].encode_and_recv_items(
                            f"burst-{idx}", [_spec(patches)]
                        )
                    )
                )
            results = await asyncio.gather(*tasks)
            assert all(torch.equal(res[0].embedding, emb_ok) for res in results)

            # All 4 encoders must share the mixed workload cleanly (none idle, none monopolized).
            assert sum(patch_totals) == 8 * 40000 + 16 * 2000
            assert all(p > 0 for p in patch_totals), f"uneven P2C spread: {patch_totals}"
            mean_p = sum(patch_totals) / 4.0
            assert max(patch_totals) <= 2.2 * mean_p, f"herd detected: {patch_totals}"

            # Failover test across stateless replicas: E0 returns 503 -> retry skips E0
            # -> outcome recorded on a different random replica cleanly.
            fail_r = receivers[0]
            [fail_res] = await fail_r.encode_and_recv_items("fail-e0", [_spec(500)])
            assert torch.equal(fail_res.embedding, emb_ok)

            # After brief drain, all 3 stateless routers report 0 load_patches & 0 leases.
            await asyncio.sleep(0.45)
            for ru in router_urls:
                async with aiohttp.ClientSession() as sess:
                    async with sess.get(f"{ru}/encoder_loads") as resp:
                        assert resp.status == 200
                        body = await resp.json(content_type=None)
                assert body["healthy_count"] == 4
                for info in body["encoders"].values():
                    assert info["load_patches"] == 0
                    assert info["reported_inflight_patches"] == 0
                    assert info["leases"] == 0
        finally:
            for rec in receivers:
                await rec.close_tokenizer_receiver()
            for r in routers:
                r.close()
            for runner in runners:
                await runner.cleanup()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 4. E ZMQ PUB + GET /load -> Router real-time ZMQ SUB gauge synchronization
# ---------------------------------------------------------------------------


def test_encoder_zmq_load_publisher_syncs_router_live():
    async def _wait_for_result(_socket):
        # This test completes the dispatch future itself, without a worker.
        await asyncio.Future()

    async def run():
        http_server.reset_health_cache()
        dispatcher = _make_dispatcher(dp_size=2)
        router = None
        server = None
        thread = None
        try:
            with (
                get_context().override_server_args(host="127.0.0.1"),
                envs.SGLANG_ENCODER_LOAD_PUB_PORT.override(0),
                patch.object(encoder_runtime, "async_sock_recv", _wait_for_result),
                patch.object(encoder_runtime, "async_sock_send", AsyncMock()),
                patch.object(http_server, "dp_dispatcher", dispatcher),
            ):
                import uvicorn

                port = get_free_port()
                cfg = uvicorn.Config(
                    http_server.app, host="127.0.0.1", port=port, log_level="warning"
                )
                server = uvicorn.Server(cfg)
                thread = threading.Thread(target=server.run, daemon=True)
                thread.start()

                e_url = f"http://127.0.0.1:{port}"
                deadline = time.monotonic() + 5.0
                load_body = None
                while time.monotonic() < deadline:
                    try:
                        r = requests.get(f"{e_url}/load", timeout=0.5)
                        if r.status_code == 200:
                            load_body = r.json()
                            break
                    except Exception:
                        time.sleep(0.05)
                assert load_body is not None
                assert isinstance(load_body.get("load_pub_port"), int)

                # Start Router with HTTP load_poll_interval=0.1s; once /load discovers
                # load_pub_port, ZMQ SUB streams dispatch & release updates live.
                router, router_url = _start_router(
                    [e_url], health_check_interval=0, load_poll_interval=0.1
                )

                # Wait until router discovers load_pub_port and sees ZMQ frame.
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    snap = router.load_snapshot()
                    if snap.get(e_url, {}).get("report_source") == "zmq":
                        break
                    await asyncio.sleep(0.05)
                assert router.load_snapshot()[e_url]["report_source"] == "zmq"

                # Dispatch a 70,000-patch encode on DP rank 0; ZMQ PUB pushes it immediately
                # even if we wait less than /health intervals.
                task = asyncio.create_task(dispatcher.dispatch(_req("zmq-v", 70000, "VIDEO")))
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    s = router.load_snapshot()[e_url]
                    if s["reported_inflight_patches"] == 70000:
                        break
                    await asyncio.sleep(0.02)
                s = router.load_snapshot()[e_url]
                assert s["reported_inflight_patches"] == 70000
                assert s["min_rank_inflight_patches"] == 0  # rank 1 is idle!
                assert s["alive_ranks"] == 2
                assert s["dp_size"] == 2

                # Complete request -> ZMQ PUB drops reported_inflight_patches back to 0.
                rank = dispatcher.req_id_to_rank["zmq-v"]
                fut = dispatcher.pending_futures[rank].pop("zmq-v")
                dispatcher._release_inflight_patches("zmq-v")
                fut.set_result({"req_id": "zmq-v", "_dp_type": "encode", "content": None})
                await task

                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    if router.load_snapshot()[e_url]["reported_inflight_patches"] == 0:
                        break
                    await asyncio.sleep(0.02)
                assert router.load_snapshot()[e_url]["reported_inflight_patches"] == 0
        finally:
            if router is not None:
                router.close()
            if server is not None:
                server.should_exit = True
            if thread is not None:
                thread.join(timeout=3.0)
            http_server.reset_health_cache()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 5. Kubernetes EndpointSlice LIST + WATCH + Pod UID rotation breaker reset
# ---------------------------------------------------------------------------


def test_router_k8s_endpointslice_discovery_watch_and_pod_uid_rotation():
    async def run():
        watch_events: asyncio.Queue = asyncio.Queue()
        seen_selectors: list[str] = []

        def _make_slice(uid: str, pod_uid: str, addr: str, *, ready: bool = True):
            return {
                "metadata": {
                    "name": "enc-slice-a",
                    "namespace": "test-ns",
                    "uid": uid,
                    "resourceVersion": "10",
                },
                "addressType": "IPv4",
                "ports": [{"name": "http", "port": 30000}],
                "endpoints": [
                    {
                        "addresses": [addr],
                        "conditions": {"ready": ready},
                        "targetRef": {"kind": "Pod", "name": "enc-0", "uid": pod_uid},
                    }
                ],
            }

        async def handle_slices(request: aiohttp.web.Request):
            sel = request.query.get("labelSelector", "")
            seen_selectors.append(sel)
            if request.query.get("watch") == "1":
                resp = aiohttp.web.StreamResponse(
                    status=200, headers={"Content-Type": "application/json"}
                )
                await resp.prepare(request)
                while True:
                    ev = await watch_events.get()
                    if ev is None:
                        break
                    await resp.write((json.dumps(ev) + "\n").encode("utf-8"))
                return resp
            return aiohttp.web.json_response(
                {
                    "apiVersion": "discovery.k8s.io/v1",
                    "kind": "EndpointSliceList",
                    "metadata": {"resourceVersion": "1"},
                    "items": [_make_slice("slice-1", "pod-uid-1", "10.0.0.10", ready=True)],
                }
            )

        k8s_app = aiohttp.web.Application()
        k8s_app.router.add_get(
            "/apis/discovery.k8s.io/v1/namespaces/test-ns/endpointslices", handle_slices
        )
        k8s_runner, k8s_url = await _serve(k8s_app)

        port = get_free_port()
        router = EncoderRouter(
            "127.0.0.1",
            port,
            urls=[],
            health_check_interval=10.0,
            load_poll_interval=0.0,
            service_discovery=True,
            service_discovery_namespace="test-ns",
            encoder_selector="app=k3p1,pd_role=encoder",
            k8s_api_server=k8s_url,
            k8s_token="test-tok",
        )
        router_url = f"http://127.0.0.1:{port}"
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if "http://10.0.0.10:30000" in router.list_urls():
                    break
                await asyncio.sleep(0.02)
            assert router.list_urls() == ["http://10.0.0.10:30000"]
            assert seen_selectors[0] == "app=k3p1,pd_role=encoder"
            async with aiohttp.ClientSession() as sess:
                async with sess.get(f"{router_url}/readyz") as r:
                    assert r.status == 200
                async with sess.get(f"{router_url}/healthz") as r:
                    assert r.status == 200

            # Evict 10.0.0.10 due to request failures.
            with envs.SGLANG_ENCODER_FAIL_EVICT_THRESHOLD.override(2):
                router.report_outcome("http://10.0.0.10:30000", "failure")
                router.report_outcome("http://10.0.0.10:30000", "failure")
            assert router.list_urls() == []

            # Re-sending the SAME Pod UID via MODIFIED must NOT prematurely undo breaker eviction.
            await watch_events.put(
                {"type": "MODIFIED", "object": _make_slice("slice-1", "pod-uid-1", "10.0.0.10", ready=True)}
            )
            await asyncio.sleep(0.05)
            assert router.list_urls() == []

            # Pod restarts at the SAME IP -> new targetRef.uid -> router sheds stale breaker!
            await watch_events.put(
                {"type": "MODIFIED", "object": _make_slice("slice-1", "pod-uid-2", "10.0.0.10", ready=True)}
            )
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and "http://10.0.0.10:30000" not in router.list_urls():
                await asyncio.sleep(0.02)
            assert router.list_urls() == ["http://10.0.0.10:30000"]

            # Ready=False removes endpoint cleanly -> /readyz drops to 503.
            await watch_events.put(
                {"type": "MODIFIED", "object": _make_slice("slice-1", "pod-uid-2", "10.0.0.10", ready=False)}
            )
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and router.list_urls():
                await asyncio.sleep(0.02)
            assert router.list_urls() == []
            async with aiohttp.ClientSession() as sess:
                async with sess.get(f"{router_url}/readyz") as r:
                    assert r.status == 503
        finally:
            await watch_events.put(None)
            router.close()
            await k8s_runner.cleanup()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 6. P side: router allocate -> /encode_bin direct -> /report_outcome, exclude on retry
# ---------------------------------------------------------------------------


def test_p_allocates_via_router_and_excludes_failed_encoder_on_retry():
    async def run():
        emb_ok = torch.full((4, 8), 3.0, dtype=torch.float32)

        async def e1_behavior(_req):
            return {"status": 503}

        async def e2_behavior(_req):
            return {"status": 200, "embedding": emb_ok}

        app1, e1_ids = _make_mock_e_server(e1_behavior)
        app2, e2_ids = _make_mock_e_server(e2_behavior)
        r1, url1 = await _serve(app1)
        r2, url2 = await _serve(app2)
        router, router_url = _start_router([url1, url2])
        receiver = _make_bare_receiver([], router_url)
        try:
            recorded: list[tuple[str, str]] = []
            orig_report = router.report_outcome

            def _spy_report(enc_url: str, outcome: str, **kw):
                recorded.append((enc_url, outcome))
                return orig_report(enc_url, outcome, **kw)

            with (
                patch(
                    "sglang.srt.disaggregation.encoder.router.random.choice",
                    side_effect=lambda seq: seq[0],
                ),
                patch.object(router, "report_outcome", side_effect=_spy_report),
            ):
                [res] = await receiver.encode_and_recv_items("req", [_spec()])
                assert torch.equal(res.embedding, emb_ok)
                assert e1_ids == ["req:0#a0"]
                assert e2_ids == ["req:0#a1"]
                deadline = time.monotonic() + 2.0
                while len(recorded) < 2 and time.monotonic() < deadline:
                    await asyncio.sleep(0.02)
                assert (url1, "failure") in recorded
                assert (url2, "success") in recorded
            assert receiver._router_failures == 0
        finally:
            await receiver.close_tokenizer_receiver()
            router.close()
            await r1.cleanup()
            await r2.cleanup()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 7. P side: router timeout / errors open the breaker and fall back to
#    --encoder-urls; an empty router registry also falls back
# ---------------------------------------------------------------------------


def test_p_falls_back_to_static_urls_when_router_fails():
    async def run():
        emb_ok = torch.full((4, 8), 5.0, dtype=torch.float32)
        router_calls: list[str] = []
        router_mode = {"value": "slow"}

        async def handle_allocate(request: aiohttp.web.Request):
            router_calls.append((await request.json())["req_id"])
            if router_mode["value"] == "slow":
                await asyncio.sleep(0.5)
            if router_mode["value"] == "empty":
                return aiohttp.web.json_response(
                    {"error": "no_encoder_available", "healthy_count": 0}, status=503
                )
            return aiohttp.web.json_response({"error": "boom"}, status=500)

        router_app = aiohttp.web.Application()
        router_app.router.add_post("/allocate", handle_allocate)
        router_runner, router_url = await _serve(router_app)

        async def e_behavior(_req):
            return {"status": 200, "embedding": emb_ok}

        e_app, e_ids = _make_mock_e_server(e_behavior)
        e_runner, e_url = await _serve(e_app)
        receiver = _make_bare_receiver([e_url], router_url)
        try:
            with (
                envs.SGLANG_ENCODER_ROUTER_TIMEOUT_S.override(0.1),
                envs.SGLANG_ENCODER_ROUTER_FAIL_THRESHOLD.override(2),
                envs.SGLANG_ENCODER_ROUTER_COOLDOWN_S.override(60.0),
            ):
                [res] = await receiver.encode_and_recv_items("slow", [_spec()])
                assert torch.equal(res.embedding, emb_ok)
                assert receiver._router_failures == 1

                router_mode["value"] = "error"
                await receiver.encode_and_recv_items("error", [_spec()])
                assert receiver._router_open_until > time.monotonic()

                await receiver.encode_and_recv_items("open", [_spec()])
                assert router_calls == ["slow:0#a0", "error:0#a0"]
                assert e_ids == ["slow:0#a0", "error:0#a0", "open:0#a0"]

                receiver._router_open_until = 0.0
                router_mode["value"] = "empty"
                await receiver.encode_and_recv_items("empty", [_spec()])
                assert router_calls[-1] == "empty:0#a0"
                assert e_ids[-1] == "empty:0#a0"
                # Half-open probe returning 503 no_encoder_available keeps breaker open
                # and re-arms cooldown rather than closing the breaker prematurely.
                assert receiver._router_breaker_open is True
                assert receiver._router_open_until > time.monotonic()

                await receiver.encode_and_recv_items("after-empty", [_spec()])
                assert router_calls == ["slow:0#a0", "error:0#a0", "empty:0#a0"]
                assert e_ids[-1] == "after-empty:0#a0"
        finally:
            await receiver.close_tokenizer_receiver()
            await router_runner.cleanup()
            await e_runner.cleanup()

    asyncio.run(run())


def _make_dispatcher(dp_size: int) -> DPDispatcher:
    return DPDispatcher(
        dp_size=dp_size,
        dispatch_sockets=[object() for _ in range(dp_size)],
        release_sockets=[object() for _ in range(dp_size)],
        result_socket=object(),
        worker_processes=[],
    )


def _req(req_id: str, patch_count: int, modality: str = "IMAGE") -> dict:
    return {
        "req_id": req_id,
        "modality": modality,
        "num_parts": 1,
        "part_idx": 0,
        "mm_items": [{"bytes": b"x"}],
        "patch_count": patch_count,
    }


# ---------------------------------------------------------------------------
# 8. E /health and /load report live load (including min_rank & alive_ranks)
# ---------------------------------------------------------------------------


def test_encoder_health_and_load_report_inflight_patches():
    async def run():
        http_server.reset_health_cache()
        dispatcher = _make_dispatcher(dp_size=2)
        with (
            patch.object(encoder_runtime, "async_sock_send", AsyncMock()),
            patch.object(http_server, "dp_dispatcher", dispatcher),
        ):
            t0 = asyncio.create_task(dispatcher.dispatch(_req("v", 60000, "VIDEO")))
            await asyncio.sleep(0)
            t1 = asyncio.create_task(dispatcher.dispatch(_req("i", 1000)))
            await asyncio.sleep(0)
            assert dispatcher.inflight_patches == [60000, 1000]

            expected_snap = {
                "inflight_patches": 61000,
                "min_rank_inflight_patches": 1000,
                "pending_requests": 2,
                "dp_size": 2,
                "alive_ranks": 2,
                "binary_inflight_items": 0,
                "binary_inflight_bytes": 0,
                "binary_max_bytes": envs.SGLANG_ENCODER_INGRESS_MAX_MB.get() << 20,
                "binary_overload_total": 0,
            }
            # Pure-memory GET /load always returns live state without GPU work.
            load_resp = await http_server.get_load()
            assert load_resp.status_code == 200
            assert json.loads(load_resp.body) == expected_snap

            # Positive TTL cache hit on /health also carries live load.
            http_server._health_cache_dispatcher = dispatcher
            http_server._health_cache_ok_until = time.monotonic() + 10.0
            resp = await http_server.health_generate()
            assert resp.status_code == 200
            assert json.loads(resp.body) == expected_snap

            # Pure-memory GET /load returns 503 when a DP rank dies.
            dispatcher._dead_ranks.add(1)
            dead_load = await http_server.get_load()
            assert dead_load.status_code == 503
            dispatcher._dead_ranks.clear()

            for task in (t0, t1):
                task.cancel()
            await asyncio.gather(t0, t1, return_exceptions=True)
            await asyncio.sleep(0.01)
            dispatcher._handle_result_msg(
                {
                    "_dp_generation": dispatcher.req_id_to_patches["v"].generation,
                    "req_id": "v",
                    "_dp_type": encoder_runtime._DP_RELEASE_ACK,
                    "cancelled": True,
                }
            )
            dispatcher._handle_result_msg(
                {
                    "_dp_generation": dispatcher.req_id_to_patches["i"].generation,
                    "req_id": "i",
                    "_dp_type": encoder_runtime._DP_RELEASE_ACK,
                    "cancelled": True,
                }
            )
        http_server.reset_health_cache()
        assert dispatcher.inflight_patches == [0, 0]

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 9. Router proactive overflow shedding (max_inflight_patches watermark)
# ---------------------------------------------------------------------------


def test_router_overflow_watermark_shedding():
    assert envs.SGLANG_ENCODER_ROUTER_MAX_INFLIGHT_PATCHES.get() == 1_000_000
    router = _make_stateless_router([E1, E2])
    with envs.SGLANG_ENCODER_ROUTER_MAX_INFLIGHT_PATCHES.override(5000):
        with patch(
            "sglang.srt.disaggregation.encoder.router.random.choice",
            side_effect=lambda seq: seq[0],
        ):
            # Idle encoder must accept a single oversized item (pre-allocation min_load=0 < 5000).
            l1 = router.allocate_ex(
                "r:0#a0", 12000, allow_overflow_reject=True, now=10.0
            )
            assert l1.encoder_url == E1 and not l1.overloaded

            # E2 is still idle (load 0 < 5000) -> accepted on E2.
            l2 = router.allocate_ex(
                "r:1#a0", 5000, allow_overflow_reject=True, now=10.0
            )
            assert l2.encoder_url == E2 and not l2.overloaded

            # Both E1 (12000) and E2 (5000) are >= 5000 -> shed when caller allows it.
            shed = router.allocate_ex(
                "r:2#a0", 100, allow_overflow_reject=True, now=10.0
            )
            assert shed.encoder_url is None
            assert shed.overloaded is True
            assert shed.healthy_count == 2
            assert shed.min_load_patches == 5000
            assert shed.max_inflight_patches == 5000

            # Pure --language-only P without local fallback (allow_overflow_reject=False)
            # still gets an encoder rather than 503.
            forced = router.allocate_ex(
                "r:3#a0", 100, allow_overflow_reject=False, now=10.0
            )
            assert forced.encoder_url == E2

            # Once E2 reports drained below watermark, overflow-enabled callers are admitted again.
            router.record_reported_load(E2, 200, probe_started=10.5, source="load")
            admitted = router.allocate_ex(
                "r:4#a0", 200, allow_overflow_reject=True, now=10.5
            )
            assert admitted.encoder_url == E2


def test_p_router_overflow_sheds_without_static_fallback_or_breaker():
    async def run():
        emb_ok = torch.full((4, 8), 9.0, dtype=torch.float32)

        async def e_behavior(_req):
            return {"status": 200, "embedding": emb_ok}

        e_app, e_ids = _make_mock_e_server(e_behavior)
        e_runner, e_url = await _serve(e_app)
        router, router_url = _start_router([e_url])
        receiver = _make_bare_receiver([e_url], router_url)
        try:
            with envs.SGLANG_ENCODER_ROUTER_MAX_INFLIGHT_PATCHES.override(1000):
                # Mark E at the watermark via engine-reported load.
                router.record_reported_load(e_url, 1000, time.monotonic(), source="load")

                seen_errors: list[tuple[int, Exception]] = []
                results = await receiver.encode_and_recv_items(
                    "shed-req",
                    [_spec()],
                    return_exceptions=True,
                    allow_overflow_reject=True,
                    on_item_error=lambda sp, exc: seen_errors.append(
                        (sp.item_index, exc)
                    ),
                )
                assert len(results) == 1
                assert isinstance(results[0], EncoderOverloadedError)
                assert results[0].fallback_reason == "router_overloaded"
                assert len(seen_errors) == 1 and seen_errors[0][0] == 0
                assert e_ids == []
                assert receiver._router_failures == 0
                assert receiver._router_open_until == 0.0

                [ok_res] = await receiver.encode_and_recv_items(
                    "no-shed-req",
                    [_spec()],
                    allow_overflow_reject=False,
                )
                assert torch.equal(ok_res.embedding, emb_ok)
                assert e_ids == ["no-shed-req:0#a0"]
        finally:
            await receiver.close_tokenizer_receiver()
            router.close()
            await e_runner.cleanup()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 10. Static fallback local breaker & lazy /health revival
# ---------------------------------------------------------------------------


def test_p_static_fallback_evicts_dead_encoder_and_revives_via_health():
    """With --encoder-router-url (bootstrap_server=None), static fallback must
    still evict a failing encoder and revive it automatically via /health."""

    async def run():
        emb_ok = torch.full((4, 8), 7.0, dtype=torch.float32)
        e1_alive = {"value": False}
        e1_hits: list[str] = []

        async def handle_e1_encode(request: aiohttp.web.Request):
            req = unpack_encode_bin(await request.read())
            e1_hits.append(req["req_id"])
            if not e1_alive["value"]:
                return aiohttp.web.json_response({"status": "error"}, status=503)
            meta = EmbeddingData(
                req_id=req["req_id"],
                num_parts=1,
                part_idx=0,
                grid_dim=torch.tensor([[1, 2, 2]], dtype=torch.int64),
                modality=Modality.IMAGE,
                embedding=emb_ok,
            )
            push = zmq.asyncio.Context.instance().socket(zmq.PUSH)
            push.setsockopt(zmq.LINGER, 1000)
            try:
                push.connect(f"tcp://{req['prefill_host']}:{req['embedding_port']}")
                await push.send_multipart(
                    [pickle.dumps(meta.copy_without_embedding()), emb_ok.contiguous().numpy()]
                )
            finally:
                push.close(linger=1000)
            return aiohttp.web.json_response({"status": "ok"})

        async def handle_e1_health(_request: aiohttp.web.Request):
            return aiohttp.web.json_response(
                {"status": "ok" if e1_alive["value"] else "down"},
                status=200 if e1_alive["value"] else 503,
            )

        e1_app = aiohttp.web.Application()
        e1_app.router.add_post("/encode_bin", handle_e1_encode)
        e1_app.router.add_get("/health", handle_e1_health)

        async def e2_behavior(_req):
            return {"status": 200, "embedding": emb_ok}

        e2_app, e2_ids = _make_mock_e_server(e2_behavior)
        r1, url1 = await _serve(e1_app)
        r2, url2 = await _serve(e2_app)
        receiver = _make_bare_receiver([url1, url2], "http://127.0.0.1:1")
        receiver._router_breaker_open = True
        receiver._router_open_until = time.monotonic() + 60.0
        try:
            with (
                envs.SGLANG_ENCODER_FAIL_EVICT_THRESHOLD.override(2),
                envs.SGLANG_ENCODER_FAIL_EVICT_WINDOW_S.override(30.0),
                envs.SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_INTERVAL.override(0.05),
                envs.SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_TIMEOUT.override(0.5),
                patch(
                    "sglang.srt.disaggregation.encoder.receiver.random.choice",
                    side_effect=lambda seq: seq[0],
                ),
            ):
                for i in range(2):
                    [res] = await receiver.encode_and_recv_items(f"fail-{i}", [_spec()])
                    assert torch.equal(res.embedding, emb_ok)
                assert len(e1_hits) == 2
                assert url1 not in receiver._list_healthy_urls()

                [res] = await receiver.encode_and_recv_items("after-evict", [_spec()])
                assert torch.equal(res.embedding, emb_ok)
                assert len(e1_hits) == 2
                assert e2_ids[-1] == "after-evict:0#a0"

                e1_alive["value"] = True
                deadline = time.monotonic() + 2.0
                while url1 not in receiver._list_healthy_urls() and time.monotonic() < deadline:
                    await asyncio.sleep(0.02)
                assert url1 in receiver._list_healthy_urls()
        finally:
            await receiver.close_tokenizer_receiver()
            await r1.cleanup()
            await r2.cleanup()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 11. P0 reliability regression tests (K8S-01, HL-01, DLT-03, P2C-01, FB-01)
# ---------------------------------------------------------------------------


def test_t1_k8s_01_watch_410_and_eof_backoff_jitter():
    async def run():
        for mode in ("http_410", "json_410", "immediate_eof"):
            watch_reqs: list[float] = []
            list_reqs: list[float] = []

            async def handle_slices(request: aiohttp.web.Request):
                now = time.monotonic()
                if request.query.get("watch") == "1":
                    watch_reqs.append(now)
                    if mode == "http_410":
                        return aiohttp.web.json_response(
                            {"kind": "Status", "code": 410, "reason": "Expired"},
                            status=410,
                        )
                    resp = aiohttp.web.StreamResponse(
                        status=200, headers={"Content-Type": "application/json"}
                    )
                    await resp.prepare(request)
                    if mode == "json_410":
                        ev = {"type": "ERROR", "object": {"kind": "Status", "code": 410}}
                        await resp.write((json.dumps(ev) + "\n").encode("utf-8"))
                    return resp

                list_reqs.append(now)
                return aiohttp.web.json_response(
                    {
                        "apiVersion": "discovery.k8s.io/v1",
                        "kind": "EndpointSliceList",
                        "metadata": {"resourceVersion": "10"},
                        "items": [],
                    }
                )

            k8s_app = aiohttp.web.Application()
            k8s_app.router.add_get(
                "/apis/discovery.k8s.io/v1/namespaces/test-ns/endpointslices",
                handle_slices,
            )
            k8s_runner, k8s_url = await _serve(k8s_app)

            router = _make_stateless_router([])
            router._service_discovery = True
            router._service_discovery_synced = False
            router._service_discovery_namespace = "test-ns"
            router._encoder_selector = ""
            router._k8s_api_server = k8s_url
            router._k8s_token = "tok"
            router._k8s_ca_cert = None

            task = asyncio.create_task(router._k8s_discovery_loop())
            try:
                await asyncio.sleep(1.0)
                assert not task.done(), f"discovery loop crashed in mode={mode}: {task.exception()}"
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                await k8s_runner.cleanup()

            total_reqs = len(list_reqs) + len(watch_reqs)
            assert len(watch_reqs) >= 1, f"expected at least 1 watch req for {mode}"
            assert total_reqs <= 5, (
                f"mode={mode} exceeded bounded rate: total={total_reqs} "
                f"(list={len(list_reqs)}, watch={len(watch_reqs)})"
            )

    asyncio.run(run())


def test_t1_hl_01_load_503_json_and_empty_503():
    async def run():
        mode = {"value": "dp_503"}

        async def handle_load(_request: aiohttp.web.Request):
            if mode["value"] == "dp_503":
                return aiohttp.web.json_response(
                    {
                        "inflight_patches": 5000,
                        "min_rank_inflight_patches": 0,
                        "pending_requests": 2,
                        "dp_size": 8,
                        "alive_ranks": 0,
                    },
                    status=503,
                )
            return aiohttp.web.Response(status=503)

        app = aiohttp.web.Application()
        app.router.add_get("/load", handle_load)
        runner, url = await _serve(app)
        router = _make_stateless_router([url], interval=2.0)
        wake_event = asyncio.Event()
        router._health_wake = wake_event
        router._health_wake_loop = asyncio.get_running_loop()

        try:
            async with aiohttp.ClientSession() as session:
                with envs.SGLANG_ENCODER_FAIL_EVICT_THRESHOLD.override(3):
                    # (a) DP 503 with JSON load payload updates load & alive_ranks.
                    await router._poll_one_load(session, url)
                    rep = router._reported_load.get(url)
                    assert rep is not None
                    assert rep.inflight_patches == 5000
                    assert rep.alive_ranks == 0
                    assert rep.source == "load"
                    assert wake_event.is_set()
                    assert len(router._req_fail_timestamps.get(url, ())) == 1

                    # Reset wake & failures, test (b) non-DP empty 503.
                    wake_event.clear()
                    router._load_503_woken.clear()
                    router._req_fail_timestamps.clear()
                    mode["value"] = "empty_503"

                    await router._poll_one_load(session, url)
                    assert wake_event.is_set()
                    assert len(router._req_fail_timestamps.get(url, ())) == 1
                    assert url in router.list_urls()

                    await router._poll_one_load(session, url)
                    await router._poll_one_load(session, url)
                    assert url not in router.list_urls()
                    assert url in router._evicted_urls
        finally:
            await runner.cleanup()

    asyncio.run(run())


def test_t1_dlt_02_stale_report_preserves_load_and_avoids_herd():
    router = _make_stateless_router([E1, E2], interval=2.0, policy="min_load", local_delta_tau_s=0.35)
    # E1 reports 500000 at t=10.0 then goes stale past _report_stale_s (6.0s).
    router.record_reported_load(E1, 500000, probe_started=10.0, alive_ranks=8, source="load")
    stale_now = 10.0 + router._report_stale_s + 2.0
    router.record_reported_load(E2, 10000, probe_started=stale_now - 0.1, alive_ranks=8, source="load")

    for i in range(20):
        outcome = router.allocate_ex(f"stale-{i}#a0", 500, now=stale_now)
        assert outcome.encoder_url == E2
        assert outcome.min_load_patches == 10000 + i * 500

    # Even under watermark admission, stale E1 (500000) must not drop to 0 and get admitted.
    with envs.SGLANG_ENCODER_ROUTER_MAX_INFLIGHT_PATCHES.override(100000):
        router.record_reported_load(E2, 120000, probe_started=stale_now + 0.01, alive_ranks=8, source="load")
        shed = router.allocate_ex("stale-shed#a0", 500, allow_overflow_reject=True, now=stale_now + 0.01)
        assert shed.encoder_url is None
        assert shed.overloaded is True
        assert shed.min_load_patches == 120000

    # Even if stale E1's last reported inflight_patches was 0, fresh E2 is preferred over stale E1.
    router.record_reported_load(E1, 0, probe_started=10.0, alive_ranks=8, source="load")
    for i in range(10):
        outcome = router.allocate_ex(f"stale-zero-{i}#a0", 100, now=stale_now)
        assert outcome.encoder_url == E2


def test_t1_p2c_01_excludes_zero_alive_ranks_and_handles_all_dead():
    router = _make_stateless_router([E1, E2], policy="p2c", local_delta_tau_s=0.0)
    router.record_reported_load(E1, 0, probe_started=100.0, alive_ranks=0, dp_size=8, source="load")
    router.record_reported_load(E2, 8000, probe_started=100.0, alive_ranks=8, dp_size=8, source="load")

    for i in range(50):
        outcome = router.allocate_ex(f"p2c-alive-{i}#a0", 100, now=100.1)
        assert outcome.encoder_url == E2
        assert outcome.healthy_count == 1

    # Edge case: ALL candidates report alive_ranks=0 -> graceful 503 / None without crash.
    router.record_reported_load(E2, 0, probe_started=100.2, alive_ranks=0, dp_size=8, source="load")
    none_outcome = router.allocate_ex("all-dead#a0", 100, now=100.3)
    assert none_outcome.encoder_url is None
    assert none_outcome.healthy_count == 0
    assert none_outcome.overloaded is False

    live_router, rurl = _start_router([E1, E2])
    try:
        live_router.record_reported_load(E1, 0, probe_started=time.monotonic(), alive_ranks=0, source="load")
        live_router.record_reported_load(E2, 0, probe_started=time.monotonic(), alive_ranks=0, source="load")
        resp = requests.post(
            f"{rurl}/allocate",
            json={"req_id": "all-dead-http", "patch_count": 100},
            timeout=2.0,
        )
        assert resp.status_code == 503
        assert resp.json() == {"error": "no_encoder_available", "healthy_count": 0}
    finally:
        live_router.close()


def test_t1_fb_01_no_encoder_available_does_not_reset_or_reopen_breaker():
    async def run():
        emb_ok = torch.full((4, 8), 6.0, dtype=torch.float32)
        router_calls: list[str] = []
        mode = {"value": "empty"}

        async def handle_allocate(request: aiohttp.web.Request):
            req_id = (await request.json())["req_id"]
            router_calls.append(req_id)
            if mode["value"] == "empty":
                return aiohttp.web.json_response(
                    {"error": "no_encoder_available", "healthy_count": 0},
                    status=503,
                )
            return aiohttp.web.json_response({"error": "boom"}, status=500)

        router_app = aiohttp.web.Application()
        router_app.router.add_post("/allocate", handle_allocate)
        router_runner, router_url = await _serve(router_app)

        async def e_behavior(_req):
            return {"status": 200, "embedding": emb_ok}

        e_app, e_ids = _make_mock_e_server(e_behavior)
        e_runner, e_url = await _serve(e_app)
        receiver = _make_bare_receiver([e_url], router_url)
        try:
            with (
                envs.SGLANG_ENCODER_ROUTER_TIMEOUT_S.override(0.5),
                envs.SGLANG_ENCODER_ROUTER_FAIL_THRESHOLD.override(2),
                envs.SGLANG_ENCODER_ROUTER_COOLDOWN_S.override(60.0),
            ):
                # (a) Half-open probe returning 503 no_encoder_available must keep
                # breaker open and NOT reopen floodgates for concurrent requests.
                receiver._router_breaker_open = True
                receiver._router_open_until = 0.0
                receiver._router_failures = 1

                probe_res = await receiver.encode_and_recv_items("probe", [_spec()])
                assert torch.equal(probe_res[0].embedding, emb_ok)
                assert receiver._router_breaker_open is True
                assert receiver._router_open_until > time.monotonic()
                assert receiver._router_failures == 1
                assert router_calls == ["probe:0#a0"]

                # 5 concurrent requests immediately afterward must stay on static URLs.
                conc = await asyncio.gather(
                    *(
                        receiver.encode_and_recv_items(f"conc-{i}", [_spec()])
                        for i in range(5)
                    )
                )
                assert all(torch.equal(r[0].embedding, emb_ok) for r in conc)
                assert router_calls == ["probe:0#a0"]
                assert len(e_ids) == 6

                # (b) Closed breaker with prior failure count=1 receiving 503
                # no_encoder_available must NOT reset _router_failures to 0.
                receiver._router_breaker_open = False
                receiver._router_open_until = 0.0
                receiver._router_failures = 1
                await receiver.encode_and_recv_items("closed-empty", [_spec()])
                assert receiver._router_failures == 1
                assert receiver._router_breaker_open is False

                # Subsequent 500 error immediately reaches threshold=2 and opens breaker.
                mode["value"] = "error"
                await receiver.encode_and_recv_items("closed-err", [_spec()])
                assert receiver._router_breaker_open is True
                assert receiver._router_open_until > time.monotonic()
        finally:
            await receiver.close_tokenizer_receiver()
            await router_runner.cleanup()
            await e_runner.cleanup()

    asyncio.run(run())


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
