"""Control-plane encoder router, E /health load reporting, and P-side router
allocation with static fallback.
"""

from __future__ import annotations

import asyncio
import json
import pickle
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
from sglang.srt.disaggregation.encoder.router import EncoderRouter
from sglang.srt.disaggregation.encoder.runtime import DPDispatcher
from sglang.srt.disaggregation.encoder.wire import unpack_encode_bin
from sglang.srt.environ import envs
from sglang.srt.multimodal.modality import Modality
from sglang.srt.utils.network import get_free_port
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

E1 = "http://e1:8000"
E2 = "http://e2:8000"


def _make_ledger_router(urls: list[str], interval: float = 2.0) -> EncoderRouter:
    """EncoderRouter state without its uvicorn thread."""
    router = object.__new__(EncoderRouter)
    router._urls = list(urls)
    router._static_urls = set(urls)
    router._lock = threading.Lock()
    router._health_check_interval = interval
    router._health_fail_counts = {}
    router._evicted_urls = {}
    router._req_fail_timestamps = {}
    router._leases = {}
    router._lease_id_by_req = {}
    router._reported_load = {}
    router._lease_grace_s = 5.0
    router._report_stale_s = max(3.0 * interval, 5.0)
    return router


def _start_router(urls: list[str]) -> tuple[EncoderRouter, str]:
    """Real EncoderRouter on a free port with health probing disabled."""
    port = get_free_port()
    router = EncoderRouter("127.0.0.1", port, urls=list(urls), health_check_interval=0)
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            if requests.get(f"{url}/health", timeout=0.5).status_code == 200:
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
    return r


def _make_mock_e_server(behavior):
    """aiohttp encoder answering /encode_bin and pushing embeddings over ZMQ."""
    encode_ids: list[str] = []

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

    async def handle_health(_request: aiohttp.web.Request):
        return aiohttp.web.json_response(
            {"inflight_patches": 1234, "pending_requests": 3}
        )

    app = aiohttp.web.Application()
    app.router.add_post("/encode_bin", handle_encode_bin)
    app.router.add_post("/release", handle_release)
    app.router.add_get("/health", handle_health)
    return app, encode_ids


async def _serve(app) -> tuple[aiohttp.web.AppRunner, str]:
    runner = aiohttp.web.AppRunner(app)
    await runner.setup()
    site = aiohttp.web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"


def _spec() -> EncodeItemSpec:
    return EncodeItemSpec(
        item_index=0,
        modality=Modality.IMAGE,
        payload=b"img-bytes",
        expected_grid_thw=(1, 2, 2),
        patch_count=4,
    )


# ---------------------------------------------------------------------------
# 1. Router ledger: allocate / release consistency and exclude_urls
# ---------------------------------------------------------------------------


def test_router_allocate_release_ledger_and_exclude_urls():
    router = _make_ledger_router([E1, E2])
    with patch(
        "sglang.srt.disaggregation.encoder.router.random.choice",
        side_effect=lambda seq: seq[0],
    ):
        big, healthy = router.allocate("r:0#a0", 90000, now=10.0)
        assert healthy == 2 and big.url == E1
        # Least-loaded wins: E2 (0) for the next two, then E2 still lighter.
        small1, _ = router.allocate("r:1#a0", 1000, now=10.0)
        small2, _ = router.allocate("r:2#a0", 1000, now=10.0)
        assert small1.url == E2 and small2.url == E2
        assert router.load_snapshot(now=10.0)[E1]["load_patches"] == 90000
        assert router.load_snapshot(now=10.0)[E2]["load_patches"] == 2000

        # exclude_urls steers the retry away from the encoder that failed.
        retry, _ = router.allocate("r:2#a1", 1000, exclude_urls=[E2 + "/"], now=10.0)
        assert retry.url == E1
        none, healthy = router.allocate("r:3#a0", 1, exclude_urls=[E1, E2], now=10.0)
        assert none is None and healthy == 2

    # Release is idempotent and accepts lease_id or req_id.
    assert router.release(lease_id=big.lease_id) is True
    assert router.release(lease_id=big.lease_id) is False
    assert router.release(req_id="r:1#a0") is True
    with (
        patch.object(router, "record_request_failure") as failure,
        patch.object(router, "record_request_success") as success,
    ):
        assert router.release(lease_id=small2.lease_id, outcome="failure") is True
        assert router.release(lease_id=retry.lease_id, outcome="success") is True
    failure.assert_called_once_with(E2)
    success.assert_called_once_with(E1)
    assert router._leases == {} and router._lease_id_by_req == {}
    assert all(v["load_patches"] == 0 for v in router.load_snapshot(now=10.0).values())


# ---------------------------------------------------------------------------
# 2. Lease TTL reclaim and /health load calibration
# ---------------------------------------------------------------------------


def test_router_lease_ttl_reclaim_and_health_calibration():
    router = _make_ledger_router([E1, E2])
    with envs.SGLANG_ENCODER_ITEM_TIMEOUT_S.override(30.0):
        lease, _ = router.allocate("crashed-p:0#a0", 5000, now=100.0)
        assert lease.expires_at == pytest.approx(100.0 + 30.0 + 5.0)
        short, _ = router.allocate("short:0#a0", 100, timeout_s=2.0, now=100.0)
        assert short.expires_at == pytest.approx(100.0 + 2.0 + 5.0)
        # P crashed: no /release. Both leases expire after timeout + grace.
        router.load_snapshot(now=134.9)
        assert set(router._leases) == {lease.lease_id}
        router.load_snapshot(now=135.0)
        assert router._leases == {}

    # Calibration: E reported 500 at probe start t=110. A lease created before
    # that probe is already inside the report; one created after is added.
    with patch(
        "sglang.srt.disaggregation.encoder.router.random.choice",
        side_effect=lambda seq: seq[0],
    ):
        before, _ = router.allocate("before:0#a0", 7000, now=105.0)
        assert before.url == E1
        router.record_reported_load(E1, 500, probe_started=110.0)
        router.record_reported_load(E2, 900, probe_started=110.0)
        after, _ = router.allocate("after:0#a0", 300, now=111.0)
        # E1 = 500 (report) < E2 = 900, so E1 even though it holds the 7000 lease.
        assert after.url == E1
        assert router.load_snapshot(now=111.0)[E1]["load_patches"] == 800
        # A report older than _report_stale_s falls back to the live lease sum.
        assert router.load_snapshot(now=139.0)[E1]["load_patches"] == 7300

    async def probe():
        app, _ = _make_mock_e_server(None)
        runner, url = await _serve(app)
        try:
            async with aiohttp.ClientSession() as session:
                assert await router._probe(session, url) is True
        finally:
            await runner.cleanup()
        return url

    url = asyncio.run(probe())
    assert router._reported_load[url][0] == 1234


# ---------------------------------------------------------------------------
# 3. P side: router allocate -> /encode_bin direct -> /release, exclude on retry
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
            with (
                patch(
                    "sglang.srt.disaggregation.encoder.router.random.choice",
                    side_effect=lambda seq: seq[0],
                ),
                patch.object(router, "record_request_failure") as failure,
            ):
                [res] = await receiver.encode_and_recv_items("req", [_spec()])
                assert torch.equal(res.embedding, emb_ok)
                assert e1_ids == ["req:0#a0"]
                assert e2_ids == ["req:0#a1"]
                # Both leases come back via fire-and-forget /release.
                deadline = time.monotonic() + 2.0
                while router._leases and time.monotonic() < deadline:
                    await asyncio.sleep(0.02)
                await asyncio.sleep(0.05)
                assert router._leases == {}
                failure.assert_called_once_with(url1)
            assert receiver._router_failures == 0
        finally:
            await receiver.close_tokenizer_receiver()
            router.close()
            await r1.cleanup()
            await r2.cleanup()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 4. P side: router timeout / errors open the breaker and fall back to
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
                # Router timeout -> static fallback, failure 1/2.
                [res] = await receiver.encode_and_recv_items("slow", [_spec()])
                assert torch.equal(res.embedding, emb_ok)
                assert receiver._router_failures == 1
                # Router 500 -> static fallback, failure 2/2 opens the breaker.
                router_mode["value"] = "error"
                await receiver.encode_and_recv_items("error", [_spec()])
                assert receiver._router_open_until > time.monotonic()
                # Breaker open: the router is skipped entirely.
                await receiver.encode_and_recv_items("open", [_spec()])
                assert router_calls == ["slow:0#a0", "error:0#a0"]
                assert e_ids == ["slow:0#a0", "error:0#a0", "open:0#a0"]

                # Router back but with an empty registry (e.g. just restarted):
                # fall back without counting a router failure.
                receiver._router_open_until = 0.0
                router_mode["value"] = "empty"
                await receiver.encode_and_recv_items("empty", [_spec()])
                assert router_calls[-1] == "empty:0#a0"
                assert e_ids[-1] == "empty:0#a0"
                assert receiver._router_failures == 0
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
# 5. E /health reports real load (inflight patches across DP ranks)
# ---------------------------------------------------------------------------


def test_encoder_health_body_reports_inflight_patches():
    async def run():
        http_server.reset_health_cache()
        dispatcher = _make_dispatcher(dp_size=1)
        with (
            patch.object(encoder_runtime, "async_sock_send", AsyncMock()),
            patch.object(http_server, "dp_dispatcher", dispatcher),
        ):
            tasks = [
                asyncio.create_task(dispatcher.dispatch(_req("v", 60000, "VIDEO"))),
                asyncio.create_task(dispatcher.dispatch(_req("i", 1000))),
            ]
            await asyncio.sleep(0)
            assert dispatcher.inflight_patches == [61000]
            # Positive TTL cache hit still carries the live load.
            http_server._health_cache_dispatcher = dispatcher
            http_server._health_cache_ok_until = time.monotonic() + 10.0
            resp = await http_server.health_generate()
            assert resp.status_code == 200
            assert json.loads(resp.body) == {
                "inflight_patches": 61000,
                "pending_requests": 2,
            }
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            # Let worker-release notifications run while send is still mocked.
            await asyncio.sleep(0.01)
            # Worker confirms queued cancellation -> inflight_patches clears.
            dispatcher._handle_result_msg(
                {"req_id": "v", "_dp_type": encoder_runtime._DP_RELEASE_ACK, "cancelled": True}
            )
            dispatcher._handle_result_msg(
                {"req_id": "i", "_dp_type": encoder_runtime._DP_RELEASE_ACK, "cancelled": True}
            )
        http_server.reset_health_cache()
        assert dispatcher.inflight_patches == [0]

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 6. Router proactive overflow shedding (max_inflight_patches watermark)
# ---------------------------------------------------------------------------


def test_router_overflow_watermark_shedding():
    assert envs.SGLANG_ENCODER_ROUTER_MAX_INFLIGHT_PATCHES.get() == 1_000_000
    router = _make_ledger_router([E1, E2])
    with envs.SGLANG_ENCODER_ROUTER_MAX_INFLIGHT_PATCHES.override(5000):
        with patch(
            "sglang.srt.disaggregation.encoder.router.random.choice",
            side_effect=lambda seq: seq[0],
        ):
            # Idle encoder must accept a single oversized item (pre-allocation min_load=0 < 5000).
            l1 = router.allocate_ex(
                "r:0#a0", 12000, allow_overflow_reject=True, now=10.0
            )
            assert l1.lease is not None and l1.lease.url == E1 and not l1.overloaded

            # E2 is still idle (load 0 < 5000) -> accepted on E2.
            l2 = router.allocate_ex(
                "r:1#a0", 5000, allow_overflow_reject=True, now=10.0
            )
            assert l2.lease is not None and l2.lease.url == E2 and not l2.overloaded

            # Both E1 (12000) and E2 (5000) are >= 5000 -> shed when caller allows it.
            shed = router.allocate_ex(
                "r:2#a0", 100, allow_overflow_reject=True, now=10.0
            )
            assert shed.lease is None
            assert shed.overloaded is True
            assert shed.healthy_count == 2
            assert shed.min_load_patches == 5000
            assert shed.max_inflight_patches == 5000

            # Pure --language-only P without local fallback (allow_overflow_reject=False)
            # still gets a lease rather than 503.
            forced = router.allocate_ex(
                "r:3#a0", 100, allow_overflow_reject=False, now=10.0
            )
            assert forced.lease is not None and forced.lease.url == E2

            # Once E2 drains below watermark, overflow-enabled callers are admitted again.
            assert router.release(lease_id=l2.lease.lease_id) is True
            admitted = router.allocate_ex(
                "r:4#a0", 200, allow_overflow_reject=True, now=10.0
            )
            assert admitted.lease is not None and admitted.lease.url == E2


def test_p_router_overflow_sheds_without_static_fallback_or_breaker():
    async def run():
        emb_ok = torch.full((4, 8), 9.0, dtype=torch.float32)

        async def e_behavior(_req):
            return {"status": 200, "embedding": emb_ok}

        e_app, e_ids = _make_mock_e_server(e_behavior)
        e_runner, e_url = await _serve(e_app)
        router, router_url = _start_router([e_url])
        # Receiver also has e_url as static fallback; overflow reject must NOT bypass router.
        receiver = _make_bare_receiver([e_url], router_url)
        try:
            with envs.SGLANG_ENCODER_ROUTER_MAX_INFLIGHT_PATCHES.override(1000):
                # Pre-fill E to the watermark via an active lease.
                held, _ = router.allocate("busy:0#a0", 1000)
                assert held is not None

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
                # Never fell back to static --encoder-urls and never counted as router failure.
                assert e_ids == []
                assert receiver._router_failures == 0
                assert receiver._router_open_until == 0.0

                # Without allow_overflow_reject, router queues on E and succeeds.
                [ok_res] = await receiver.encode_and_recv_items(
                    "no-shed-req",
                    [_spec()],
                    allow_overflow_reject=False,
                )
                assert torch.equal(ok_res.embedding, emb_ok)
                assert e_ids == ["no-shed-req:0#a0"]
                router.release(lease_id=held.lease_id)
        finally:
            await receiver.close_tokenizer_receiver()
            router.close()
            await e_runner.cleanup()

    asyncio.run(run())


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
        # Router breaker already open -> P uses static fallback with bootstrap_server=None.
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
                # First two requests hit failing e1 (load=0) and fail over to e2,
                # reaching the threshold=2 and evicting e1 locally.
                for i in range(2):
                    [res] = await receiver.encode_and_recv_items(f"fail-{i}", [_spec()])
                    assert torch.equal(res.embedding, emb_ok)
                assert len(e1_hits) == 2
                assert url1 not in receiver._list_healthy_urls()

                # Third request must skip evicted e1 completely and go straight to e2.
                [res] = await receiver.encode_and_recv_items("after-evict", [_spec()])
                assert torch.equal(res.embedding, emb_ok)
                assert len(e1_hits) == 2
                assert e2_ids[-1] == "after-evict:0#a0"

                # Bring e1 back: lazy /health revival loop automatically restores it.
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
