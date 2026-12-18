"""Phase 2 unit tests: plain inflight-patch LB, fixed per-item timeout,
early queued cancellation, /release, attempt-numbered retry, stale ZMQ drop,
and EncoderBootstrapServer request-level circuit breaker.
"""

from __future__ import annotations

import asyncio
import pickle
import threading
import time
from collections import deque
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import aiohttp
import aiohttp.web
import pytest
import torch
import zmq
import zmq.asyncio

from sglang.srt.disaggregation.encoder import http_server
from sglang.srt.disaggregation.encoder import runtime as encoder_runtime
from sglang.srt.disaggregation.encoder.receiver import (
    EmbeddingData,
    EncodedItemResult,
    EncodeItemSpec,
    EncoderBootstrapServer,
    EncoderItemError,
    MMReceiverHTTP,
)
from sglang.srt.disaggregation.encoder.runtime import (
    DPDispatcher,
    EncoderScheduler,
    _dp_worker_health_encode,
    _hold_encode_dispatch_lock,
    _retire_abandoned_encode,
    compute_encoder_timeout,
    estimate_request_patch_count,
)
from sglang.srt.disaggregation.encoder.server import EncoderCancelledError, MMError
from sglang.srt.disaggregation.encoder.wire import unpack_encode_bin
from sglang.srt.environ import envs
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _make_dispatcher(dp_size: int = 4) -> DPDispatcher:
    return DPDispatcher(
        dp_size=dp_size,
        dispatch_sockets=[object() for _ in range(dp_size)],
        release_sockets=[object() for _ in range(dp_size)],
        result_socket=object(),
        worker_processes=[],
    )


def _req(req_id: str, patch_count: int, **extra) -> dict:
    return {
        "req_id": req_id,
        "modality": "IMAGE",
        "num_parts": 1,
        "part_idx": 0,
        "mm_items": [{"bytes": b"x"}],
        "patch_count": patch_count,
        **extra,
    }


# ---------------------------------------------------------------------------
# 1. Plain inflight_patches LB + RR tie-break + accounting conservation
# ---------------------------------------------------------------------------


def test_dp_dispatcher_patch_weighted_lb_and_accounting_conservation():
    async def run():
        dispatcher = _make_dispatcher(dp_size=4)
        routed_ranks: list[int] = []

        async def fake_send(_sock, _payload):
            return None

        with patch.object(encoder_runtime, "async_sock_send", fake_send):
            # Dispatch 1 heavy (10000 patches) + 4 light (1000 patches) items.
            # Heavy lands on rank 0 -> next 3 light go to ranks 1, 2, 3
            # (never rank 0 while it has 10000 inflight).
            tasks = []
            for req_id, patches in (
                ("heavy", 10000),
                ("l1", 1000),
                ("l2", 1000),
                ("l3", 1000),
                ("l4", 1000),
            ):
                t = asyncio.create_task(dispatcher.dispatch(_req(req_id, patches)))
                tasks.append((req_id, t))
                await asyncio.sleep(0)
                routed_ranks.append(dispatcher.req_id_to_rank[req_id])

            assert routed_ranks[0] == 0
            assert routed_ranks[1:4] == [1, 2, 3]
            # 5th item (l4) picks rank 1 (1000 patches, lowest + RR), not rank 0 (10000).
            assert routed_ranks[4] == 1
            assert dispatcher.inflight_patches == [10000, 2000, 1000, 1000]

            # Complete via simulated result envelopes and verify exact conservation.
            for req_id, _t in tasks:
                rank = dispatcher.req_id_to_rank[req_id]
                fut = dispatcher.pending_futures[rank].pop(req_id)
                dispatcher._release_inflight_patches(req_id)
                fut.set_result({"req_id": req_id, "_dp_type": "encode", "content": None})

            await asyncio.gather(*(t for _, t in tasks))
            assert dispatcher.inflight_patches == [0, 0, 0, 0]
            assert dispatcher.req_id_to_patches == {}

    asyncio.run(run())


def test_estimate_request_patch_count_fallbacks():
    assert estimate_request_patch_count({"patch_count": 4096}) == 4096
    assert (
        estimate_request_patch_count(
            {"mm_items": [{"expected_grid_thw": [2, 16, 16]}]}
        )
        == 512
    )
    assert estimate_request_patch_count({"mm_items": [{"bytes": b"a"}, {"bytes": b"b"}]}) == 2048
    assert estimate_request_patch_count({}) == 1024


# ---------------------------------------------------------------------------
# 2. Fixed timeout + accounting conservation across all 5 exit paths
# ---------------------------------------------------------------------------


def test_fixed_timeout_and_accounting_conservation_on_all_exit_paths():
    assert envs.SGLANG_ENCODER_ITEM_TIMEOUT_S.get() == pytest.approx(30.0)
    with envs.SGLANG_ENCODER_ITEM_TIMEOUT_S.override(25.0):
        assert compute_encoder_timeout(max_timeout=180.0) == pytest.approx(25.0)
        assert compute_encoder_timeout(max_timeout=10.0) == pytest.approx(10.0)
        assert compute_encoder_timeout(
            max_timeout=180.0, client_timeout_s=5.0
        ) == pytest.approx(6.0)
    with envs.SGLANG_ENCODER_ITEM_TIMEOUT_S.override(0.01):
        assert compute_encoder_timeout(max_timeout=180.0) == pytest.approx(0.05)

    async def run():
        dispatcher = _make_dispatcher(dp_size=2)
        with envs.SGLANG_ENCODER_ITEM_TIMEOUT_S.override(0.05):
            # Path A: send failure drops accounting.
            with patch.object(
                encoder_runtime,
                "async_sock_send",
                AsyncMock(side_effect=RuntimeError("send boom")),
            ):
                with pytest.raises(RuntimeError, match="send boom"):
                    await dispatcher.dispatch(_req("send-fail", 2048))
            assert dispatcher.inflight_patches == [0, 0]

            # Path B: timeout notifies worker and holds accounting until worker ack/completion.
            released: list[tuple[int, str]] = []
            with (
                patch.object(encoder_runtime, "async_sock_send", AsyncMock()),
                patch.object(
                    dispatcher,
                    "_release_abandoned_encode",
                    side_effect=lambda r, rid: released.append((r, rid)),
                ),
            ):
                res = await dispatcher.dispatch(_req("timeout-req", 1024, timeout_s=0.05))
            assert res["_error_code"] == int(HTTPStatus.GATEWAY_TIMEOUT)
            assert released and released[0][1] == "timeout-req"
            assert sum(dispatcher.inflight_patches) == 1024
            dispatcher._handle_result_msg(
                {"req_id": "timeout-req", "_dp_type": "encode", "content": None}
            )
            assert dispatcher.inflight_patches == [0, 0]

        with envs.SGLANG_ENCODER_ITEM_TIMEOUT_S.override(5.0):
            # Path C: explicit /release keeps load live until worker confirms cancel/completion.
            with (
                patch.object(encoder_runtime, "async_sock_send", AsyncMock()),
                patch.object(http_server, "dp_dispatcher", dispatcher),
            ):
                t_rel = asyncio.create_task(dispatcher.dispatch(_req("rel-req", 3072)))
                await asyncio.sleep(0)
                assert sum(dispatcher.inflight_patches) == 3072
                rel_resp = await http_server.handle_release_request({"req_id": "rel-req"})
                assert rel_resp.status_code == 200
                res_rel = await t_rel
                assert res_rel["_error_code"] == int(HTTPStatus.GATEWAY_TIMEOUT)
                assert dispatcher.release("unknown-id") is False
                # Duplicate /release while GPU still running must not zero accounting early.
                assert dispatcher.release("rel-req") is False
                assert sum(dispatcher.inflight_patches) == 3072
                dispatcher._handle_result_msg(
                    {
                        "req_id": "rel-req",
                        "_dp_type": encoder_runtime._DP_RELEASE_ACK,
                        "cancelled": True,
                    }
                )
            assert dispatcher.inflight_patches == [0, 0]

            # Path D: worker death zeroes rank accounting.
            with patch.object(encoder_runtime, "async_sock_send", AsyncMock()):
                t = asyncio.create_task(dispatcher.dispatch(_req("die-req", 4096, timeout_s=5.0)))
                await asyncio.sleep(0)
                rank = dispatcher.req_id_to_rank["die-req"]
                assert dispatcher.inflight_patches[rank] == 4096
                dispatcher._fail_pending_for_rank(rank, "died", "WorkerDied")
                res_die = await t
            assert res_die["_error_code"] == int(HTTPStatus.SERVICE_UNAVAILABLE)
            assert dispatcher.inflight_patches == [0, 0]

            # Path E: all workers dead returns 503 via HTTP handler (never 429).
            dispatcher._dead_ranks = {0, 1}
            with patch.object(http_server, "dp_dispatcher", dispatcher):
                resp503 = await http_server.handle_encode_request(_req("dead-req", 1024))
                assert resp503.status_code == int(HTTPStatus.SERVICE_UNAVAILABLE)

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 3. Early queued cancellation skips ViT completely in EncoderScheduler
# ---------------------------------------------------------------------------


def test_encoder_scheduler_cancel_queued_skips_vit():
    async def run():
        vit_calls: list[str] = []
        block_first = asyncio.Event()

        async def fake_batch_encode(requests, modality):
            ids = [r["req_id"] for r in requests]
            vit_calls.extend(ids)
            if "r1" in ids:
                await block_first.wait()
            return [(0, 0, 0, None, None) for _ in requests]

        enc = SimpleNamespace(
            encode_dispatch_lock=asyncio.Lock(),
            batch_encode=fake_batch_encode,
            release_request=AsyncMock(),
            abandon_request=AsyncMock(),
        )
        sched = EncoderScheduler(
            encoder=enc,
            send_sockets=[],
            max_batch_size=1,
            coalesce_same_turn=False,
            request_timeout=10.0,
        )
        sched.start()
        try:
            t1 = asyncio.create_task(sched.submit(_req("r1", 3000)))
            await asyncio.sleep(0.02)
            # r1 is now inside batch_encode; enqueue r2 and r3 (no admission rejection).
            t2 = asyncio.create_task(sched.submit(_req("r2", 2000)))
            t3 = asyncio.create_task(sched.submit(_req("r3", 4000)))
            await asyncio.sleep(0.01)
            assert sched.inflight_patches == 9000

            # Cancel queued r2 via _retire_abandoned_encode before r1 finishes.
            await _retire_abandoned_encode(enc, t2, "r2", sched=sched)
            block_first.set()
            await t1
            await t3
            with pytest.raises(EncoderCancelledError):
                await t2
            assert vit_calls == ["r1", "r3"]
            assert sched.inflight_patches == 0
        finally:
            await sched.stop()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 4. P-side attempt retry: 5xx/timeout failover, /release + stale drop,
#    400 fast-fail, unexpected 429 normalized to 503, partial item retention,
#    sibling cancel, and circuit breaker eviction/revival
# ---------------------------------------------------------------------------


def _make_mock_e_server(behavior):
    """Spawn a programmable aiohttp server returning HTTP status and/or ZMQ."""
    release_ids: list[str] = []
    encode_ids: list[str] = []

    async def handle_encode_bin(request: aiohttp.web.Request):
        body = await request.read()
        req = unpack_encode_bin(body)
        encode_ids.append(req["req_id"])
        action = await behavior(req)
        if action["status"] != 200:
            return aiohttp.web.json_response(
                {"status": "error", "message": action.get("message", "err")},
                status=action["status"],
            )
        emb: torch.Tensor = action["embedding"]
        grid = action.get("grid", [1, 2, 2])
        delay = action.get("zmq_delay", 0.0)
        if delay > 0:
            await asyncio.sleep(delay)
        meta = EmbeddingData(
            req_id=req["req_id"],
            num_parts=1,
            part_idx=0,
            grid_dim=torch.tensor([grid], dtype=torch.int64),
            modality=Modality.IMAGE,
            embedding=emb,
        )
        ctx = zmq.asyncio.Context.instance()
        push = ctx.socket(zmq.PUSH)
        push.setsockopt(zmq.LINGER, 1000)
        try:
            push.connect(f"tcp://{req['prefill_host']}:{req['embedding_port']}")
            await push.send_multipart(
                [pickle.dumps(meta.copy_without_embedding()), emb.contiguous().numpy()]
            )
        finally:
            push.close(linger=1000)
        return aiohttp.web.json_response({"status": "ok", "req_id": req["req_id"]})

    async def handle_release(request: aiohttp.web.Request):
        data = await request.json()
        release_ids.append(data["req_id"])
        return aiohttp.web.json_response({"status": "ok"})

    app = aiohttp.web.Application()
    app.router.add_post("/encode_bin", handle_encode_bin)
    app.router.add_post("/release", handle_release)
    return app, encode_ids, release_ids


def _make_bare_receiver(urls: list[str], bootstrap=None) -> MMReceiverHTTP:
    r = MMReceiverHTTP.__new__(MMReceiverHTTP)
    r.host = "127.0.0.1"
    r.encode_urls = urls
    r.bootstrap_server = bootstrap
    r.recv_timeout = 10.0
    r._active_parts = {}
    r._tokenizer_recv_socket = None
    r._tokenizer_recv_port = None
    r._tokenizer_recv_task = None
    r._http_session = None
    r._dropped_stale_embeddings = 0
    return r


def test_p_retry_on_503_timeout_stale_packet_drop_and_400_fast_fail():
    async def run():
        emb_ok = torch.full((4, 8), 7.0, dtype=torch.float32)
        emb_stale = torch.full((4, 8), -99.0, dtype=torch.float32)
        late_send_gate = asyncio.Event()

        # E1: returns 503 on "case503", unexpected 429 on "case429", stalls & sends
        # late stale packet on "casetimeout", returns 400 on "case400".
        async def e1_behavior(req):
            rid = req["req_id"]
            if "case503" in rid:
                return {"status": 503, "message": "worker unavailable"}
            if "case429" in rid:
                return {"status": 429, "message": "external proxy rate limit"}
            if "case400" in rid:
                return {"status": 400, "message": "corrupt image"}
            if "casetimeout" in rid:
                await late_send_gate.wait()
                return {"status": 200, "embedding": emb_stale}
            return {"status": 200, "embedding": emb_ok}

        # E2: fails with 429 on "case429_all", otherwise always succeeds.
        async def e2_behavior(req):
            if "case429_all" in req["req_id"]:
                return {"status": 429, "message": "external proxy rate limit"}
            return {"status": 200, "embedding": emb_ok}

        app1, e1_enc, e1_rel = _make_mock_e_server(e1_behavior)
        app2, e2_enc, _e2_rel = _make_mock_e_server(e2_behavior)
        r1 = aiohttp.web.AppRunner(app1)
        r2 = aiohttp.web.AppRunner(app2)
        await r1.setup()
        await r2.setup()
        s1 = aiohttp.web.TCPSite(r1, "127.0.0.1", 0)
        s2 = aiohttp.web.TCPSite(r2, "127.0.0.1", 0)
        await s1.start()
        await s2.start()
        url1 = f"http://127.0.0.1:{s1._server.sockets[0].getsockname()[1]}"
        url2 = f"http://127.0.0.1:{s2._server.sockets[0].getsockname()[1]}"

        # Minimal bootstrap stub tracking circuit-breaker calls.
        bootstrap = object.__new__(EncoderBootstrapServer)
        bootstrap._urls = [url1, url2]
        bootstrap._lock = threading.Lock()
        bootstrap._health_fail_counts = {}
        bootstrap._evicted_urls = {}
        bootstrap._req_fail_timestamps = {}

        receiver = _make_bare_receiver(bootstrap._urls, bootstrap=bootstrap)
        try:
            spec = EncodeItemSpec(
                item_index=0,
                modality=Modality.IMAGE,
                payload=b"img-bytes",
                expected_grid_thw=(1, 2, 2),
                patch_count=4,
            )

            # A. 503 on E1 -> fails over to E2, succeeds, and records 1 failure on E1.
            with patch(
                "sglang.srt.disaggregation.encoder.receiver.random.choice",
                side_effect=lambda seq: seq[0],
            ):
                [res503] = await receiver.encode_and_recv_items("case503", [spec])
            assert torch.equal(res503.embedding, emb_ok)
            assert any("#a0" in r for r in e1_enc)
            assert any("#a1" in r for r in e2_enc)
            assert len(bootstrap._req_fail_timestamps.get(url1, ())) == 1

            # B. Unexpected upstream 429 on all encoders is normalized to 503 (never 429)
            #    and does NOT trip the circuit breaker via record_request_failure.
            bootstrap._req_fail_timestamps.clear()
            with (
                patch(
                    "sglang.srt.disaggregation.encoder.receiver.random.choice",
                    side_effect=lambda seq: seq[0],
                ),
                pytest.raises(EncoderItemError) as exc429,
            ):
                await receiver.encode_and_recv_items("case429_all", [spec])
            assert exc429.value.status_code == int(HTTPStatus.SERVICE_UNAVAILABLE)
            assert bootstrap._req_fail_timestamps == {}

            # C. 400 on E1 -> fails immediately with 400, NO retry on E2, NO eviction.
            bootstrap._req_fail_timestamps.clear()
            e2_before = len(e2_enc)
            with (
                patch(
                    "sglang.srt.disaggregation.encoder.receiver.random.choice",
                    side_effect=lambda seq: seq[0],
                ),
                pytest.raises(EncoderItemError) as exc400,
            ):
                await receiver.encode_and_recv_items("case400", [spec])
            assert exc400.value.status_code == 400
            assert len(e2_enc) == e2_before
            assert bootstrap._req_fail_timestamps.get(url1, deque()) == deque()

            # D. Fixed timeout on E1 (#a0) -> sends POST /release to E1, retries #a1 on E2,
            #    gets emb_ok, and late #a0 packet from E1 is dropped cleanly.
            with (
                envs.SGLANG_ENCODER_ITEM_TIMEOUT_S.override(0.15),
                patch(
                    "sglang.srt.disaggregation.encoder.receiver.random.choice",
                    side_effect=lambda seq: seq[0],
                ),
            ):
                [res_to] = await receiver.encode_and_recv_items("casetimeout", [spec])
            assert torch.equal(res_to.embedding, emb_ok)
            # Release gate so E1 emits the late #a0 ZMQ packet; _recv_loop must drop it.
            late_send_gate.set()
            await asyncio.sleep(0.15)
            assert any("casetimeout:0#a0" == rid for rid in e1_rel)
            assert receiver._dropped_stale_embeddings >= 1
            assert len(bootstrap._req_fail_timestamps.get(url1, ())) == 1
        finally:
            await receiver.close_tokenizer_receiver()
            await r1.cleanup()
            await r2.cleanup()

    asyncio.run(run())


def test_p_single_encoder_503_transient_retry():
    """Single-encoder 503/504 does bounded brief-backoff retry up to MAX_RETRIES."""

    async def run():
        emb_ok = torch.full((4, 8), 3.0, dtype=torch.float32)
        calls = 0

        async def e_behavior(_req):
            nonlocal calls
            calls += 1
            if calls <= 2:
                return {"status": 503, "message": "transient"}
            return {"status": 200, "embedding": emb_ok}

        app, enc_ids, _ = _make_mock_e_server(e_behavior)
        runner = aiohttp.web.AppRunner(app)
        await runner.setup()
        site = aiohttp.web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"

        receiver = _make_bare_receiver([url])
        spec = EncodeItemSpec(
            item_index=0,
            modality=Modality.VIDEO,
            payload=b"vid",
            expected_grid_thw=(2, 2, 2),
            patch_count=8,
        )
        try:
            with (
                envs.SGLANG_ENCODER_MAX_RETRIES.override(2),
                patch(
                    "sglang.srt.disaggregation.encoder.receiver.asyncio.sleep",
                    new=AsyncMock(return_value=None),
                ),
            ):
                [res] = await receiver.encode_and_recv_items("transient", [spec])
            assert torch.equal(res.embedding, emb_ok)
            assert calls == 3
            assert "transient:0#a2" in enc_ids
        finally:
            await receiver.close_tokenizer_receiver()
            await runner.cleanup()

    asyncio.run(run())


def test_p_partial_retry_retains_succeeded_sibling_items():
    """In a 2-item MaterializeImagesReq, item 0 succeeds on first try while
    item 1 hits 503 on E1 and retries on E2; item 0 must NOT be re-encoded."""

    async def run():
        emb0 = torch.full((4, 8), 1.0, dtype=torch.float32)
        emb1 = torch.full((4, 8), 2.0, dtype=torch.float32)
        item0_calls = 0

        async def e1_behavior(req):
            nonlocal item0_calls
            if req["req_id"].startswith("req:0#"):
                item0_calls += 1
                return {"status": 200, "embedding": emb0}
            return {"status": 503, "message": "transient e1 error"}

        async def e2_behavior(req):
            nonlocal item0_calls
            if req["req_id"].startswith("req:0#"):
                item0_calls += 1
                return {"status": 200, "embedding": emb0}
            return {"status": 200, "embedding": emb1}

        app1, _, _ = _make_mock_e_server(e1_behavior)
        app2, _, _ = _make_mock_e_server(e2_behavior)
        r1 = aiohttp.web.AppRunner(app1)
        r2 = aiohttp.web.AppRunner(app2)
        await r1.setup()
        await r2.setup()
        s1 = aiohttp.web.TCPSite(r1, "127.0.0.1", 0)
        s2 = aiohttp.web.TCPSite(r2, "127.0.0.1", 0)
        await s1.start()
        await s2.start()
        url1 = f"http://127.0.0.1:{s1._server.sockets[0].getsockname()[1]}"
        url2 = f"http://127.0.0.1:{s2._server.sockets[0].getsockname()[1]}"

        receiver = _make_bare_receiver([url1, url2])
        try:
            specs = [
                EncodeItemSpec(0, Modality.IMAGE, b"a", expected_grid_thw=(1, 2, 2), patch_count=4),
                EncodeItemSpec(1, Modality.IMAGE, b"b", expected_grid_thw=(1, 2, 2), patch_count=4),
            ]
            with patch(
                "sglang.srt.disaggregation.encoder.receiver.random.choice",
                side_effect=lambda seq: seq[0],
            ):
                results = await receiver.encode_and_recv_items("req", specs)
            assert len(results) == 2
            assert torch.equal(results[0].embedding, emb0)
            assert torch.equal(results[1].embedding, emb1)
            assert item0_calls == 1
        finally:
            await receiver.close_tokenizer_receiver()
            await r1.cleanup()
            await r2.cleanup()

    asyncio.run(run())


def test_bootstrap_circuit_breaker_sliding_window_evict_and_revive():
    bootstrap = object.__new__(EncoderBootstrapServer)
    bootstrap._urls = ["http://e1:8000", "http://e2:8000"]
    bootstrap._lock = threading.Lock()
    bootstrap._health_fail_counts = {}
    bootstrap._evicted_urls = {}
    bootstrap._req_fail_timestamps = {}

    with (
        envs.SGLANG_ENCODER_FAIL_EVICT_THRESHOLD.override(3),
        envs.SGLANG_ENCODER_FAIL_EVICT_WINDOW_S.override(10.0),
    ):
        # 2 failures at t=100, then window expires at t=115 -> does not evict yet.
        assert bootstrap.record_request_failure("http://e1:8000", now=100.0) is False
        assert bootstrap.record_request_failure("http://e1:8000", now=101.0) is False
        assert bootstrap.record_request_failure("http://e1:8000", now=115.0) is False
        assert "http://e1:8000" in bootstrap._urls

        # 2 more within 10s -> hits threshold 3 -> evicted into _evicted_urls!
        assert bootstrap.record_request_failure("http://e1:8000", now=116.0) is False
        assert bootstrap.record_request_failure("http://e1:8000", now=117.0) is True
        assert "http://e1:8000" not in bootstrap._urls
        assert "http://e1:8000" in bootstrap._evicted_urls

        # Subsequent register / health revival restores it cleanly.
        bootstrap.register("http://e1:8000")
        assert "http://e1:8000" in bootstrap._urls
        assert "http://e1:8000" not in bootstrap._evicted_urls


def test_p_fail_fast_cancels_and_releases_in_flight_siblings():
    """BUG-6 regression: when encode_and_recv_items(return_exceptions=False)
    fails on one item (e.g. 400), all in-flight sibling tasks are cancelled and
    send POST /release so E does not leak inflight_patches."""

    async def run():
        sib0_started = asyncio.Event()
        sib2_started = asyncio.Event()
        unblock = asyncio.Event()

        async def e_behavior(req):
            rid = req["req_id"]
            if rid.startswith("multi:1#"):
                await asyncio.wait_for(
                    asyncio.gather(sib0_started.wait(), sib2_started.wait()),
                    timeout=2.0,
                )
                return {"status": 400, "message": "bad item 1"}
            if rid.startswith("multi:0#"):
                sib0_started.set()
            elif rid.startswith("multi:2#"):
                sib2_started.set()
            await unblock.wait()
            return {"status": 200, "embedding": torch.zeros((4, 8), dtype=torch.float32)}

        app, _, rel_ids = _make_mock_e_server(e_behavior)
        runner = aiohttp.web.AppRunner(app)
        await runner.setup()
        site = aiohttp.web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"

        receiver = _make_bare_receiver([url])
        specs = [
            EncodeItemSpec(i, Modality.IMAGE, b"img", expected_grid_thw=(1, 2, 2), patch_count=4)
            for i in range(3)
        ]
        try:
            with pytest.raises(EncoderItemError) as exc_info:
                await receiver.encode_and_recv_items("multi", specs)
            assert exc_info.value.status_code == 400
            # Wait briefly for fire-and-forget /release POSTs to land.
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and (
                "multi:0#a0" not in rel_ids or "multi:2#a0" not in rel_ids
            ):
                await asyncio.sleep(0.02)
            assert "multi:0#a0" in rel_ids
            assert "multi:2#a0" in rel_ids
            assert "multi:1#a0" not in rel_ids
        finally:
            unblock.set()
            await receiver.close_tokenizer_receiver()
            await runner.cleanup()

    asyncio.run(run())


def test_burst_queues_without_rejection_and_never_emits_429():
    """Heavy bursts queue purely with plain inflight_patches balancing on both
    DPDispatcher and EncoderScheduler, with zero admission rejections."""

    async def run():
        # 1. DPDispatcher: queue 6 * 100k = 600k patches across 2 ranks cleanly.
        dispatcher = _make_dispatcher(dp_size=2)
        with patch.object(encoder_runtime, "async_sock_send", AsyncMock()):
            tasks = []
            for i in range(6):
                rid = f"burst-{i}"
                t = asyncio.create_task(dispatcher.dispatch(_req(rid, 100000)))
                tasks.append((rid, t))
                await asyncio.sleep(0)
            assert dispatcher.inflight_patches == [300000, 300000]
            for rid, _t in tasks:
                rank = dispatcher.req_id_to_rank[rid]
                fut = dispatcher.pending_futures[rank].pop(rid)
                dispatcher._release_inflight_patches(rid)
                fut.set_result({"req_id": rid, "_dp_type": "encode", "content": None})
            await asyncio.gather(*(t for _, t in tasks))
            assert dispatcher.inflight_patches == [0, 0]
            assert dispatcher.req_id_to_patches == {}

        # 2. EncoderScheduler (single-rank mode): queue 3 * 100k = 300k patches cleanly.
        block_first = asyncio.Event()
        executed: list[str] = []

        async def fake_batch_encode(requests, modality):
            ids = [r["req_id"] for r in requests]
            executed.extend(ids)
            if "s0" in ids:
                await block_first.wait()
            return [(0, 0, 0, None, None) for _ in requests]

        enc = SimpleNamespace(
            encode_dispatch_lock=asyncio.Lock(),
            batch_encode=fake_batch_encode,
            release_request=AsyncMock(),
            abandon_request=AsyncMock(),
        )
        sched = EncoderScheduler(
            encoder=enc,
            send_sockets=[],
            max_batch_size=1,
            coalesce_same_turn=False,
            request_timeout=10.0,
        )
        sched.start()
        try:
            stasks = [
                asyncio.create_task(sched.submit(_req(f"s{i}", 100000)))
                for i in range(3)
            ]
            await asyncio.sleep(0.02)
            assert sched.inflight_patches == 300000
            block_first.set()
            await asyncio.gather(*stasks)
            assert executed == ["s0", "s1", "s2"]
            assert sched.inflight_patches == 0
        finally:
            await sched.stop()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 5. Non-blocking /health under active video encode, GPU-wedge detection,
#    DP /health singleflight + positive TTL cache, clean pending gauge, and
#    EncoderBootstrapServer startup jitter
# ---------------------------------------------------------------------------


def test_health_encode_nonblocking_under_active_video_and_catches_wedged_lock():
    """Active video encode holding encode_dispatch_lock must not stall /health,
    while a lock held past the hang budget must fail health even when
    has_pending_embeddings() is True."""

    async def run():
        video_started = asyncio.Event()
        video_release = asyncio.Event()
        dummy_calls: list[str] = []

        async def fake_encode(mm_items, modality, req_id, num_parts, part_idx, hashes=None):
            if req_id.startswith("vid-"):
                video_started.set()
                await video_release.wait()
            else:
                dummy_calls.append(req_id)
            return (0, 0, 0, None, None)

        enc = SimpleNamespace(
            encode_dispatch_lock=asyncio.Lock(),
            encode=fake_encode,
            supports_modality=lambda mod: mod == Modality.IMAGE,
            has_pending_embeddings=lambda: False,
            release_request=AsyncMock(),
        )
        sched = EncoderScheduler(
            encoder=enc,
            send_sockets=[],
            max_batch_size=1,
            coalesce_same_turn=False,
            request_timeout=30.0,
        )
        sched.start()
        try:
            # 1. Active video encode holds encode_dispatch_lock for a long duration.
            vid_task = asyncio.create_task(
                sched.submit(_req("vid-1", 60000, modality="VIDEO"))
            )
            await asyncio.wait_for(video_started.wait(), timeout=1.0)
            assert enc.encode_dispatch_lock.locked()

            t0 = time.monotonic()
            res = await _dp_worker_health_encode(enc, sched=sched)
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            assert res is None
            assert elapsed_ms < 50.0, f"health probe blocked for {elapsed_ms:.1f}ms"
            assert dummy_calls == []

            # Non-DP /health path must also return 200 immediately without blocking.
            with (
                patch.object(http_server, "dp_dispatcher", None),
                patch.object(http_server, "encoder", enc),
                patch.object(http_server, "encoder_scheduler", sched),
            ):
                t0 = time.monotonic()
                resp = await http_server.health_generate()
                elapsed_ms = (time.monotonic() - t0) * 1000.0
            assert resp.status_code == 200
            assert elapsed_ms < 50.0

            # 2. Simulate wedged GPU (lock held past budget, even with pending embeddings).
            enc.has_pending_embeddings = lambda: True
            enc._encode_lock_acquired_monotonic = time.monotonic() - 35.0
            with pytest.raises(MMError) as exc_info:
                await _dp_worker_health_encode(enc, sched=sched)
            assert exc_info.value.code == HTTPStatus.SERVICE_UNAVAILABLE

            with (
                patch.object(http_server, "dp_dispatcher", None),
                patch.object(http_server, "encoder", enc),
                patch.object(http_server, "encoder_scheduler", sched),
            ):
                resp_wedged = await http_server.health_generate()
            assert resp_wedged.status_code == 503

            # Release active video and verify idle worker runs dummy encode once.
            enc.has_pending_embeddings = lambda: False
            video_release.set()
            await vid_task
            assert not enc.encode_dispatch_lock.locked()
            assert getattr(enc, "_encode_lock_acquired_monotonic", None) is None

            # Direct _hold_encode_dispatch_lock also stamps & clears hold timestamp.
            async with _hold_encode_dispatch_lock(enc):
                assert getattr(enc, "_encode_lock_acquired_monotonic", None) is not None
                assert await _dp_worker_health_encode(enc, sched=sched) is None
            assert getattr(enc, "_encode_lock_acquired_monotonic", None) is None

            await _dp_worker_health_encode(enc, sched=sched)
            assert len(dummy_calls) == 1
            enc.release_request.assert_awaited_once_with(dummy_calls[0])
        finally:
            await sched.stop()

    asyncio.run(run())


def test_dp_health_singleflight_ttl_cache_and_instant_dead_rank_503():
    """28 concurrent /health probes coalesce into 1 broadcast + positive TTL cache,
    503 is never cached, and dead ranks immediately return 503 even within TTL."""

    async def run():
        http_server.reset_health_cache()
        broadcast_calls = 0
        broadcast_error = False
        ranks_alive = True

        class FakeDispatcher:
            inflight_patches = [0]
            pending_counts = [0]

            @property
            def all_ranks_alive(self) -> bool:
                return ranks_alive

            async def broadcast(self, req: dict, timeout: float | None = None):
                nonlocal broadcast_calls
                broadcast_calls += 1
                assert req == {"_dp_type": "health_encode"}
                await asyncio.sleep(0.03)
                if broadcast_error:
                    return [{"_error": "wedged rank"}]
                return [{"content": None}]

        fake_dp = FakeDispatcher()
        with patch.object(http_server, "dp_dispatcher", fake_dp):
            # 1. 28 concurrent callers coalesce into exactly 1 broadcast.
            resps = await asyncio.gather(
                *(http_server.health_generate() for _ in range(28))
            )
            assert all(r.status_code == 200 for r in resps)
            assert broadcast_calls == 1

            # 2. Subsequent probes within TTL hit the positive cache (still 1 broadcast).
            resps2 = await asyncio.gather(
                *(http_server.health_generate() for _ in range(10))
            )
            assert all(r.status_code == 200 for r in resps2)
            assert broadcast_calls == 1

            # 3. Dead rank immediately fails with 503 even within TTL!
            ranks_alive = False
            resp_dead = await http_server.health_generate()
            assert resp_dead.status_code == 503
            assert broadcast_calls == 1

            # 4. When ranks are alive again, prior 503 invalidated cache -> fresh probe.
            #    An error from broadcast returns 503 and is NOT cached.
            ranks_alive = True
            broadcast_error = True
            resp_err = await http_server.health_generate()
            assert resp_err.status_code == 503
            assert broadcast_calls == 2

            # Next call probes again immediately (503 was not cached) and recovers.
            broadcast_error = False
            resp_ok = await http_server.health_generate()
            assert resp_ok.status_code == 200
            assert broadcast_calls == 3

        http_server.reset_health_cache()

    asyncio.run(run())


def test_dp_dispatcher_broadcast_does_not_inflate_pending_counts_or_gauge():
    """Internal control broadcasts (health_encode) must not inflate
    pending_counts or sglang:encoder_dp_pending_requests."""

    async def run():
        dispatcher = _make_dispatcher(dp_size=4)
        gauge_values: dict[str, int] = {}

        class FakeLabelledGauge:
            def __init__(self, rank: str):
                self._rank = rank

            def set(self, val: int):
                gauge_values[self._rank] = val

        class FakeGauge:
            def labels(self, **kwargs):
                return FakeLabelledGauge(kwargs["dp_rank"])

        dispatcher.pending_gauge = FakeGauge()

        with patch.object(encoder_runtime, "async_sock_send", AsyncMock()):
            enc_task = asyncio.create_task(dispatcher.dispatch(_req("real-1", 4096)))
            await asyncio.sleep(0)
            assert dispatcher.pending_counts == [1, 0, 0, 0]

            bcast_task = asyncio.create_task(
                dispatcher.broadcast({"_dp_type": "health_encode"}, timeout=5.0)
            )
            await asyncio.sleep(0)
            # Rank 0 is actively encoding within budget so health_encode only
            # probes idle ranks 1..3 (3 broadcast futures), and pending_counts
            # excludes all control broadcasts -> stays [1, 0, 0, 0].
            assert len(dispatcher._broadcast_req_ids) == 3
            assert dispatcher.pending_counts == [1, 0, 0, 0]
            dispatcher._update_pending_gauge()
            assert gauge_values == {"0": 1, "1": 0, "2": 0, "3": 0}

            # Complete all broadcast futures + real encode via result envelopes.
            for rank in range(4):
                for key in list(dispatcher.pending_futures[rank]):
                    fut = dispatcher.pending_futures[rank].pop(key)
                    dispatcher._broadcast_req_ids.discard(key)
                    if key == "real-1":
                        dispatcher._release_inflight_patches(key)
                    fut.set_result({"req_id": key, "_dp_type": "health_encode", "content": None})
            await bcast_task
            await enc_task
            dispatcher._update_pending_gauge()
            assert dispatcher._broadcast_req_ids == set()
            assert dispatcher.pending_counts == [0, 0, 0, 0]
            assert gauge_values == {"0": 0, "1": 0, "2": 0, "3": 0}

    asyncio.run(run())


def test_bootstrap_health_check_loop_startup_jitter_and_default_timeout(monkeypatch):
    """Verify 5.0s default probe timeout, initial startup jitter, and eviction/revival."""
    monkeypatch.delenv("SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_TIMEOUT", raising=False)
    assert envs.SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_TIMEOUT.get() == pytest.approx(5.0)

    async def run():
        bs = object.__new__(EncoderBootstrapServer)
        bs._urls = ["http://e1:8000"]
        bs._lock = threading.Lock()
        bs._health_check_interval = 10.0
        bs._health_check_timeout = 5.0
        bs._evicted_ttl = 600.0
        bs._health_fail_threshold = 3
        bs._health_fail_counts = {}
        bs._evicted_urls = {}
        bs._req_fail_timestamps = {}

        sleep_calls: list[float] = []
        probe_outcomes = iter([False, False, False, True])

        async def fake_sleep(delay: float):
            sleep_calls.append(delay)
            if len(sleep_calls) > 4:
                raise asyncio.CancelledError()

        async def fake_probe(_session, _url: str) -> bool:
            return next(probe_outcomes)

        with (
            patch(
                "sglang.srt.disaggregation.encoder.receiver.random.uniform",
                return_value=3.7,
            ),
            patch(
                "sglang.srt.disaggregation.encoder.receiver.asyncio.sleep",
                side_effect=fake_sleep,
            ),
            patch.object(bs, "_probe", side_effect=fake_probe),
        ):
            with pytest.raises(asyncio.CancelledError):
                await bs._health_check_loop()

        # First sleep is the startup jitter; subsequent sleeps are the full interval.
        assert sleep_calls[:4] == [3.7, 10.0, 10.0, 10.0]
        # 3 failures evicted http://e1:8000, and the 4th probe revived it cleanly.
        assert bs.list_urls() == ["http://e1:8000"]
        assert bs._evicted_urls == {}

    asyncio.run(run())


def test_dp_dispatcher_health_skips_busy_ranks_and_detects_wedged_or_timed_out_ranks():
    """Dispatcher-level /health skips ranks actively executing encodes within
    budget (avoiding stalls behind synchronous GPU ViT forwards), refreshes
    progress on completions, immediately returns 503 if any rank stalls past
    the hang budget, and forces a real probe after a request timeout."""

    async def run():
        http_server.reset_health_cache()
        dispatcher = _make_dispatcher(dp_size=2)
        sent_sockets: list[object] = []

        async def fake_send(sock, _payload):
            sent_sockets.append(sock)

        with (
            patch.object(encoder_runtime, "async_sock_send", fake_send),
            patch.object(http_server, "dp_dispatcher", dispatcher),
        ):
            # 1. Both ranks actively encoding -> /health returns 200 immediately
            #    with ZERO health_encode messages sent to worker sockets.
            t0 = asyncio.create_task(dispatcher.dispatch(_req("vid-0", 80000, modality="VIDEO")))
            t1 = asyncio.create_task(dispatcher.dispatch(_req("vid-1", 80000, modality="VIDEO")))
            await asyncio.sleep(0)
            assert dispatcher.pending_counts == [1, 1]
            sends_before = len(sent_sockets)

            resp = await http_server.health_generate()
            assert resp.status_code == 200
            assert len(sent_sockets) == sends_before

            # 2. Simulate rank 0 stalled past hang budget -> /health returns 503 immediately.
            http_server.reset_health_cache()
            dispatcher._rank_busy_since[0] = time.monotonic() - 35.0
            probe_ranks, wedged_ranks = dispatcher.select_health_probe_ranks()
            assert wedged_ranks == [0]
            assert probe_ranks == []
            resp_wedged = await http_server.health_generate()
            assert resp_wedged.status_code == 503

            # 3. Completing a request on rank 0 via _result_listener refreshes
            #    _rank_busy_since[0] when another request is still queued there.
            t0b = asyncio.create_task(dispatcher.dispatch(_req("img-0b", 1000)))
            await asyncio.sleep(0)
            assert dispatcher.req_id_to_rank["img-0b"] == 0
            recv_mock = AsyncMock(
                side_effect=[
                    {"req_id": "vid-0", "_dp_type": "encode", "content": None},
                    asyncio.CancelledError(),
                ]
            )
            with patch.object(encoder_runtime, "async_sock_recv", recv_mock):
                listener = asyncio.create_task(dispatcher._result_listener())
                await asyncio.wait_for(t0, timeout=1.0)
                with pytest.raises(asyncio.CancelledError):
                    await listener
            assert dispatcher._rank_busy_since[0] is not None
            assert (time.monotonic() - dispatcher._rank_busy_since[0]) < 1.0
            assert dispatcher.select_health_probe_ranks() == ([], [])

            # Clean up remaining in-flight tasks.
            for rid in ("vid-1", "img-0b"):
                r = dispatcher.req_id_to_rank[rid]
                fut = dispatcher.pending_futures[r].pop(rid)
                dispatcher._release_inflight_patches(rid)
                dispatcher._rank_busy_since[r] = None
                fut.set_result({"req_id": rid, "_dp_type": "encode", "content": None})
            await asyncio.gather(t1, t0b)

            # 4. A request timeout on a rank marks it in _rank_needs_health_probe
            #    so select_health_probe_ranks() requires a real probe even if busy.
            with envs.SGLANG_ENCODER_ITEM_TIMEOUT_S.override(0.05):
                res_to = await dispatcher.dispatch(_req("hang-req", 5000, timeout_s=0.05))
            assert res_to["_error_code"] == int(HTTPStatus.GATEWAY_TIMEOUT)
            assert len(dispatcher._rank_needs_health_probe) == 1
            timed_out_rank = next(iter(dispatcher._rank_needs_health_probe))
            # Even with a fresh user request pending on timed_out_rank, it MUST be probed.
            dispatcher.pending_futures[timed_out_rank]["after-to"] = (
                asyncio.get_running_loop().create_future()
            )
            dispatcher._rank_busy_since[timed_out_rank] = time.monotonic()
            probe_ranks, wedged_ranks = dispatcher.select_health_probe_ranks()
            assert timed_out_rank in probe_ranks
            assert wedged_ranks == []

        http_server.reset_health_cache()

    asyncio.run(run())


def test_dp_timeout_rank_deprioritization():
    dispatcher = _make_dispatcher(dp_size=2)
    dispatcher._rank_needs_health_probe.add(0)
    assert dispatcher._select_rank() == 1


def test_receiver_routes_to_least_inflight_encoder_url():
    async def run():
        receiver = _make_bare_receiver(["http://e1:8000", "http://e2:8000"])
        receiver._inflight_patches_by_url = {"http://e1:8000": 90000}
        chosen = []

        async def fake_dispatch(
            url,
            part_req_id,
            spec,
            embedding_port,
            timeout_s,
            *,
            media_proc_cfg_hash=None,
            time_stats_json=None,
        ):
            chosen.append(url)
            return EncodedItemResult(
                item_index=spec.item_index,
                embedding=torch.zeros(1, 2),
                grid_thw=(1, 2, 2),
                modality=Modality.IMAGE,
            )

        try:
            spec = EncodeItemSpec(
                item_index=0,
                modality=Modality.IMAGE,
                payload=b"img",
                expected_grid_thw=(1, 2, 2),
                patch_count=4,
            )
            with patch.object(receiver, "_dispatch_and_wait_item", side_effect=fake_dispatch):
                await receiver.encode_and_recv_items("lb-req", [spec])
            assert chosen == ["http://e2:8000"]
            assert receiver._inflight_patches_by_url == {"http://e1:8000": 90000}
        finally:
            await receiver.close_tokenizer_receiver()

    asyncio.run(run())


def test_bootstrap_static_urls_exempt_from_evicted_ttl():
    """Static --encoder-urls never expire from _evicted_urls, while dynamic ones do."""

    async def run():
        bs = object.__new__(EncoderBootstrapServer)
        bs._urls = []
        bs._static_urls = {"http://static-e:8000"}
        bs._lock = threading.Lock()
        bs._health_check_interval = 10.0
        bs._health_check_timeout = 5.0
        bs._evicted_ttl = 600.0
        bs._health_fail_threshold = 3
        bs._health_fail_counts = {}
        bs._evicted_urls = {
            "http://static-e:8000": 0.0,
            "http://dyn-e:8000": 0.0,
        }
        bs._req_fail_timestamps = {}

        sleep_calls = 0

        async def fake_sleep(_delay: float):
            nonlocal sleep_calls
            sleep_calls += 1
            if sleep_calls > 1:
                raise asyncio.CancelledError()

        async def fake_probe(_session, url: str) -> bool:
            return url == "http://static-e:8000"

        with (
            patch(
                "sglang.srt.disaggregation.encoder.receiver.random.uniform",
                return_value=0.0,
            ),
            patch(
                "sglang.srt.disaggregation.encoder.receiver.asyncio.sleep",
                side_effect=fake_sleep,
            ),
            patch.object(bs, "_probe", side_effect=fake_probe),
            patch(
                "sglang.srt.disaggregation.encoder.receiver.time.time",
                return_value=1000.0,
            ),
        ):
            with pytest.raises(asyncio.CancelledError):
                await bs._health_check_loop()

        # Dynamic URL was permanently dropped; static URL stayed and revived.
        assert "http://dyn-e:8000" not in bs._evicted_urls
        assert bs.list_urls() == ["http://static-e:8000"]

    asyncio.run(run())


def test_bootstrap_heartbeat_registration_and_eviction_guard():
    """Verify heartbeat=True keeps restarted P updated without reviving evicted E,
    and _register_encoder_url_with_bootstrap keeps retrying past failures."""
    # 1. Bootstrap server register(heartbeat=...) semantics.
    bs = object.__new__(EncoderBootstrapServer)
    bs._urls = []
    bs._static_urls = set()
    bs._lock = threading.Lock()
    bs._health_fail_counts = {}
    bs._evicted_urls = {"http://e-evicted:8000": 100.0}
    bs._req_fail_timestamps = {}

    # Heartbeat must not revive a health-evicted encoder.
    assert bs.register("http://e-evicted:8000", heartbeat=True) is False
    assert bs.list_urls() == []
    assert "http://e-evicted:8000" in bs._evicted_urls

    # Heartbeat registers unknown URL (e.g. after P restarts).
    assert bs.register("http://e-new:8000", heartbeat=True) is True
    assert bs.list_urls() == ["http://e-new:8000"]

    # Non-heartbeat registration (fresh E startup) still admits immediately.
    assert bs.register("http://e-evicted:8000", heartbeat=False) is True
    assert "http://e-evicted:8000" in bs.list_urls()

    # 2. Encoder background registration thread retries persistently and switches to heartbeat.
    calls: list[dict] = []
    sent_heartbeat = threading.Event()

    def fake_post(url, json, timeout):
        calls.append({"url": url, "json": dict(json)})
        # Fail first 2 attempts, succeed on 3rd (initial) and 4th (heartbeat).
        if len(calls) <= 2:
            raise ConnectionError("P still starting")
        if json.get("heartbeat"):
            sent_heartbeat.set()
        return SimpleNamespace(status_code=200, text="OK")

    disagg_cfg = SimpleNamespace(encoder_register_urls=["http://p1:8997/"])
    serving_cfg = SimpleNamespace(host="10.0.0.2", port=8100, ssl_certfile=None)
    try:
        with (
            patch.object(http_server, "get_disagg", return_value=disagg_cfg),
            patch.object(http_server, "get_serving", return_value=serving_cfg),
            patch.object(http_server.http_requests, "post", side_effect=fake_post),
        ):
            http_server._register_encoder_url_with_bootstrap(
                retry_interval=0.01,
                max_retry_interval=0.02,
                heartbeat_interval=0.01,
                request_timeout=1.0,
            )
            assert sent_heartbeat.wait(timeout=2.0)
    finally:
        if http_server._register_stop_event is not None:
            http_server._register_stop_event.set()
        if http_server._register_thread is not None:
            http_server._register_thread.join(timeout=1.0)
        http_server._register_stop_event = None
        http_server._register_thread = None

    assert len(calls) >= 4
    assert calls[0]["url"] == "http://p1:8997/register_encoder_url"
    assert calls[2]["json"] == {"url": "http://10.0.0.2:8100"}
    assert calls[3]["json"] == {"url": "http://10.0.0.2:8100", "heartbeat": True}


def test_dp_release_holds_load_and_health_skip_until_worker_ack_or_completion():
    from sglang.srt.managers.io_struct import unwrap_from_pickle

    async def run():
        dispatcher = _make_dispatcher(dp_size=2)
        push_gate = asyncio.Event()
        sent_order: list[tuple[object, str]] = []

        async def _fake_send(sock, payload):
            msg = unwrap_from_pickle(payload)
            dp_type = msg.get("_dp_type", "encode")
            if sock is dispatcher.dispatch_sockets[0]:
                await push_gate.wait()
            sent_order.append((sock, dp_type))

        with patch.object(encoder_runtime, "async_sock_send", side_effect=_fake_send):
            t1 = asyncio.create_task(dispatcher.dispatch(_req("gpu-busy", 50000)))
            await asyncio.sleep(0)
            # /release arrives while encode is still being pushed on dispatch_sockets[0].
            assert dispatcher.release("gpu-busy") is True
            res = await t1
            assert res["_error_code"] == int(HTTPStatus.GATEWAY_TIMEOUT)
            await asyncio.sleep(0.01)
            # Release notification must not overtake the in-flight encode push.
            assert sent_order == []
            push_gate.set()
            await asyncio.sleep(0.02)
            assert [t for _, t in sent_order] == [
                "encode",
                encoder_runtime._DP_RELEASE_AFTER_ENCODE,
            ]

        # While GPU is still running the abandoned encode, rank 0 keeps its
        # inflight_patches and is skipped by select_health_probe_ranks().
        assert dispatcher.inflight_patches == [50000, 0]
        assert dispatcher._rank_busy_since[0] is not None
        probe_ranks, wedged_ranks = dispatcher.select_health_probe_ranks()
        assert probe_ranks == [1]
        assert wedged_ranks == []
        # Next dispatch steers to idle rank 1 instead of busy rank 0.
        assert dispatcher._select_rank() == 1

        # Once the worker completes the GPU forward, accounting clears cleanly.
        dispatcher._handle_result_msg(
            {"req_id": "gpu-busy", "_dp_type": "encode", "content": None}
        )
        assert dispatcher.inflight_patches == [0, 0]
        assert dispatcher._rank_busy_since[0] is None
        probe_ranks, wedged_ranks = dispatcher.select_health_probe_ranks()
        assert probe_ranks == [0, 1]
        assert wedged_ranks == []

    asyncio.run(run())


def test_dp_worker_release_tracker_no_abandoned_req_ids_leak():
    """Late /release after encode completion and pre-release overtaking recv_sock
    must not leak req_ids into enc.abandoned_req_ids."""

    async def run():
        enc = SimpleNamespace(
            abandoned_req_ids=set(),
            released=[],
        )

        async def _abandon(req_id: str) -> None:
            enc.abandoned_req_ids.add(req_id)

        async def _release(req_id: str) -> None:
            enc.released.append(req_id)

        def _clear(req_id: str) -> None:
            enc.abandoned_req_ids.discard(req_id)

        enc.abandon_request = _abandon
        enc.release_request = _release
        enc.clear_abandoned_request = _clear

        acks: list[tuple[str, bool]] = []

        async def _send_ack(req_id: str, *, cancelled: bool) -> None:
            acks.append((req_id, cancelled))

        tracker = encoder_runtime._DPWorkerReleaseTracker(enc, None, _send_ack)

        # 1. Late /release after encode_task finished and popped from encode_tasks.
        done_task = asyncio.create_task(asyncio.sleep(0))
        tracker.register_encode_task("done-req", done_task)
        await done_task
        await asyncio.sleep(0)
        assert "done-req" not in tracker.encode_tasks
        assert "done-req" in tracker.completed_req_ids

        await tracker.handle_release("done-req")
        assert "done-req" not in enc.abandoned_req_ids
        assert "done-req" in enc.released
        assert acks == [("done-req", False)]

        # 2. /release overtakes encode envelope across independent ZMQ sockets.
        await tracker.handle_release("overtaken-req")
        assert "overtaken-req" not in enc.abandoned_req_ids
        assert "overtaken-req" in tracker.pre_released_req_ids
        assert tracker.consume_pre_released("overtaken-req") is True
        assert "overtaken-req" not in tracker.pre_released_req_ids
        assert "overtaken-req" not in enc.abandoned_req_ids

        # 3. Active encode_task is marked abandoned and cleared when task exits.
        gate = asyncio.Event()
        active_task = asyncio.create_task(gate.wait())
        tracker.register_encode_task("active-req", active_task)
        await tracker.handle_release("active-req")
        assert "active-req" in enc.abandoned_req_ids
        gate.set()
        await active_task
        await asyncio.sleep(0)
        assert "active-req" not in enc.abandoned_req_ids

    asyncio.run(run())
