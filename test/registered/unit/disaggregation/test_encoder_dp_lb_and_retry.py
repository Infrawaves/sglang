"""Phase 2 unit tests: plain inflight-patch LB, fixed per-item timeout,
early queued cancellation, /release, attempt-numbered retry, stale ZMQ drop,
and EncoderBootstrapServer request-level circuit breaker.
"""

from __future__ import annotations

import asyncio
import json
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
    _DP_RELEASE_ACK,
    _DPWorkerReleaseTracker,
    _dp_worker_handle_request,
    _dp_worker_health_encode,
    _hold_encode_dispatch_lock,
    _retire_abandoned_encode,
    compute_encoder_timeout,
    estimate_request_patch_count,
)
from sglang.srt.disaggregation.encoder.server import EncoderCancelledError, MMError
from sglang.srt.disaggregation.encoder.wire import unpack_encode_bin
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import unwrap_from_pickle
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
                {
                    "_dp_generation": dispatcher.req_id_to_patches[
                        "timeout-req"
                    ].generation,
                    "req_id": "timeout-req",
                    "_dp_type": "encode",
                    "content": None,
                }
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
                        "_dp_generation": dispatcher.req_id_to_patches[
                            "rel-req"
                        ].generation,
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
        if isinstance(action, aiohttp.web.Response):
            return action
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


@pytest.mark.parametrize("corrupt_body", [False, True])
def test_p_single_encoder_503_transient_retry(corrupt_body):
    """Single-encoder 503/504 does bounded brief-backoff retry up to MAX_RETRIES."""

    async def run():
        emb_ok = torch.full((4, 8), 3.0, dtype=torch.float32)
        calls = 0

        async def e_behavior(_req):
            nonlocal calls
            calls += 1
            if calls <= 2:
                if corrupt_body:
                    return aiohttp.web.Response(status=503, body=b"\xff")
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
        bs._static_urls = {"http://e1:8000"}
        bs._lock = threading.Lock()
        bs._health_check_interval = 10.0
        bs._health_check_timeout = 5.0
        bs._evicted_ttl = 600.0
        bs._health_fail_threshold = 3
        bs._health_fail_counts = {}
        bs._evicted_urls = {}
        bs._req_fail_timestamps = {}

        wait_timeouts: list[float] = []
        probe_outcomes = iter([False, False, False, True])

        async def fake_wait_for(coro, timeout: float):
            coro.close()
            wait_timeouts.append(timeout)
            if len(wait_timeouts) > 4:
                raise asyncio.CancelledError()
            raise asyncio.TimeoutError()

        async def fake_probe(_session, _url: str) -> bool:
            return next(probe_outcomes)

        with (
            patch(
                "sglang.srt.disaggregation.encoder.receiver.random.uniform",
                return_value=3.7,
            ),
            patch(
                "sglang.srt.disaggregation.encoder.receiver.asyncio.wait_for",
                side_effect=fake_wait_for,
            ),
            patch.object(bs, "_probe", side_effect=fake_probe),
        ):
            with pytest.raises(asyncio.CancelledError):
                await bs._health_check_loop()

        # First wait is the startup jitter; subsequent waits are the full interval.
        assert wait_timeouts[:4] == [3.7, 10.0, 10.0, 10.0]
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
        health_probe_sockets: list[object] = []

        async def fake_send(sock, _payload):
            sent_sockets.append(sock)
            msg = unwrap_from_pickle(_payload)
            if isinstance(msg, dict) and msg.get("_dp_type") == "health_encode":
                health_probe_sockets.append(sock)

        with (
            patch.object(encoder_runtime, "async_sock_send", fake_send),
            patch.object(http_server, "dp_dispatcher", dispatcher),
        ):
            # 1. Both ranks actively encoding -> /health returns 200 immediately
            #    with ZERO health_encode messages sent to worker sockets.
            t0 = asyncio.create_task(dispatcher.dispatch(_req("vid-0", 80000, modality="VIDEO")))
            t1 = asyncio.create_task(dispatcher.dispatch(_req("vid-1", 80000, modality="VIDEO")))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert dispatcher.pending_counts == [1, 1]
            probes_before = len(health_probe_sockets)

            resp = await http_server.health_generate()
            assert resp.status_code == 200
            assert len(health_probe_sockets) == probes_before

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
                    {
                        "req_id": "vid-0",
                        "_dp_generation": dispatcher.req_id_to_patches[
                            "vid-0"
                        ].generation,
                        "_dp_type": "encode",
                        "content": None,
                    },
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

        wait_calls = 0

        async def fake_wait_for(coro, timeout: float):
            nonlocal wait_calls
            coro.close()
            wait_calls += 1
            if wait_calls > 1:
                raise asyncio.CancelledError()
            raise asyncio.TimeoutError()

        async def fake_probe(_session, url: str) -> bool:
            return url == "http://static-e:8000"

        with (
            patch(
                "sglang.srt.disaggregation.encoder.receiver.random.uniform",
                return_value=0.0,
            ),
            patch(
                "sglang.srt.disaggregation.encoder.receiver.asyncio.wait_for",
                side_effect=fake_wait_for,
            ),
            patch.object(bs, "_probe", side_effect=fake_probe),
            patch(
                "sglang.srt.disaggregation.encoder.receiver.time.monotonic",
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
            {
                "_dp_generation": dispatcher.req_id_to_patches["gpu-busy"].generation,
                "req_id": "gpu-busy",
                "_dp_type": "encode",
                "content": None,
            }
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

        async def _send_ack(req_id: str, *, generation, cancelled: bool) -> None:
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


def test_dp_dispatch_blocked_rank_does_not_block_other_rank_or_hang_push():
    """#04: A blocked PUSH on rank 0 must not block rank 1 dispatch or push timeout."""

    async def run():
        dispatcher = _make_dispatcher(dp_size=2)
        gate0 = asyncio.Event()

        async def _fake_send(sock, _payload):
            if sock is dispatcher.dispatch_sockets[0]:
                await gate0.wait()

        with (
            patch.object(encoder_runtime, "async_sock_send", side_effect=_fake_send),
            patch.object(encoder_runtime.server_module, "ENCODER_REQ_TIMEOUT", 0.15),
        ):
            t0 = asyncio.create_task(
                dispatcher.dispatch(_req("r0-stuck", 1024, timeout_s=0.15))
            )
            await asyncio.sleep(0.01)

            # Rank 1 must dispatch & complete without waiting for rank 0's PUSH.
            t1 = asyncio.create_task(
                dispatcher.dispatch(_req("r1-fast", 1024, timeout_s=2.0))
            )
            await asyncio.sleep(0.01)
            dispatcher._handle_result_msg(
                {
                    "_dp_generation": dispatcher.req_id_to_patches[
                        "r1-fast"
                    ].generation,
                    "req_id": "r1-fast",
                    "_dp_type": "encode",
                    "content": {"ok": True},
                }
            )
            res1 = await asyncio.wait_for(t1, timeout=0.5)
            assert res1["content"] == {"ok": True}

            # Rank 0 times out within eff_timeout even though PUSH never returned,
            # and its inflight patch load clears because nothing reached rank 0.
            res0 = await asyncio.wait_for(t0, timeout=0.5)
            assert res0["_error_code"] == int(HTTPStatus.GATEWAY_TIMEOUT)
            await asyncio.sleep(0.02)
            assert dispatcher.inflight_patches == [0, 0]

    asyncio.run(run())


def test_tokenizer_recv_socket_fatal_error_rebinds_port_and_skips_breaker():
    """#05: Local ZMQ PULL error refreshes port on retry and avoids penalizing E."""

    async def run():
        receiver = object.__new__(MMReceiverHTTP)
        receiver.host = "127.0.0.1"
        receiver.encode_urls = ["http://e1:8000"]
        receiver.bootstrap_server = None
        receiver.router_url = None
        receiver.recv_timeout = 10.0

        ports = iter([1234, 5678])
        seen_ports: list[int] = []

        def fake_ensure() -> int:
            port = next(ports)
            receiver._tokenizer_recv_port = port
            receiver._tokenizer_recv_socket = object()
            receiver._tokenizer_recv_task = None
            return port

        receiver._ensure_tokenizer_recv_loop = fake_ensure

        bs = object.__new__(EncoderBootstrapServer)
        bs._urls = ["http://e1:8000"]
        bs._lock = threading.Lock()
        bs._req_fail_timestamps = {}
        bs._health_fail_counts = {}
        bs._evicted_urls = {}
        bs.record_request_failure = lambda url: bs._req_fail_timestamps.setdefault(
            url, deque()
        ).append(time.monotonic())
        bs.record_request_success = lambda _url: None
        receiver.bootstrap_server = bs

        async def fake_dispatch(url, part_req_id, spec, embedding_port, timeout_s, **_kw):
            seen_ports.append(embedding_port)
            if embedding_port == 1234:
                receiver._tokenizer_recv_port = None
                receiver._tokenizer_recv_socket = None
                raise EncoderItemError(
                    "Tokenizer ZMQ receiver socket failed",
                    int(HTTPStatus.BAD_GATEWAY),
                    is_local_transport_error=True,
                )
            return EncodedItemResult(
                item_index=spec.item_index,
                embedding=torch.ones(2, 8),
                grid_thw=(1, 2, 2),
                modality=Modality.IMAGE,
            )

        receiver._dispatch_and_wait_item = fake_dispatch
        receiver._fire_and_forget_release = lambda *_a, **_kw: None

        spec = EncodeItemSpec(
            item_index=0, payload=b"img", modality=Modality.IMAGE, patch_count=16
        )
        with envs.SGLANG_ENCODER_MAX_RETRIES.override(1):
            [res] = await receiver.encode_and_recv_items("local-zmq-retry", [spec])
        assert res.embedding.shape == (2, 8)
        assert seen_ports == [1234, 5678]
        assert bs._req_fail_timestamps == {}

    asyncio.run(run())


def test_bootstrap_k8s_urls_exempt_from_evicted_ttl():
    """#06: Ready K8s URLs stay in _evicted_urls past _evicted_ttl and revive."""

    async def run():
        bs = object.__new__(EncoderBootstrapServer)
        bs._urls = []
        bs._static_urls = set()
        bs._k8s_urls = {"http://k8s-e:8000": "uid-same"}
        bs._lock = threading.Lock()
        bs._health_check_interval = 10.0
        bs._health_check_timeout = 5.0
        bs._evicted_ttl = 600.0
        bs._health_fail_threshold = 3
        bs._health_fail_counts = {}
        bs._evicted_urls = {
            "http://k8s-e:8000": 0.0,
            "http://dyn-e:8000": 0.0,
        }
        bs._req_fail_timestamps = {}

        wait_calls = 0

        async def fake_wait_for(coro, timeout: float):
            nonlocal wait_calls
            coro.close()
            wait_calls += 1
            if wait_calls > 1:
                raise asyncio.CancelledError()
            raise asyncio.TimeoutError()

        async def fake_probe(_session, url: str) -> bool:
            return url == "http://k8s-e:8000"

        with (
            patch(
                "sglang.srt.disaggregation.encoder.receiver.random.uniform",
                return_value=0.0,
            ),
            patch(
                "sglang.srt.disaggregation.encoder.receiver.asyncio.wait_for",
                side_effect=fake_wait_for,
            ),
            patch.object(bs, "_probe", side_effect=fake_probe),
            patch(
                "sglang.srt.disaggregation.encoder.receiver.time.monotonic",
                return_value=1000.0,
            ),
        ):
            with pytest.raises(asyncio.CancelledError):
                await bs._health_check_loop()

        assert "http://dyn-e:8000" not in bs._evicted_urls
        assert bs.list_urls() == ["http://k8s-e:8000"]

    asyncio.run(run())


def test_bootstrap_heartbeat_preserves_active_url_failure_counters():
    """#07: heartbeat=True on an active URL must not clear health/request failures."""
    bs = object.__new__(EncoderBootstrapServer)
    bs._urls = ["http://e1:8000"]
    bs._static_urls = set()
    bs._lock = threading.Lock()
    bs._health_fail_counts = {"http://e1:8000": 2}
    bs._evicted_urls = {}
    bs._req_fail_timestamps = {"http://e1:8000": deque([1.0, 2.0])}

    assert bs.register("http://e1:8000", heartbeat=True) is False
    assert bs._health_fail_counts["http://e1:8000"] == 2
    assert list(bs._req_fail_timestamps["http://e1:8000"]) == [1.0, 2.0]


def test_validate_encode_request_rejects_backend_port_mismatch():
    """#10: validate_encode_request rejects mismatched P/E embedding_port early."""
    req_tok = _req("r-tok", 64, embedding_port=5555)
    err = encoder_runtime.validate_encode_request(
        req_tok, transfer_backend="zmq_to_scheduler"
    )
    assert err is not None and "zmq_to_tokenizer" in err

    req_sched_list = _req("r-list", 64, embedding_port=[5555, 5556])
    err2 = encoder_runtime.validate_encode_request(
        req_sched_list, transfer_backend="zmq_to_tokenizer"
    )
    assert err2 is not None and "zmq_to_tokenizer" in err2

    req_sched_none = _req("r-none", 64, embedding_port=None)
    err3 = encoder_runtime.validate_encode_request(
        req_sched_none, transfer_backend="zmq_to_tokenizer"
    )
    assert err3 is not None and "zmq_to_tokenizer" in err3

    assert (
        encoder_runtime.validate_encode_request(
            req_tok, transfer_backend="zmq_to_tokenizer"
        )
        is None
    )


def test_legacy_recv_mm_data_allocates_from_router_when_no_static_urls():
    """#11: Legacy recv_mm_data queries router_url when encode_urls is empty."""

    async def run():
        receiver = object.__new__(MMReceiverHTTP)
        receiver.host = "127.0.0.1"
        receiver.encode_urls = []
        receiver.bootstrap_server = None
        receiver.router_url = "http://router:9000"
        receiver.recv_timeout = 5.0
        receiver.context = object()

        allocate_calls = []
        encoded_urls = []
        outcomes = []

        async def fake_allocate(req_id, patch_count, timeout_s, exclude, **kw):
            allocate_calls.append((req_id, patch_count))
            return {"encoder_url": "http://e-router-picked:8000"}

        async def fake_encode(req_id, mm_data, embedding_port, endpoint, **kw):
            encoded_urls.append(kw.get("encode_urls"))
            return None

        async def fake_recv(req_id, sock, mm_processor, prompt):
            return "legacy-mm-inputs"

        receiver._router_allocate = fake_allocate
        receiver._extract_url_data = lambda _obj: [{"url": "a", "modality": Modality.IMAGE}]
        receiver.encode = fake_encode
        receiver._recv_mm_data = fake_recv
        receiver._fire_and_forget_router_outcome = (
            lambda url, outcome: outcomes.append((url, outcome))
        )

        class DummySock:
            def close(self, linger=0):
                pass

        with patch(
            "sglang.srt.disaggregation.encoder.receiver.get_zmq_socket_on_host",
            return_value=(7777, DummySock()),
        ):
            res = await receiver.recv_mm_data(
                SimpleNamespace(rid="legacy-rid"), None, [1, 2, 3]
            )

        assert res == "legacy-mm-inputs"
        assert len(allocate_calls) == 1
        assert encoded_urls == [["http://e-router-picked:8000"]]
        assert outcomes == [("http://e-router-picked:8000", "success")]

    asyncio.run(run())


def test_encode_and_recv_items_rejects_wrong_embedding_width_before_success():
    """#12: Wrong embedding width triggers retry/failover instead of breaker success."""

    async def run():
        receiver = object.__new__(MMReceiverHTTP)
        receiver.host = "127.0.0.1"
        receiver.encode_urls = ["http://e1:8000", "http://e2:8000"]
        receiver.router_url = None
        receiver.recv_timeout = 10.0
        receiver._ensure_tokenizer_recv_loop = lambda: 9001
        receiver._fire_and_forget_release = lambda *_a, **_kw: None

        bs = object.__new__(EncoderBootstrapServer)
        bs._urls = ["http://e1:8000", "http://e2:8000"]
        bs._static_urls = set(bs._urls)
        bs._lock = threading.Lock()
        bs._req_fail_timestamps = {}
        bs._health_fail_counts = {}
        bs._evicted_urls = {}
        successes = []
        failures = []
        bs.record_request_success = lambda url: successes.append(url)
        bs.record_request_failure = lambda url: failures.append(url)
        receiver.bootstrap_server = bs

        async def fake_dispatch(url, part_req_id, spec, embedding_port, timeout_s, **_kw):
            width = 8 if "e1" in url else 16
            return EncodedItemResult(
                item_index=spec.item_index,
                embedding=torch.ones(2, width),
                grid_thw=(1, 2, 2),
                modality=Modality.IMAGE,
            )

        receiver._dispatch_and_wait_item = fake_dispatch

        spec = EncodeItemSpec(
            item_index=0, payload=b"img", modality=Modality.IMAGE, patch_count=16
        )
        with (
            envs.SGLANG_ENCODER_MAX_RETRIES.override(2),
            patch(
                "sglang.srt.disaggregation.encoder.receiver.random.choice",
                side_effect=lambda seq: seq[0],
            ),
        ):
            [res] = await receiver.encode_and_recv_items(
                "width-check", [spec], expected_embedding_dim=16
            )

        assert res.embedding.shape == (2, 16)
        assert failures == ["http://e1:8000"]
        assert successes == ["http://e2:8000"]

    asyncio.run(run())


def test_dp_broadcast_bounds_blocked_rank_send_and_completes_other_rank():
    """R04: Blocked PUSH on rank 0 must not hang broadcast() or stall rank 1."""

    async def run():
        dispatcher = _make_dispatcher(dp_size=2)
        gate0 = asyncio.Event()

        async def _fake_send(sock, payload):
            if sock is dispatcher.dispatch_sockets[0]:
                await gate0.wait()
                return
            msg = unwrap_from_pickle(payload)
            dispatcher._handle_result_msg(
                {"req_id": msg["req_id"], "_dp_type": "health_encode", "content": {"ok": True}}
            )

        with patch.object(encoder_runtime, "async_sock_send", side_effect=_fake_send):
            results = await asyncio.wait_for(
                dispatcher.broadcast({"_dp_type": "health_encode"}, timeout=0.1),
                timeout=0.5,
            )
            gate0.set()
            await asyncio.sleep(0)
        assert len(results) == 2
        assert sum(1 for r in results if r.get("_error_code") == int(HTTPStatus.GATEWAY_TIMEOUT)) == 1
        assert sum(1 for r in results if r.get("content") == {"ok": True}) == 1
        assert dispatcher.pending_futures[0] == {}
        assert dispatcher.pending_futures[1] == {}

    asyncio.run(run())


def test_legacy_recv_mm_data_prefers_router_and_skips_4xx_429_failure_reports():
    """R03/R07: Legacy recv_mm_data tries router even with static URLs and ignores 400/422/429/421."""
    from sglang.srt.managers.io_struct import EncoderDispatchErrorReq

    async def run():
        for status in (400, 422, 429, 421, 503):
            receiver = object.__new__(MMReceiverHTTP)
            receiver.host = "127.0.0.1"
            receiver.encode_urls = ["http://evicted-static:8000"]
            receiver._local_evicted_urls = {"http://evicted-static:8000": 1.0}
            receiver.bootstrap_server = None
            receiver.router_url = "http://router:9000"
            receiver.recv_timeout = 5.0
            receiver.context = object()
            outcomes = []
            encoded_urls = []

            async def fake_allocate(req_id, patch_count, timeout_s, exclude, **kw):
                return {"encoder_url": "http://e-router:8000"}

            async def fake_encode(req_id, mm_data, embedding_port, endpoint, **kw):
                encoded_urls.append(kw.get("encode_urls"))
                return EncoderDispatchErrorReq(
                    rid=req_id, error_msg="err", error_code=status
                )

            async def fake_recv(req_id, sock, mm_processor, prompt):
                await asyncio.sleep(0.05)
                return None

            receiver._router_allocate = fake_allocate
            receiver._extract_url_data = lambda _obj: [{"url": "a", "modality": Modality.IMAGE}]
            receiver.encode = fake_encode
            receiver._recv_mm_data = fake_recv
            receiver._fire_and_forget_router_outcome = (
                lambda url, outcome, _o=outcomes: _o.append((url, outcome))
            )

            class DummySock:
                def close(self, linger=0):
                    pass

            with patch(
                "sglang.srt.disaggregation.encoder.receiver.get_zmq_socket_on_host",
                return_value=(7777, DummySock()),
            ):
                res = await receiver.recv_mm_data(
                    SimpleNamespace(rid=f"r-{status}"), None, [1, 2, 3]
                )
            assert res is None
            assert encoded_urls == [["http://e-router:8000"]]
            if status == 503:
                assert outcomes == [("http://e-router:8000", "failure")]
            else:
                assert outcomes == []

    asyncio.run(run())


def test_encode_and_recv_items_fails_over_on_421_backend_mismatch():
    """R06: HTTP 421 backend mismatch fails over without penalizing E."""

    async def run():
        receiver = object.__new__(MMReceiverHTTP)
        receiver.host = "127.0.0.1"
        receiver.encode_urls = ["http://e-sched:8000", "http://e-tok:8000"]
        receiver.router_url = None
        receiver.recv_timeout = 10.0
        receiver._ensure_tokenizer_recv_loop = lambda: 9001
        receiver._fire_and_forget_router_outcome = lambda *_a, **_kw: None
        receiver._fire_and_forget_release = lambda *_a, **_kw: None

        bs = object.__new__(EncoderBootstrapServer)
        bs._urls = ["http://e-sched:8000", "http://e-tok:8000"]
        bs._static_urls = set(bs._urls)
        bs._lock = threading.Lock()
        bs._req_fail_timestamps = {}
        bs._health_fail_counts = {}
        bs._evicted_urls = {}
        failures = []
        successes = []
        bs.record_request_failure = lambda url: failures.append(url)
        bs.record_request_success = lambda url: successes.append(url)
        receiver.bootstrap_server = bs

        async def fake_dispatch(url, part_req_id, spec, embedding_port, timeout_s, **_kw):
            if "e-sched" in url:
                raise EncoderItemError(
                    "backend mismatch", int(HTTPStatus.MISDIRECTED_REQUEST)
                )
            return EncodedItemResult(
                item_index=spec.item_index,
                embedding=torch.ones(2, 8),
                grid_thw=(1, 2, 2),
                modality=Modality.IMAGE,
            )

        receiver._dispatch_and_wait_item = fake_dispatch
        spec = EncodeItemSpec(
            item_index=0, payload=b"img", modality=Modality.IMAGE, patch_count=16
        )
        with (
            envs.SGLANG_ENCODER_MAX_RETRIES.override(2),
            patch(
                "sglang.srt.disaggregation.encoder.receiver.random.choice",
                side_effect=lambda seq: seq[0],
            ),
        ):
            [res] = await receiver.encode_and_recv_items("mismatch-failover", [spec])
        assert res.embedding.shape == (2, 8)
        assert failures == []
        assert successes == ["http://e-tok:8000"]

    asyncio.run(run())


def test_dp_forward_timeout_keeps_rank_load_until_batch_encode_finishes():
    """R3-01: When submit() times out while batch_encode still holds GPU lock,
    the worker marks _dp_forward_still_active so DPDispatcher keeps the rank's
    inflight_patches until batch_encode finishes and sends _DP_RELEASE_ACK."""

    async def run():
        dispatcher = _make_dispatcher(dp_size=2)
        sent_to_dispatcher: list[dict] = []

        result_sock = object()

        async def _fake_send(sock, payload):
            if sock is result_sock:
                msg = unwrap_from_pickle(payload)
                sent_to_dispatcher.append(msg)
                dispatcher._handle_result_msg(msg)

        entered = asyncio.Event()
        unblock = asyncio.Event()
        released_ids: list[str] = []

        class _SlowEncoder:
            req_states = {}
            transfer_backend = "mooncake"
            device = "cpu"
            encode_dispatch_lock = asyncio.Lock()
            abandoned_req_ids: set = set()
            embeddings_buffer: dict = {}

            async def batch_encode(self, requests, modality):
                entered.set()
                await unblock.wait()
                return [(16, 4, 4, None, None) for _ in requests]

            async def release_request(
                self, req_id: str, *, preserve_metadata: bool = False
            ) -> bool:
                released_ids.append(req_id)
                return True

            def clear_abandoned_request(self, req_id: str) -> None:
                pass

        enc = _SlowEncoder()
        sched = EncoderScheduler(
            enc, send_sockets=[], max_batch_size=4, coalesce_same_turn=True
        )
        sched.start()

        async def _send_release_ack(
            req_id: str, *, generation, cancelled: bool = False
        ):
            dispatcher._handle_result_msg(
                {
                    "_dp_generation": generation,
                    "req_id": req_id,
                    "_dp_type": _DP_RELEASE_ACK,
                    "_dp_rank": 0,
                    "cancelled": cancelled,
                }
            )

        tracker = _DPWorkerReleaseTracker(enc, sched, _send_release_ack)
        send_lock = asyncio.Lock()

        with patch.object(encoder_runtime, "async_sock_send", side_effect=_fake_send):
            req0 = _req("r-timeout", 1024)
            req0.update({"num_parts": 1, "part_idx": 0, "prefill_host": "127.0.0.1", "embedding_port": 5555})
            t0 = asyncio.create_task(dispatcher.dispatch(req0))
            await asyncio.sleep(0)
            assert dispatcher.inflight_patches == [1024, 0]

            with envs.SGLANG_ENCODER_ITEM_TIMEOUT_S.override(0.05):
                worker_task = asyncio.create_task(
                    _dp_worker_handle_request(
                        enc,
                        sched,
                        result_sock,
                        send_lock,
                        0,
                        dict(
                            req0,
                            _dp_generation=dispatcher.req_id_to_patches[
                                req0["req_id"]
                            ].generation,
                        ),
                        "encode",
                        release_tracker=tracker,
                    )
                )
                await asyncio.wait_for(entered.wait(), timeout=1.0)
                await asyncio.wait_for(worker_task, timeout=1.0)
                err_resp = await asyncio.wait_for(t0, timeout=1.0)

            assert err_resp["_error_code"] == int(HTTPStatus.GATEWAY_TIMEOUT)
            assert err_resp.get("_dp_forward_still_active") is True
            # batch_encode is still blocked: rank 0 MUST remain loaded at 1024
            # and flagged for health probe so new requests choose rank 1!
            assert dispatcher.inflight_patches == [1024, 0]
            assert 0 in dispatcher._rank_needs_health_probe
            t1 = asyncio.create_task(dispatcher.dispatch(_req("r-next", 16)))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert dispatcher.req_id_to_rank["r-next"] == 1

            # Finish GPU forward -> _DP_RELEASE_ACK retires rank 0's 1024 patches,
            # while keeping _rank_needs_health_probe until a real probe runs.
            unblock.set()
            for _ in range(20):
                await asyncio.sleep(0.01)
                if dispatcher.inflight_patches[0] == 0:
                    break
            await sched.stop()

            assert dispatcher.inflight_patches == [0, 16]
            assert "r-timeout" in released_ids
            assert 0 in dispatcher._rank_needs_health_probe
            t1.cancel()
            await asyncio.gather(t1, return_exceptions=True)
            await asyncio.sleep(0)
            dispatcher._handle_result_msg(
                {
                    "_dp_generation": dispatcher.req_id_to_patches["r-next"].generation,
                    "req_id": "r-next",
                    "_dp_type": _DP_RELEASE_ACK,
                    "_dp_rank": 1,
                    "cancelled": True,
                }
            )
            assert dispatcher.inflight_patches == [0, 0]

            # Race variant: dispatcher abandons/times out BEFORE worker's
            # _dp_forward_still_active error envelope arrives. The late error
            # envelope must NOT retire rank 0's load while batch_encode holds lock.
            dispatcher._rank_needs_health_probe.clear()
            entered2 = asyncio.Event()
            unblock2 = asyncio.Event()

            async def _block_batch_2(requests, modality):
                entered2.set()
                await unblock2.wait()
                return [(16, 4, 4, None, None) for _ in requests]

            enc.batch_encode = _block_batch_2
            sched2 = EncoderScheduler(
                enc, send_sockets=[], max_batch_size=4, coalesce_same_turn=True
            )
            sched2.start()
            tracker2 = _DPWorkerReleaseTracker(enc, sched2, _send_release_ack)
            req_race = _req("r-race", 1024)
            req_race.update(
                {
                    "num_parts": 1,
                    "part_idx": 0,
                    "prefill_host": "127.0.0.1",
                    "embedding_port": 5555,
                }
            )
            t_race = asyncio.create_task(dispatcher.dispatch(req_race))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert dispatcher.req_id_to_rank["r-race"] == 0
            assert dispatcher.inflight_patches == [1024, 0]

            with envs.SGLANG_ENCODER_ITEM_TIMEOUT_S.override(0.08):
                worker_race = asyncio.create_task(
                    _dp_worker_handle_request(
                        enc,
                        sched2,
                        result_sock,
                        send_lock,
                        0,
                        dict(
                            req_race,
                            _dp_generation=dispatcher.req_id_to_patches[
                                req_race["req_id"]
                            ].generation,
                        ),
                        "encode",
                        release_tracker=tracker2,
                    )
                )
                await asyncio.wait_for(entered2.wait(), timeout=1.0)
                # Caller/dispatcher releases first -> moves req_id into _abandoned_req_to_rank
                assert dispatcher.release("r-race") is True
                await asyncio.wait_for(t_race, timeout=1.0)
                assert "r-race" in dispatcher._abandoned_req_to_rank
                assert dispatcher.inflight_patches == [1024, 0]

                # Worker submit() now times out and sends _dp_forward_still_active=True
                await asyncio.wait_for(worker_race, timeout=1.0)

            # Rank 0 is still inside batch_encode -> load MUST stay [1024, 0]
            assert dispatcher.inflight_patches == [1024, 0]
            assert 0 in dispatcher._rank_needs_health_probe

            unblock2.set()
            for _ in range(20):
                await asyncio.sleep(0.01)
                if dispatcher.inflight_patches[0] == 0:
                    break
            await sched2.stop()
            if dispatcher.background_tasks:
                await asyncio.gather(
                    *list(dispatcher.background_tasks), return_exceptions=True
                )
            assert dispatcher.inflight_patches == [0, 0]

    asyncio.run(run())


def test_router_only_explicit_empty_pool_disables_stale_known_urls():
    """R3-02: When P configures only Router (no static encode_urls or bootstrap)
    and Router explicitly returns healthy_count=0, neither per-item _pick_encoder
    nor legacy recv_mm_data falls back to stale _router_known_urls; when Router
    is unreachable (allocation is None), _router_known_urls fallback still works."""

    async def run():
        receiver = object.__new__(MMReceiverHTTP)
        receiver.host = "127.0.0.1"
        receiver.encode_urls = []
        receiver.bootstrap_server = None
        receiver.router_url = "http://router:9000"
        receiver.recv_timeout = 2.0
        receiver.context = object()
        receiver._inflight_patches_by_url = {}
        receiver._remember_router_url("http://stale-e:8000")
        assert receiver._router_known_urls == ["http://stale-e:8000"]

        # 1) Explicit empty pool from reachable router -> 503 & clears stale cache.
        async def _alloc_empty(*_a, **_kw):
            return {"healthy_count": 0}

        receiver._try_acquire_router_slot = lambda: (True, False)
        receiver._router_allocate = _alloc_empty
        receiver._fire_and_forget_router_outcome = lambda *_a, **_kw: None
        receiver._extract_url_data = lambda _obj: [
            {"url": "a", "modality": Modality.IMAGE}
        ]

        with pytest.raises(EncoderItemError) as exc_info:
            await receiver._pick_encoder("p:0#a0", 16, 2.0, set(), None)
        assert exc_info.value.status_code == int(HTTPStatus.SERVICE_UNAVAILABLE)
        assert receiver._router_known_urls == []

        # Retry case (tried_failed non-empty) when pool becomes empty -> also clears stale cache.
        receiver._remember_router_url("http://stale-e:8000")
        with pytest.raises(EncoderItemError) as exc_retry:
            await receiver._pick_encoder(
                "p:0#a1",
                16,
                2.0,
                {"http://stale-e:8000"},
                EncoderItemError("boom", int(HTTPStatus.BAD_GATEWAY)),
            )
        assert exc_retry.value.status_code == int(HTTPStatus.BAD_GATEWAY)
        assert receiver._router_known_urls == []

        # Re-seed stale URL and test legacy recv_mm_data on explicit empty pool.
        receiver._remember_router_url("http://stale-e:8000")
        dialed = []

        async def _should_not_encode(*_a, **_kw):
            dialed.append(_kw.get("encode_urls"))
            return None

        receiver.encode = _should_not_encode
        res = await receiver.recv_mm_data(SimpleNamespace(rid="r-empty"), None, [1])
        assert res is None
        assert dialed == []
        assert receiver._router_known_urls == []

        # 2) Router unreachable (allocation is None) -> still uses _router_known_urls.
        receiver._remember_router_url("http://cached-e:8000")

        async def _alloc_unreachable(*_a, **_kw):
            return None

        receiver._router_allocate = _alloc_unreachable
        url, from_router = await receiver._pick_encoder(
            "p:0#a0", 16, 2.0, set(), None
        )
        assert url == "http://cached-e:8000"
        assert from_router is False

    asyncio.run(run())


def test_legacy_recv_mm_data_local_validation_error_does_not_penalize_encoder():
    """R3-04: P-side mm_processor.get_validated_mm_data failure after HTTP 200
    and valid ZMQ embeddings must record 400 and NOT report 'failure' to Router."""

    async def run():
        receiver = object.__new__(MMReceiverHTTP)
        receiver.host = "127.0.0.1"
        receiver.encode_urls = []
        receiver.bootstrap_server = None
        receiver.router_url = "http://router:9000"
        receiver.recv_timeout = 5.0
        receiver.context = object()
        receiver.model_type = "kimi_k31"
        outcomes = []

        receiver._try_acquire_router_slot = lambda: (True, False)
        receiver._router_allocate = AsyncMock(
            return_value={"encoder_url": "http://e-healthy:8000"}
        )
        receiver._extract_url_data = lambda _obj: [
            {"url": "a", "modality": Modality.IMAGE}
        ]
        receiver._fire_and_forget_router_outcome = lambda url, outcome: outcomes.append(
            (url, outcome)
        )

        emb_tensor = torch.ones((2, 4), dtype=torch.float32)
        emb_meta = EmbeddingData(
            req_id="",
            num_parts=1,
            part_idx=0,
            grid_dim=torch.tensor([[1, 2, 2]], dtype=torch.int64),
            modality=Modality.IMAGE,
            embedding_shape=list(emb_tensor.shape),
            dtype=emb_tensor.dtype,
        )
        frames_q: asyncio.Queue = asyncio.Queue()

        class _FakeRecvSock:
            async def recv_multipart(self, copy=False):
                return await frames_q.get()

            def close(self, linger=0):
                pass

        async def _fake_encode(req_id, *_a, **_kw):
            emb_meta.req_id = f"{req_id}_local_part_0"
            raw = emb_tensor.numpy().tobytes()
            await frames_q.put([pickle.dumps(emb_meta), raw])
            return None

        receiver.encode = _fake_encode
        bad_mm_processor = SimpleNamespace(
            get_validated_mm_data=lambda *_a, **_kw: (_ for _ in ()).throw(
                ValueError("placeholder mismatch")
            )
        )

        with patch(
            "sglang.srt.disaggregation.encoder.receiver.get_zmq_socket_on_host",
            side_effect=lambda *_a, **_kw: (9100, _FakeRecvSock()),
        ):
            for i in range(5):
                out = await receiver.recv_mm_data(
                    SimpleNamespace(rid=f"val-fail-{i}"), bad_mm_processor, [1, 2]
                )
                assert out is None

        assert outcomes == []

    asyncio.run(run())


def test_dp_worker_queued_release_cancels_over_4096_items_without_lru_eviction():
    """R3-05: Releasing >4096 items already queued behind busy inflight slots
    marks their in-queue entries directly without evicting earliest releases."""

    async def run():
        released: list[str] = []
        acks: list[dict] = []

        class _StubEnc:
            async def release_request(self, req_id: str) -> bool:
                released.append(req_id)
                return True

            def clear_abandoned_request(self, req_id: str) -> None:
                pass

        class _StubSched:
            def cancel_queued(self, _req_id: str) -> bool:
                return False

            def is_executing(self, _req_id: str) -> bool:
                return False

        async def _send_release_ack(
            req_id: str, *, generation, cancelled: bool = False
        ):
            acks.append(
                {
                    "req_id": req_id,
                    "_dp_type": _DP_RELEASE_ACK,
                    "cancelled": cancelled,
                }
            )

        tracker = _DPWorkerReleaseTracker(_StubEnc(), _StubSched(), _send_release_ack)
        entries = [tracker.mark_queued(f"q-{i}", {"req_id": f"q-{i}"}) for i in range(4105)]

        for i in range(4105):
            await tracker.handle_release(f"q-{i}")

        # Earliest queued request (q-0) AND latest (q-4104) must both stay cancelled,
        # and pre_released_req_ids was not overflowed by already-queued entries.
        assert entries[0]["cancelled"] is True
        assert entries[4104]["cancelled"] is True
        assert len(acks) == 4105
        assert acks[0] == {
            "req_id": "q-0",
            "_dp_type": _DP_RELEASE_ACK,
            "cancelled": True,
        }
        assert len(tracker.pre_released_req_ids) == 0

    asyncio.run(run())


def test_legacy_recv_mm_data_fails_over_on_421_heterogeneous_backend():
    """R3-06: Legacy whole-request recv_mm_data retries another healthy encoder
    when the first candidate returns HTTP 421 MISDIRECTED_REQUEST."""
    from sglang.srt.managers.io_struct import EncoderDispatchErrorReq

    async def run():
        receiver = object.__new__(MMReceiverHTTP)
        receiver.host = "127.0.0.1"
        receiver.encode_urls = ["http://e-sched:8000", "http://e-tok:8000"]
        receiver.bootstrap_server = None
        receiver.router_url = "http://router:9000"
        receiver.recv_timeout = 5.0
        receiver.context = object()
        outcomes = []
        exclude_seen = []
        tried_encode_urls = []

        async def _fake_allocate(_req_id, _patches, _timeout, exclude_urls, **_kw):
            exclude_seen.append(tuple(exclude_urls))
            if "http://e-sched:8000" not in exclude_urls:
                return {"encoder_url": "http://e-sched:8000"}
            return {"healthy_count": 0}

        async def _fake_encode(req_id, _mm_data, _port, _endpoint, **kw):
            urls = kw.get("encode_urls") or []
            tried_encode_urls.append(list(urls))
            if "http://e-sched:8000" in urls:
                return EncoderDispatchErrorReq(
                    rid=req_id,
                    error_msg="backend mismatch",
                    error_code=int(HTTPStatus.MISDIRECTED_REQUEST),
                    failed_url="http://e-sched:8000",
                )
            return None

        async def _fake_recv(_req_id, _sock, _mm_proc, _prompt):
            if len(tried_encode_urls) == 1:
                await asyncio.sleep(0.2)
                return None
            return {"ok": "from_backup_static_e"}

        class _DummySock:
            def close(self, linger=0):
                pass

        receiver._try_acquire_router_slot = lambda: (True, False)
        receiver._router_allocate = _fake_allocate
        receiver._extract_url_data = lambda _obj: [
            {"url": "a", "modality": Modality.IMAGE}
        ]
        receiver.encode = _fake_encode
        receiver._recv_mm_data = _fake_recv
        receiver._fire_and_forget_router_outcome = lambda url, outcome: outcomes.append(
            (url, outcome)
        )

        with patch(
            "sglang.srt.disaggregation.encoder.receiver.get_zmq_socket_on_host",
            side_effect=lambda *_a, **_kw: (9200, _DummySock()),
        ):
            res = await receiver.recv_mm_data(
                SimpleNamespace(rid="legacy-421"), None, [1, 2, 3]
            )

        assert res == {"ok": "from_backup_static_e"}
        assert tried_encode_urls == [
            ["http://e-sched:8000"],
            ["http://e-tok:8000"],
        ]
        assert exclude_seen == [(), ("http://e-sched:8000",)]
        assert outcomes == []

    asyncio.run(run())


def test_dp_mooncake_control_reply_completes_after_encode_timeout():
    """R3-07: If encode times out and abandons req_id while a Mooncake control
    request (wait_metadata / register_destinations / send) is already awaiting
    on the same rank, its reply still resolves instead of hanging."""

    async def run():
        dispatcher = _make_dispatcher(dp_size=2)

        async def _noop_send(_sock, _payload):
            return None

        with (
            patch.object(encoder_runtime, "async_sock_send", side_effect=_noop_send),
            envs.SGLANG_ENCODER_ITEM_TIMEOUT_S.override(0.03),
        ):
            encode_task = asyncio.create_task(
                dispatcher.dispatch(_req("mc-req", 64))
            )
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert dispatcher.req_id_to_rank["mc-req"] == 0

            meta_task = asyncio.create_task(
                dispatcher.dispatch_wait_metadata({"req_id": "mc-req"})
            )
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            meta_keys = [
                k
                for k in dispatcher.pending_futures[0]
                if k.startswith("mc-req_metadata_")
            ]
            assert len(meta_keys) == 1
            meta_key = meta_keys[0]

            encode_res = await asyncio.wait_for(encode_task, timeout=0.5)
            assert encode_res["_error_code"] == int(HTTPStatus.GATEWAY_TIMEOUT)
            # Mapping is preserved while control future is pending.
            assert dispatcher.req_id_to_rank.get("mc-req") == 0

            # Even if req_id_to_rank is cleared before the reply arrives,
            # wait_metadata reply must resolve meta_task immediately via key scan.
            dispatcher.req_id_to_rank.pop("mc-req", None)
            dispatcher._handle_result_msg(
                {
                    "req_id": "mc-req",
                    "_dp_type": "wait_metadata",
                    "_dp_metadata_key": meta_key,
                    "content": {"size": 4096},
                }
            )
            meta_res = await asyncio.wait_for(meta_task, timeout=0.5)
            assert meta_res["content"] == {"size": 4096}
            if dispatcher.background_tasks:
                await asyncio.gather(
                    *list(dispatcher.background_tasks), return_exceptions=True
                )

    asyncio.run(run())


def test_r02_queued_timeout_does_not_clear_active_forward_probe_or_busy_since():
    """R4-R02: While req A still holds the active forward lock on rank 0, a
    sibling req B timing out with an ordinary error reply before release ACK
    must not clear rank 0's health probe requirement or refresh _rank_busy_since."""

    async def run():
        dispatcher = _make_dispatcher(dp_size=2)

        async def _noop_send(_sock, _payload):
            return None

        with patch.object(encoder_runtime, "async_sock_send", side_effect=_noop_send):
            # Req A executes on rank 0 and times out with active GPU forward.
            task_a = asyncio.create_task(dispatcher.dispatch(_req("req-a", 1024)))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert dispatcher.req_id_to_rank["req-a"] == 0

            dispatcher._handle_result_msg(
                {
                    "_dp_generation": dispatcher.req_id_to_patches["req-a"].generation,
                    "req_id": "req-a",
                    "_dp_type": "encode",
                    "content": None,
                    "_error": "submit timeout",
                    "_error_code": int(HTTPStatus.GATEWAY_TIMEOUT),
                    "_dp_forward_still_active": True,
                }
            )
            res_a = await asyncio.wait_for(task_a, timeout=0.5)
            assert res_a["_error_code"] == int(HTTPStatus.GATEWAY_TIMEOUT)
            assert "req-a" in dispatcher._active_forward_abandoned_by_rank[0]
            assert 0 in dispatcher._rank_needs_health_probe
            busy_since_before = dispatcher._rank_busy_since[0]
            assert busy_since_before is not None

            # Put heavy load (2048) on rank 1 so rank 0 has smaller patch count.
            task_r1 = asyncio.create_task(dispatcher.dispatch(_req("req-r1", 2048)))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert dispatcher.req_id_to_rank["req-r1"] == 1
            assert dispatcher.inflight_patches == [1024, 2048]

            # Simulate sibling req B queued on rank 0 whose error reply arrives
            # before any cancel ACK.
            await asyncio.sleep(0.02)
            dispatcher.req_id_to_rank["req-b"] = 0
            dispatcher._record_inflight_patches(0, "req-b", 512)
            fut_b = asyncio.get_running_loop().create_future()
            dispatcher.pending_futures[0]["req-b"] = fut_b
            dispatcher._handle_result_msg(
                {
                    "_dp_generation": dispatcher.req_id_to_patches["req-b"].generation,
                    "req_id": "req-b",
                    "_dp_type": "encode",
                    "content": None,
                    "_error": "queued timeout",
                    "_error_code": int(HTTPStatus.GATEWAY_TIMEOUT),
                }
            )
            assert fut_b.done()

            # Rank 0 must STILL require health probe, preserve busy_since, and
            # lose _select_rank to rank 1 despite [1024, 2048].
            assert 0 in dispatcher._rank_needs_health_probe
            assert dispatcher._rank_busy_since[0] == busy_since_before
            probe_ranks, _ = dispatcher.select_health_probe_ranks()
            assert 0 in probe_ranks
            assert dispatcher._select_rank() == 1

            # Even a non-error reply on rank 0 while A is still active must not
            # clear probe or refresh busy_since.
            dispatcher.req_id_to_rank["req-c"] = 0
            dispatcher._record_inflight_patches(0, "req-c", 64)
            fut_c = asyncio.get_running_loop().create_future()
            dispatcher.pending_futures[0]["req-c"] = fut_c
            dispatcher._handle_result_msg(
                {
                    "_dp_generation": dispatcher.req_id_to_patches["req-c"].generation,
                    "req_id": "req-c",
                    "_dp_type": "encode",
                    "content": {"ok": True},
                }
            )
            assert 0 in dispatcher._rank_needs_health_probe
            assert dispatcher._rank_busy_since[0] == busy_since_before

            # Once worker sends _DP_RELEASE_ACK for A, active-forward tracking clears.
            dispatcher._handle_result_msg(
                {
                    "_dp_generation": dispatcher.req_id_to_patches["req-a"].generation,
                    "req_id": "req-a",
                    "_dp_type": encoder_runtime._DP_RELEASE_ACK,
                    "cancelled": False,
                }
            )
            assert "req-a" not in dispatcher._active_forward_abandoned_by_rank[0]
            assert dispatcher.inflight_patches[0] == 0

            # Clean up pending task_r1.
            dispatcher._handle_result_msg(
                {
                    "_dp_generation": dispatcher.req_id_to_patches["req-r1"].generation,
                    "req_id": "req-r1",
                    "_dp_type": "encode",
                    "content": {"ok": True},
                }
            )
            await asyncio.wait_for(task_r1, timeout=0.5)

    asyncio.run(run())


def test_r06_mooncake_wait_metadata_timeout_cleans_req_id_to_rank():
    """R4-R06: When encode times out while wait_metadata is pending, and
    wait_metadata subsequently times out too, req_id_to_rank must be cleaned up."""

    async def run():
        dispatcher = _make_dispatcher(dp_size=2)

        async def _noop_send(_sock, _payload):
            return None

        with (
            patch.object(encoder_runtime, "async_sock_send", side_effect=_noop_send),
            envs.SGLANG_ENCODER_ITEM_TIMEOUT_S.override(0.03),
            patch.object(encoder_runtime.server_module, "ENCODER_REQ_TIMEOUT", 0.08),
        ):
            encode_task = asyncio.create_task(
                dispatcher.dispatch(_req("mc-double-timeout", 64))
            )
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert dispatcher.req_id_to_rank["mc-double-timeout"] == 0

            meta_task = asyncio.create_task(
                dispatcher.dispatch_wait_metadata({"req_id": "mc-double-timeout"})
            )
            await asyncio.sleep(0)
            await asyncio.sleep(0)

            encode_res = await asyncio.wait_for(encode_task, timeout=0.5)
            assert encode_res["_error_code"] == int(HTTPStatus.GATEWAY_TIMEOUT)
            assert dispatcher.req_id_to_rank.get("mc-double-timeout") == 0

            meta_res = await asyncio.wait_for(meta_task, timeout=0.5)
            assert meta_res["_error_code"] == int(HTTPStatus.GATEWAY_TIMEOUT)
            assert "mc-double-timeout" not in dispatcher.req_id_to_rank

            if dispatcher.background_tasks:
                await asyncio.gather(
                    *list(dispatcher.background_tasks), return_exceptions=True
                )

    asyncio.run(run())


def test_r07_legacy_http_encode_503_does_not_leak_failed_urls():
    """R4-R07: Repeated 503 errors on MMReceiverHTTP.encode() (used by
    zmq_to_scheduler / mooncake) must carry failed_url on EncoderDispatchErrorReq
    without accumulating state on the receiver instance."""

    class _FakeResp:
        status = 503

        async def text(self):
            return "service unavailable"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

    class _FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def post(self, _url, **_kw):
            return _FakeResp()

    async def run():
        receiver = object.__new__(MMReceiverHTTP)
        receiver.host = "127.0.0.1"
        receiver.encode_urls = ["http://e0:8000"]

        mm_data = [{"url": "img.png", "modality": Modality.IMAGE}]
        with patch("aiohttp.ClientSession", _FakeSession):
            for i in range(64):
                err = await receiver.encode(
                    f"mc-503-{i}",
                    mm_data,
                    None,
                    "encode",
                    encode_urls=["http://e0:8000"],
                )
                assert err is not None
                assert err.error_code == 503
                assert err.failed_url == "http://e0:8000"

        assert not hasattr(receiver, "_legacy_dispatch_failed_urls")

    asyncio.run(run())


def test_r08_dp_worker_queued_release_drops_media_payload_immediately():
    """R4-R08: Cancelling 4097 queued encodes while inflight_sem is blocked
    must remove queue entries and release media payload references immediately."""
    import gc
    import weakref

    class _Payload:
        pass

    async def run():
        enc = SimpleNamespace(
            abandoned_req_ids=set(),
            clear_abandoned_request=lambda rid: None,
            release_request=AsyncMock(return_value=None),
        )
        acks = []

        async def _send_ack(req_id: str, *, generation, cancelled: bool):
            acks.append((req_id, cancelled))

        tracker = encoder_runtime._DPWorkerReleaseTracker(enc, None, _send_ack)
        queue = encoder_runtime._PendingEncodeQueue()

        refs = []
        for i in range(4097):
            rid = f"r08-{i}"
            payload_obj = _Payload()
            refs.append(weakref.ref(payload_obj))
            req = {"req_id": rid, "media": payload_obj}
            entry = tracker.mark_queued(rid, req)
            seq = queue.put_nowait(req, "encode", entry)
            tracker.set_queued_on_cancel(rid, entry, lambda s=seq: queue.remove(s))
            del payload_obj, req, entry

        assert len(queue) == 4097

        for i in range(4097):
            await tracker.handle_release(f"r08-{i}")

        gc.collect()
        assert len(queue) == 0
        assert len(tracker.queued_entries) == 0
        assert len(acks) == 4097
        assert all(cancelled is True for _, cancelled in acks)
        assert sum(1 for r in refs if r() is not None) == 0

    asyncio.run(run())


def test_r09_dp_worker_release_after_dequeue_before_scheduler_submit_skips_vit():
    """R4-R09: If release arrives after a task is dequeued and registered in
    encode_tasks but before it enters EncoderScheduler.submit(), the request
    must abort without ever running GPU encode_batch."""

    async def run():
        encode_calls = []

        class _FakeEncoder:
            transfer_backend = "zmq_to_tokenizer"

            def __init__(self):
                self.abandoned_req_ids = set()

            async def release_request(self, req_id: str):
                return None

            async def abandon_request(self, req_id: str):
                self.abandoned_req_ids.add(req_id)

            def clear_abandoned_request(self, req_id: str):
                self.abandoned_req_ids.discard(req_id)

            async def encode_batch(self, requests, modality):
                encode_calls.append([r["req_id"] for r in requests])
                return [{"ok": True} for _ in requests]

        enc = _FakeEncoder()
        sched = encoder_runtime.EncoderScheduler(
            encoder=enc,
            send_sockets=[],
            max_batch_size=4,
            coalesce_same_turn=False,
        )
        sched.start()
        acks = []

        async def _send_ack(req_id: str, *, generation, cancelled: bool):
            acks.append((req_id, cancelled))

        tracker = encoder_runtime._DPWorkerReleaseTracker(enc, sched, _send_ack)
        gate = asyncio.Event()

        async def _spawned_task():
            await gate.wait()
            return await encoder_runtime.execute_encode_pipeline(
                enc,
                sched,
                {
                    "req_id": "r09-req",
                    "modality": "IMAGE",
                    "mm_items": [{"url": "a"}],
                    "num_parts": 1,
                    "part_idx": 0,
                    "prefill_host": "127.0.0.1",
                    "embedding_port": 12345,
                },
            )

        try:
            task = asyncio.create_task(_spawned_task())
            tracker.register_encode_task("r09-req", task)
            await asyncio.sleep(0)

            # Release arrives after dequeue + register_encode_task, before sched.submit().
            await tracker.handle_release("r09-req")
            assert "r09-req" in enc.abandoned_req_ids

            gate.set()
            with pytest.raises(encoder_runtime.EncoderCancelledError):
                await task
            assert encode_calls == []
        finally:
            if sched._worker_task is not None:
                sched._worker_task.cancel()
                await asyncio.gather(sched._worker_task, return_exceptions=True)

    asyncio.run(run())


def test_r10_legacy_recv_mm_data_trips_local_breaker_when_router_unreachable():
    """R4-R10: When Router is unreachable and legacy recv_mm_data falls back to
    static E URLs, 5 consecutive 503s must evict the unhealthy static URL."""
    from sglang.srt.managers.io_struct import EncoderDispatchErrorReq

    async def run():
        receiver = object.__new__(MMReceiverHTTP)
        receiver.host = "127.0.0.1"
        receiver.encode_urls = ["http://e-static:8000"]
        receiver.bootstrap_server = None
        receiver.router_url = "http://router:9000"
        receiver.recv_timeout = 5.0
        receiver.context = object()
        encode_calls = []

        async def _unreachable_router(*_args, **_kw):
            return None

        async def _failing_encode(req_id, _mm_data, _port, _endpoint, **kw):
            encode_calls.append(list(kw.get("encode_urls") or []))
            return EncoderDispatchErrorReq(
                rid=req_id,
                error_msg="service unavailable",
                error_code=int(HTTPStatus.SERVICE_UNAVAILABLE),
                failed_url="http://e-static:8000",
            )

        async def _never_recv(*_args, **_kw):
            await asyncio.sleep(5.0)
            return None

        class _DummySock:
            def close(self, linger=0):
                pass

        receiver._try_acquire_router_slot = lambda: (True, False)
        receiver._router_allocate = _unreachable_router
        receiver._extract_url_data = lambda _obj: [
            {"url": "a", "modality": Modality.IMAGE}
        ]
        receiver.encode = _failing_encode
        receiver._recv_mm_data = _never_recv
        receiver._fire_and_forget_router_outcome = lambda *_a, **_kw: None
        receiver._ensure_local_revival_loop = lambda: None

        with (
            envs.SGLANG_ENCODER_FAIL_EVICT_THRESHOLD.override(5),
            envs.SGLANG_ENCODER_FAIL_EVICT_WINDOW_S.override(30.0),
            envs.SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_INTERVAL.override(10.0),
            patch(
                "sglang.srt.disaggregation.encoder.receiver.get_zmq_socket_on_host",
                side_effect=lambda *_a, **_kw: (9201, _DummySock()),
            ),
        ):
            for i in range(5):
                res = await receiver.recv_mm_data(
                    SimpleNamespace(rid=f"r10-{i}"), None, [1, 2, 3]
                )
                assert res is None

            assert receiver._list_healthy_urls() == []
            assert len(encode_calls) == 5

            # 6th call sees empty healthy pool and skips encode().
            res6 = await receiver.recv_mm_data(
                SimpleNamespace(rid="r10-6"), None, [1, 2, 3]
            )
            assert res6 is None
            assert len(encode_calls) == 5

    asyncio.run(run())


def test_r5_02_scheduler_inner_pending_queue_releases_cancelled_media_immediately():
    """R5-P1-02: Blocking the first batch in EncoderScheduler and submitting 128
    subsequent requests, then cancelling all 128 via cancel_queued(), must drop
    queue entries and release all 128 media payloads immediately (before the
    first batch unblocks)."""
    import gc
    import weakref

    class _MediaBlob:
        def __init__(self, idx: int):
            self.idx = idx

    async def run():
        first_entered = asyncio.Event()
        unblock_first = asyncio.Event()
        executed_req_ids: list[str] = []

        class _FakeEncoder:
            def __init__(self):
                self.encode_dispatch_lock = asyncio.Lock()
                self.abandoned_req_ids: set[str] = set()
                self.transfer_backend = "zmq_to_tokenizer"

            async def batch_encode(self, requests, modality):
                for r in requests:
                    executed_req_ids.append(r["req_id"])
                if any(r["req_id"] == "blocker-0" for r in requests):
                    first_entered.set()
                    await unblock_first.wait()
                return [(None, None, None, None, None) for _ in requests]

            async def release_request(self, _req_id):
                pass

            def clear_abandoned_request(self, req_id):
                self.abandoned_req_ids.discard(req_id)

        enc = _FakeEncoder()
        sched = encoder_runtime.EncoderScheduler(
            encoder=enc, send_sockets=[], max_batch_size=1
        )
        sched.start()
        try:
            blocker_task = asyncio.create_task(
                sched.submit(
                    {
                        "req_id": "blocker-0",
                        "mm_items": ["img-0"],
                        "modality": "IMAGE",
                        "num_parts": 1,
                        "part_idx": 0,
                    }
                )
            )
            await asyncio.wait_for(first_entered.wait(), timeout=2.0)

            refs: list[weakref.ref] = []
            queued_tasks: list[asyncio.Task] = []
            for i in range(128):
                blob = _MediaBlob(i)
                refs.append(weakref.ref(blob))
                req = {
                    "req_id": f"queued-{i}",
                    "mm_items": [blob],
                    "modality": "IMAGE",
                    "num_parts": 1,
                    "part_idx": 0,
                }
                queued_tasks.append(asyncio.create_task(sched.submit(req)))
                del blob, req
            # Yield once so all 128 submits enqueue into sched.pending_queue.
            await asyncio.sleep(0.02)
            assert sched.pending_queue.qsize() == 128

            cancelled_count = 0
            for i in range(128):
                if sched.cancel_queued(f"queued-{i}"):
                    cancelled_count += 1
            assert cancelled_count == 128

            results = await asyncio.gather(*queued_tasks, return_exceptions=True)
            assert all(
                isinstance(r, encoder_runtime.EncoderCancelledError) for r in results
            )
            del queued_tasks, results
            gc.collect()

            assert sched.pending_queue.qsize() == 0
            alive = sum(1 for ref in refs if ref() is not None)
            assert alive == 0, f"{alive} cancelled media payloads still alive while blocked"

            unblock_first.set()
            await blocker_task
            assert executed_req_ids == ["blocker-0"]
        finally:
            unblock_first.set()
            await sched.stop()

    asyncio.run(run())


def test_r5_03_legacy_multi_node_attributes_http_and_zmq_errors_by_part_idx():
    """R5-P2-03: In multi-node legacy recv_mm_data with [A, B]:
    1) A returns HTTP 400 and B returns HTTP 500 + ZMQ 500 in the same round ->
       5 rounds must evict B (not A), leaving A healthy.
    2) If ZMQ 500 (part_idx=1) arrives before HTTP responses finish across [A, B],
       B is still accurately attributed via part_idx -> URL and evicted after 5 rounds."""
    import pickle
    from sglang.srt.disaggregation.encoder.receiver import EmbeddingData

    class _FakeResp:
        def __init__(self, status: int, msg: str):
            self.status = status
            self._msg = msg

        async def json(self):
            return {"message": self._msg}

        async def text(self):
            return self._msg

    async def _run_scenario(*, zmq_first: bool):
        url_a = "http://enc-a:8000"
        url_b = "http://enc-b:8000"
        receiver = object.__new__(MMReceiverHTTP)
        receiver.host = "127.0.0.1"
        receiver.model_type = "kimi_k3"
        receiver.encode_urls = [url_a, url_b]
        receiver.bootstrap_server = None
        receiver.router_url = None
        receiver.recv_timeout = 5.0
        receiver.context = object()
        receiver._extract_url_data = lambda _obj: [
            {"url": "img0", "modality": Modality.IMAGE},
            {"url": "img1", "modality": Modality.IMAGE},
        ]
        # Deterministically assign part 0 -> index 0 (A), part 1 -> index 1 (B).
        receiver._assign_items_by_modality = lambda _mm, n: {
            Modality.IMAGE: [1, 1] if n == 2 else [2]
        }
        receiver._ensure_local_revival_loop = lambda: None

        for round_idx in range(5):
            zmq_queue: asyncio.Queue = asyncio.Queue()

            class _FakePullSock:
                async def recv_multipart(self, copy=False):
                    return await zmq_queue.get()

                def close(self, linger=0):
                    pass

            class _FakeSession:
                async def __aenter__(self):
                    return self

                async def __aexit__(self, *_a):
                    return False

                async def post(self, url, *, data):
                    body = json.loads(data._value)
                    part_req_id = body["req_id"]
                    part_idx = body["part_idx"]
                    if url.startswith(url_b):
                        err_obj = EmbeddingData(
                            req_id=part_req_id,
                            num_parts=2,
                            part_idx=part_idx,
                            grid_dim=None,
                            modality=Modality.IMAGE,
                            error_msg="node B internal error",
                            error_code=500,
                        )
                        await zmq_queue.put([pickle.dumps(err_obj)])
                        if zmq_first:
                            await asyncio.sleep(5.0)
                        return _FakeResp(500, "node B internal error")
                    if zmq_first:
                        await asyncio.sleep(5.0)
                    return _FakeResp(400, "bad image on A")

            with (
                envs.SGLANG_ENCODER_FAIL_EVICT_THRESHOLD.override(5),
                envs.SGLANG_ENCODER_FAIL_EVICT_WINDOW_S.override(30.0),
                patch(
                    "sglang.srt.disaggregation.encoder.receiver.get_zmq_socket_on_host",
                    return_value=(9300 + round_idx, _FakePullSock()),
                ),
                patch(
                    "sglang.srt.disaggregation.encoder.receiver.aiohttp.ClientSession",
                    return_value=_FakeSession(),
                ),
            ):
                res = await receiver.recv_mm_data(
                    SimpleNamespace(rid=f"r503-{round_idx}"), None, [1, 2]
                )
            assert res is None

        # After 5 rounds, B must be evicted and A must remain healthy!
        assert receiver._list_healthy_urls() == [url_a]
        assert url_b in getattr(receiver, "_local_evicted_urls", {})
        assert url_a not in getattr(receiver, "_local_evicted_urls", {})

    async def run():
        await _run_scenario(zmq_first=False)
        await _run_scenario(zmq_first=True)

    asyncio.run(run())


def test_r5_04_legacy_single_item_success_on_b_does_not_clear_a_failures():
    """R5-P2-04: With candidates [A, B], alternating single-image requests where
    A fails (503) and B succeeds 5 times must still evict A because B's success
    must only clear B's failure counter, never A's."""
    import pickle
    from sglang.srt.disaggregation.encoder.receiver import EmbeddingData

    class _FakeResp:
        def __init__(self, status: int, msg: str = ""):
            self.status = status
            self._msg = msg

        async def json(self):
            return {"message": self._msg}

        async def text(self):
            return self._msg

    async def run():
        url_a = "http://enc-a:8000"
        url_b = "http://enc-b:8000"
        receiver = object.__new__(MMReceiverHTTP)
        receiver.host = "127.0.0.1"
        receiver.model_type = "kimi_k3"
        receiver.encode_urls = [url_a, url_b]
        receiver.bootstrap_server = None
        receiver.router_url = None
        receiver.recv_timeout = 5.0
        receiver.context = object()
        receiver._extract_url_data = lambda _obj: [
            {"url": "img0", "modality": Modality.IMAGE}
        ]
        receiver._ensure_local_revival_loop = lambda: None

        turn = 0

        def _assign_alternating(_mm, n):
            nonlocal turn
            if n == 1:
                return {Modality.IMAGE: [1]}
            pick = turn % 2
            turn += 1
            return {Modality.IMAGE: [1, 0] if pick == 0 else [0, 1]}

        receiver._assign_items_by_modality = _assign_alternating
        fake_mm_processor = SimpleNamespace(
            get_validated_mm_data=lambda _prompt, emb, **_kw: {"emb": emb}
        )

        for step in range(10):  # 5 failures on A interleaved with 5 successes on B
            zmq_queue: asyncio.Queue = asyncio.Queue()

            class _FakePullSock:
                async def recv_multipart(self, copy=False):
                    return await zmq_queue.get()

                def close(self, linger=0):
                    pass

            class _FakeSession:
                async def __aenter__(self):
                    return self

                async def __aexit__(self, *_a):
                    return False

                async def post(self, url, *, data):
                    body = json.loads(data._value)
                    if url.startswith(url_a):
                        return _FakeResp(503, "A unavailable")
                    emb = torch.ones((2, 4), dtype=torch.float32)
                    meta = EmbeddingData(
                        req_id=body["req_id"],
                        num_parts=1,
                        part_idx=0,
                        grid_dim=None,
                        dtype=emb.dtype,
                        shape=tuple(emb.shape),
                        modality=Modality.IMAGE,
                    )
                    await zmq_queue.put([pickle.dumps(meta), emb.numpy().tobytes()])
                    return _FakeResp(200)

            with (
                envs.SGLANG_ENCODER_FAIL_EVICT_THRESHOLD.override(5),
                envs.SGLANG_ENCODER_FAIL_EVICT_WINDOW_S.override(30.0),
                patch(
                    "sglang.srt.disaggregation.encoder.receiver.get_zmq_socket_on_host",
                    return_value=(9400 + step, _FakePullSock()),
                ),
                patch(
                    "sglang.srt.disaggregation.encoder.receiver.aiohttp.ClientSession",
                    return_value=_FakeSession(),
                ),
            ):
                res = await receiver.recv_mm_data(
                    SimpleNamespace(rid=f"r504-{step}"), fake_mm_processor, [1, 2]
                )
            if step % 2 == 0:
                assert res is None
            else:
                assert res is not None

        assert receiver._list_healthy_urls() == [url_b]
        assert url_a in getattr(receiver, "_local_evicted_urls", {})

    asyncio.run(run())


def _legacy_fanout(monkeypatch, urls, bootstrap, post):
    """Drive real HTTP dispatch and ZMQ aggregation with two parts per attempt."""
    pool = None
    if bootstrap:
        pool = object.__new__(EncoderBootstrapServer)
        pool._urls = list(urls)
        pool._lock = threading.Lock()
        pool._health_fail_counts = {}
        pool._evicted_urls = {}
        pool._req_fail_timestamps = {}
    receiver = _make_bare_receiver(urls, bootstrap=pool)
    receiver.context = object()
    receiver.model_type = "kimi_k3"
    receiver._local_fail_timestamps = {}
    receiver._ensure_local_revival_loop = lambda: None
    receiver._extract_url_data = lambda _: [
        {"url": f"img{i}", "modality": Modality.IMAGE} for i in range(2)
    ]
    queues = {}

    def bind(*args, **kwargs):
        port = 9400 + len(queues)
        queue = queues[port] = asyncio.Queue()
        return port, SimpleNamespace(
            recv_multipart=lambda copy: queue.get(), close=lambda **kw: None
        )

    async def send(url, *, data):
        body = json.loads(data._value)
        assert url == f"{body['encoder_url']}/encode"

        def deliver(error=None):
            emb = torch.ones((2, 4))
            meta = EmbeddingData(
                body["req_id"],
                body["num_parts"],
                body["part_idx"],
                None,
                Modality.IMAGE,
                embedding=emb,
                error_msg="mismatch" if error else None,
                error_code=error,
            )
            queues[body["embedding_port"]].put_nowait(
                [pickle.dumps(meta.copy_without_embedding()), emb.numpy().tobytes()]
            )

        return await post(body["encoder_url"], deliver)

    session = AsyncMock()
    session.__aenter__.return_value = SimpleNamespace(post=send)
    monkeypatch.setattr(aiohttp, "ClientSession", lambda **kw: session)
    monkeypatch.setattr(
        "sglang.srt.disaggregation.encoder.receiver.get_zmq_socket_on_host", bind
    )
    return receiver


@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("status", [400, 421, 503])
def test_legacy_per_part_http_status_survives_body_error_or_slow_peer(
    monkeypatch, bootstrap, status
):
    async def run():
        a, b = "http://a", "http://b"

        async def post(url, deliver):
            if url == a:
                deliver()
                if status != 503:
                    # A's ZMQ arrived but its HTTP response misses the deadline.
                    await asyncio.Event().wait()
                return SimpleNamespace(status=200)
            if status != 503:
                return SimpleNamespace(
                    status=status, json=AsyncMock(return_value={"message": "rejected"})
                )
            return SimpleNamespace(
                status=status,
                json=AsyncMock(side_effect=ValueError("invalid JSON")),
                text=AsyncMock(side_effect=UnicodeError("invalid UTF-8")),
            )

        receiver = _legacy_fanout(monkeypatch, [a, b], bootstrap, post)
        receiver.recv_timeout = 0.5
        receiver._assign_items_by_modality = lambda _, n: {
            Modality.IMAGE: [1, 1] if n == 2 else [2]
        }
        with (
            envs.SGLANG_ENCODER_FAIL_EVICT_THRESHOLD.override(5),
            envs.SGLANG_ENCODER_FAIL_EVICT_WINDOW_S.override(30.0),
        ):
            processor = SimpleNamespace(get_validated_mm_data=lambda *a, **kw: "ok")
            results = await asyncio.gather(
                *(receiver.recv_mm_data(object(), processor, []) for _ in range(5))
            )
        assert results == (["ok"] if status == 421 else [None]) * 5
        assert receiver._list_healthy_urls() == ([a] if status == 503 else [a, b])
        # Eviction clears the failing URL's timestamps. No other URL should
        # have accumulated even one failure during the concurrent requests.
        failures = (
            receiver.bootstrap_server._req_fail_timestamps
            if bootstrap
            else receiver._local_fail_timestamps
        )
        assert not failures

    asyncio.run(run())


@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("zmq_first", [False, True])
def test_legacy_421_retry_settles_other_nodes_before_retry(
    monkeypatch, bootstrap, zmq_first
):
    async def run():
        a, b, c, d = "http://a", "http://b", "http://c", "http://d"

        async def post(url, deliver):
            if url in (c, d):
                deliver()
                return SimpleNamespace(status=200)
            if url == b and zmq_first:
                deliver(error=421)
                await asyncio.Event().wait()
            return SimpleNamespace(
                status=503 if url == a else 421,
                json=AsyncMock(return_value={"message": "failed"}),
            )

        receiver = _legacy_fanout(monkeypatch, [a, b, c, d], bootstrap, post)
        # First attempt A/B, then C/D once B is excluded (A may also be evicted).
        receiver._assign_items_by_modality = lambda _, n: {
            Modality.IMAGE: [1, 1, 0, 0] if n == 4 else [0] * (n - 2) + [1, 1]
        }
        processor = SimpleNamespace(get_validated_mm_data=lambda *a, **kw: "ok")
        with (
            envs.SGLANG_ENCODER_FAIL_EVICT_THRESHOLD.override(5),
            envs.SGLANG_ENCODER_FAIL_EVICT_WINDOW_S.override(30.0),
        ):
            for i in range(5):
                assert await receiver.recv_mm_data(object(), processor, []) == "ok"
                if i < 4:
                    failures = (
                        receiver.bootstrap_server._req_fail_timestamps
                        if bootstrap
                        else receiver._local_fail_timestamps
                    )
                    assert len(failures.get(a, ())) == i + 1
                    assert b not in failures
        assert receiver._list_healthy_urls() == [b, c, d]

    asyncio.run(run())


def test_r5_05_empty_timeout_error_envelope_not_treated_as_success():
    """R5-P2-05: A bare asyncio.TimeoutError() produces empty str(e). Both the
    worker envelope builder and DPDispatcher._handle_result_msg must classify
    empty-_error 504 envelopes as errors and preserve _rank_needs_health_probe."""

    async def run():
        # 1) Worker converts bare asyncio.TimeoutError() to non-empty _error + 504.
        sent: list[dict] = []

        async def _fake_send(_sock, payload):
            sent.append(unwrap_from_pickle(payload))

        async def _raise_empty_timeout(*_a, **_kw):
            raise asyncio.TimeoutError()

        enc = SimpleNamespace(
            transfer_backend="zmq_to_tokenizer",
            abandoned_req_ids=set(),
        )
        sched = SimpleNamespace(is_executing=lambda _rid: False)
        with (
            patch.object(
                encoder_runtime, "execute_encode_pipeline", side_effect=_raise_empty_timeout
            ),
            patch.object(encoder_runtime, "async_sock_send", side_effect=_fake_send),
        ):
            await encoder_runtime._dp_worker_handle_request(
                enc,
                sched,
                object(),
                asyncio.Lock(),
                0,
                {"req_id": "req-empty-to", "modality": "IMAGE"},
                "encode",
            )
        assert len(sent) == 1
        assert sent[0]["_error_code"] == int(HTTPStatus.GATEWAY_TIMEOUT)
        assert sent[0]["_error"] != ""
        assert encoder_runtime._is_error_envelope(sent[0]) is True

        # 2) Even if a legacy/external message carries {"_error": "", "_error_code": 504},
        # DPDispatcher must still treat it as an error and NOT clear health probe!
        dispatcher = _make_dispatcher(dp_size=2)
        loop = asyncio.get_running_loop()
        dispatcher._record_inflight_patches(0, "req-A", 1024)
        dispatcher._abandon_dispatched_encode(
            0, "req-A", notify=False, forward_still_active=True
        )
        dispatcher._rank_needs_health_probe.add(0)
        dispatcher._rank_busy_since[0] = time.monotonic() - 20.0
        orig_busy = dispatcher._rank_busy_since[0]

        fut_b = loop.create_future()
        dispatcher.pending_futures[0]["req-B"] = fut_b
        dispatcher.req_id_to_rank["req-B"] = 0
        dispatcher._record_inflight_patches(0, "req-B", 512)

        dispatcher._handle_result_msg(
            {
                "_dp_generation": dispatcher.req_id_to_patches["req-B"].generation,
                "req_id": "req-B",
                "_dp_type": "encode",
                "content": None,
                "_error": "",
                "_error_type": "TimeoutError",
                "_error_code": int(HTTPStatus.GATEWAY_TIMEOUT),
            }
        )
        assert 0 in dispatcher._rank_needs_health_probe
        assert dispatcher._rank_busy_since[0] == orig_busy
        probe_ranks, _ = dispatcher.select_health_probe_ranks()
        assert 0 in probe_ranks

    asyncio.run(run())


def test_r5_06_release_ack_retry_and_real_health_probe_reconciliation():
    """R5-P2-06:
    1) _send_release_ack_with_retry retries transient ZMQ send failures.
    2) When a release ACK is lost completely:
       - A busy-skipped health_encode (_dp_health_probe_executed=False) must NOT
         clear stale abandoned accounting or _rank_needs_health_probe.
       - A real executed health_encode (_dp_health_probe_executed=True) reconciles
         stale abandoned load/probe immediately (no 360s wait) and prevents an
         idle rank with a lost cancel ACK from being reported wedged."""

    async def run():
        # 1) ACK retry succeeds on 3rd attempt.
        attempts = 0
        delivered = []

        async def _flaky_send(_sock, payload):
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise RuntimeError("transient zmq error")
            delivered.append(unwrap_from_pickle(payload))

        with patch.object(encoder_runtime, "async_sock_send", side_effect=_flaky_send):
            ok = await encoder_runtime._send_release_ack_with_retry(
                object(),
                asyncio.Lock(),
                0,
                "req-retry",
                cancelled=True,
                max_attempts=5,
                base_delay_s=0.001,
            )
        assert ok is True
        assert attempts == 3
        assert delivered == [
            {
                "req_id": "req-retry",
                "_dp_type": encoder_runtime._DP_RELEASE_ACK,
                "cancelled": True,
            }
        ]

        # 2) Worker _dp_worker_health_encode distinguishes busy-skip vs real probe.
        sent_envelopes: list[dict] = []

        async def _capture_send(_sock, payload):
            sent_envelopes.append(unwrap_from_pickle(payload))

        class _ProbeEnc:
            def __init__(self, busy: bool):
                self.encode_dispatch_lock = asyncio.Lock()
                self._encode_lock_acquired_monotonic = time.monotonic() if busy else None
                self._encode_lock_first_seen_locked_monotonic = None
                self._busy = busy
                self.encode_calls = 0

            def supports_modality(self, m):
                return m == Modality.IMAGE

            def has_pending_embeddings(self):
                return self._busy

            async def encode(self, **_kw):
                self.encode_calls += 1
                return (None, None, None, None, None)

            async def release_request(self, _rid):
                pass

        with patch.object(encoder_runtime, "async_sock_send", side_effect=_capture_send):
            busy_enc = _ProbeEnc(busy=True)
            await busy_enc.encode_dispatch_lock.acquire()
            try:
                await encoder_runtime._dp_worker_handle_request(
                    busy_enc,
                    None,
                    object(),
                    asyncio.Lock(),
                    0,
                    {"req_id": "_probe_busy"},
                    "health_encode",
                )
            finally:
                busy_enc.encode_dispatch_lock.release()

            idle_enc = _ProbeEnc(busy=False)
            await encoder_runtime._dp_worker_handle_request(
                idle_enc,
                None,
                object(),
                asyncio.Lock(),
                0,
                {"req_id": "_probe_idle"},
                "health_encode",
            )
        assert sent_envelopes[0]["_dp_health_probe_executed"] is False
        assert sent_envelopes[1]["_dp_health_probe_executed"] is True
        assert idle_enc.encode_calls == 1

        # 3) Dispatcher reconciliation: busy-skip preserves abandoned state;
        # real probe clears lost-ACK active forward & queued-cancel load immediately.
        dispatcher = _make_dispatcher(dp_size=2)
        loop = asyncio.get_running_loop()
        dispatcher._record_inflight_patches(0, "req-lost-fwd", 1024)
        dispatcher._abandon_dispatched_encode(
            0, "req-lost-fwd", notify=False, forward_still_active=True
        )
        dispatcher._rank_needs_health_probe.add(0)

        # Busy-skipped probe must NOT clear stale forward or probe flag.
        fut1 = loop.create_future()
        dispatcher.pending_futures[0]["_b_busy"] = fut1
        dispatcher.req_id_to_rank["_b_busy"] = 0
        dispatcher._broadcast_req_ids.add("_b_busy")
        dispatcher._health_probe_sent_at["_b_busy"] = time.monotonic()
        dispatcher._handle_result_msg(
            {
                "req_id": "_b_busy",
                "_dp_type": "health_encode",
                "content": None,
                "_dp_health_probe_executed": False,
            }
        )
        assert 0 in dispatcher._rank_needs_health_probe
        assert dispatcher.inflight_patches[0] == 1024

        # Real executed probe reconciles immediately.
        fut2 = loop.create_future()
        dispatcher.pending_futures[0]["_b_real"] = fut2
        dispatcher.req_id_to_rank["_b_real"] = 0
        dispatcher._broadcast_req_ids.add("_b_real")
        dispatcher._health_probe_sent_at["_b_real"] = time.monotonic()
        dispatcher._handle_result_msg(
            {
                "req_id": "_b_real",
                "_dp_type": "health_encode",
                "content": None,
                "_dp_health_probe_executed": True,
            }
        )
        assert 0 not in dispatcher._rank_needs_health_probe
        assert dispatcher.inflight_patches[0] == 0
        assert dispatcher._rank_busy_since[0] is None

        # 4) Queued cancel whose ACK was lost and busy_since aged past hang budget
        # must be selected for probing (not reported wedged outright), then cleared.
        dispatcher._record_inflight_patches(1, "req-lost-cancel", 512)
        dispatcher._abandon_dispatched_encode(1, "req-lost-cancel", notify=False)
        dispatcher._rank_busy_since[1] = time.monotonic() - 1000.0
        probe_ranks, wedged_ranks = dispatcher.select_health_probe_ranks()
        assert 1 in probe_ranks
        assert 1 not in wedged_ranks

    asyncio.run(run())


def test_health_probe_cannot_overtake_queued_or_unsubmitted_dp_encode():
    async def run():
        dispatcher = _make_dispatcher(dp_size=1)
        enc = SimpleNamespace(
            encode_dispatch_lock=asyncio.Lock(),
            has_pending_embeddings=lambda: False,
            supports_modality=lambda m: m == Modality.IMAGE,
            encode=AsyncMock(return_value=(0, 0, 0, None, None)),
            release_request=AsyncMock(),
            clear_abandoned_request=lambda _: None,
        )
        sched = EncoderScheduler(enc, [], max_batch_size=1)
        tracker = _DPWorkerReleaseTracker(enc, sched, AsyncMock())

        async def send(sock, payload):
            msg = unwrap_from_pickle(payload)
            if sock is dispatcher.result_socket:
                dispatcher._handle_result_msg(msg)
            elif sock is dispatcher.dispatch_sockets[0]:
                if msg.get("_dp_type") == "health_encode":
                    await _dp_worker_handle_request(
                        enc,
                        sched,
                        dispatcher.result_socket,
                        asyncio.Lock(),
                        0,
                        msg,
                        "health_encode",
                        release_tracker=tracker,
                    )
                else:
                    tracker.mark_queued(msg["req_id"], msg)
            # The independent release socket is delayed.

        with (
            patch.object(encoder_runtime, "async_sock_send", send),
            envs.SGLANG_ENCODER_ITEM_TIMEOUT_S.override(0.05),
        ):
            result = await dispatcher.dispatch(_req("A", 1024))
            assert result["_error_code"] == 504

            async def assert_busy():
                (probe,) = await dispatcher.broadcast({"_dp_type": "health_encode"})
                assert not probe["_dp_health_probe_executed"]
                assert dispatcher.inflight_patches == [1024]
                assert dispatcher._rank_requires_health_probe(0)

            await assert_busy()
            tracker.discard_queued("A")
            task = asyncio.create_task(asyncio.Event().wait())
            tracker.register_encode_task("A", task)
            await assert_busy()
            enc.encode.assert_not_awaited()
            dispatcher._handle_result_msg(
                {
                    "_dp_generation": dispatcher.req_id_to_patches["A"].generation,
                    "req_id": "A",
                    "_dp_type": "encode",
                    "_dp_forward_still_active": True,
                }
            )
            assert dispatcher._rank_active_forwards(0) == {"A"}
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            (probe,) = await dispatcher.broadcast({"_dp_type": "health_encode"})
            assert probe["_dp_health_probe_executed"]
            assert dispatcher.inflight_patches == [0]
            assert not dispatcher._rank_requires_health_probe(0)

    asyncio.run(run())


@pytest.mark.parametrize("worker_timeout", [False, True])
def test_old_health_reply_does_not_clear_newer_timeout(worker_timeout):
    async def run():
        dispatcher = _make_dispatcher(dp_size=1)
        probes = asyncio.Queue()

        async def send(sock, payload):
            msg = unwrap_from_pickle(payload)
            if msg.get("_dp_type") == "health_encode":
                probes.put_nowait(msg)
            elif worker_timeout and sock is dispatcher.dispatch_sockets[0]:
                dispatcher._handle_result_msg(
                    {
                        "_dp_generation": msg["_dp_generation"],
                        "req_id": msg["req_id"],
                        "_dp_type": "encode",
                        "_error_code": 504,
                    }
                )

        with (
            patch.object(encoder_runtime, "async_sock_send", send),
            envs.SGLANG_ENCODER_ITEM_TIMEOUT_S.override(0.05),
        ):
            for old in (True, False):
                task = asyncio.create_task(
                    dispatcher.broadcast({"_dp_type": "health_encode"})
                )
                probe = await asyncio.wait_for(probes.get(), timeout=1)
                if old:
                    result = await dispatcher.dispatch(_req("A", 1024))
                    assert result["_error_code"] == 504
                dispatcher._handle_result_msg(
                    {**probe, "_dp_health_probe_executed": True}
                )
                await task
                assert dispatcher.inflight_patches == [
                    1024 if old and not worker_timeout else 0
                ]
                assert dispatcher._rank_requires_health_probe(0) is old

    asyncio.run(run())


def test_r5_07_metadata_wait_timeout_or_cancel_clears_rank_busy_since():
    """R5-P2-07: After encode times out and its cancel ACK arrives while a
    Mooncake wait_metadata future is still pending, when that final
    wait_metadata times out or is cancelled, both req_id_to_rank and
    _rank_busy_since[rank] must be cleared so a later request after long idle
    is not immediately flagged wedged."""

    async def run():
        for mode in ("timeout", "cancel"):
            dispatcher = _make_dispatcher(dp_size=1)
            dispatcher.req_id_to_rank["req-mc"] = 0
            dispatcher._record_inflight_patches(0, "req-mc", 256)
            # Keep pending_futures[0]["req-mc"] alive while wait_metadata registers,
            # then simulate encode timeout + cancel ACK arriving while wait_metadata
            # is still awaiting its metadata reply.
            enc_fut = asyncio.get_running_loop().create_future()
            dispatcher.pending_futures[0]["req-mc"] = enc_fut

            async def _noop_send(_sock, _payload):
                pass

            with (
                patch.object(encoder_runtime, "async_sock_send", side_effect=_noop_send),
                patch.object(
                    encoder_runtime.server_module,
                    "ENCODER_REQ_TIMEOUT",
                    0.05 if mode == "timeout" else 5.0,
                ),
            ):
                if mode == "timeout":
                    wait_task = asyncio.create_task(
                        dispatcher.dispatch_wait_metadata({"req_id": "req-mc"})
                    )
                    await asyncio.sleep(0.01)
                    # Encode times out (abandoned) and its cancel ACK arrives
                    # while wait_metadata is still pending.
                    dispatcher._abandon_dispatched_encode(0, "req-mc", notify=False)
                    dispatcher._rank_busy_since[0] = time.monotonic() - 600.0
                    dispatcher._handle_result_msg(
                        {
                            "_dp_generation": dispatcher.req_id_to_patches[
                                "req-mc"
                            ].generation,
                            "req_id": "req-mc",
                            "_dp_type": encoder_runtime._DP_RELEASE_ACK,
                            "cancelled": True,
                        }
                    )
                    res = await wait_task
                    assert res["_error_code"] == int(HTTPStatus.GATEWAY_TIMEOUT)
                else:
                    wait_task = asyncio.create_task(
                        dispatcher.dispatch_wait_metadata({"req_id": "req-mc"})
                    )
                    await asyncio.sleep(0.01)
                    dispatcher._abandon_dispatched_encode(0, "req-mc", notify=False)
                    dispatcher._rank_busy_since[0] = time.monotonic() - 600.0
                    dispatcher._handle_result_msg(
                        {
                            "_dp_generation": dispatcher.req_id_to_patches[
                                "req-mc"
                            ].generation,
                            "req_id": "req-mc",
                            "_dp_type": encoder_runtime._DP_RELEASE_ACK,
                            "cancelled": True,
                        }
                    )
                    wait_task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await wait_task

            assert "req-mc" not in dispatcher.req_id_to_rank
            assert dispatcher.pending_futures[0] == {}
            assert dispatcher._rank_busy_since[0] is None
            probe_ranks, wedged_ranks = dispatcher.select_health_probe_ranks()
            assert wedged_ranks == []
            assert probe_ranks == [0]

    asyncio.run(run())


@pytest.mark.parametrize("via_router", [False, True])
@pytest.mark.parametrize("busy", [False, True])
def test_ingress_overload_not_failure(via_router, busy):
    from sglang.srt.disaggregation.encoder.flow_control import OVERLOAD_HEADER

    async def reject(req):
        return aiohttp.web.Response(
            status=503, headers={OVERLOAD_HEADER: "1"} if busy else {}
        )

    async def run():
        app, ids, _ = _make_mock_e_server(reject)
        runner = aiohttp.web.AppRunner(app)
        await runner.setup()
        site = aiohttp.web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{runner.addresses[0][1]}"
        receiver = _make_bare_receiver([url])
        failures = []
        receiver._record_local_url_failure = failures.append
        receiver._fire_and_forget_router_outcome = lambda u, outcome: failures.append(u)
        receiver._pick_encoder = AsyncMock(return_value=(url, via_router))
        try:
            with (
                envs.SGLANG_ENCODER_MAX_RETRIES.override(0),
                pytest.raises(EncoderItemError) as exc,
            ):
                await receiver.encode_and_recv_items(
                    "busy", [EncodeItemSpec(0, Modality.IMAGE, b"img")]
                )
            assert exc.value.status_code == 503
            assert len(ids) == 1
            assert failures == ([] if busy else [url])
        finally:
            await receiver.close_tokenizer_receiver()
            await runner.cleanup()

    asyncio.run(run())


def test_full_ingress_skips_body():
    from sglang.srt.disaggregation.encoder.flow_control import (
        OVERLOAD_HEADER,
        MediaWindow,
    )

    async def run():
        window = MediaWindow(1, 10)
        request = SimpleNamespace(headers={"content-length": "1"}, stream=AsyncMock())
        with patch.object(http_server, "_binary_ingress", window):
            async with window.reserve(1, wait=False):
                response = await http_server.handle_encode_bin_request(request)
        assert response.status_code == 503 and response.headers[OVERLOAD_HEADER] == "1"
        request.stream.assert_not_called()

    asyncio.run(run())


def _image_specs(n):
    return [EncodeItemSpec(i, Modality.IMAGE, b"img") for i in range(n)]


def test_bounded_dispatch():
    async def run():
        receiver = _make_bare_receiver(["http://e"])
        active = peak = 0

        async def dispatch(url, rid, spec, *args, **kwargs):
            nonlocal active, peak
            active += 1
            peak = max(active, peak)
            await asyncio.sleep(0)
            active -= 1
            return EncodedItemResult(
                spec.item_index, torch.ones(1), None, spec.modality
            )

        receiver._dispatch_and_wait_item = dispatch
        try:
            with envs.SGLANG_ENCODER_DISPATCH_WINDOW.override(8):
                results = await receiver.encode_and_recv_items(
                    "bounded", _image_specs(100)
                )
            assert [r.item_index for r in results] == list(range(100))
            assert peak == 8
        finally:
            await receiver.close_tokenizer_receiver()

    asyncio.run(run())


def test_shared_retries():
    async def run():
        receiver = _make_bare_receiver(["http://a", "http://b", "http://c"])
        receiver._record_local_url_failure = lambda url: None
        receiver._dispatch_and_wait_item = AsyncMock(
            side_effect=EncoderItemError("fail", 503)
        )
        try:
            with envs.SGLANG_ENCODER_MAX_RETRIES.override(2):
                results = await receiver.encode_and_recv_items(
                    "retry", _image_specs(5), return_exceptions=True
                )
            assert all(r.status_code == 503 for r in results)
            assert receiver._dispatch_and_wait_item.await_count == 7
        finally:
            await receiver.close_tokenizer_receiver()

    asyncio.run(run())


def test_shared_deadline():
    async def run():
        receiver = _make_bare_receiver(["http://e"])
        failures, started, releases = [], [], []

        async def dispatch(url, rid, spec, *args, **kwargs):
            started.append(spec.item_index)
            if spec.item_index:
                await asyncio.sleep(0.2)
            return EncodedItemResult(
                spec.item_index, torch.ones(1), None, spec.modality
            )

        receiver._dispatch_and_wait_item = dispatch
        receiver._fire_and_forget_release = lambda url, rid: releases.append(rid)
        try:
            with (
                envs.SGLANG_ENCODER_MATERIALIZE_TIMEOUT_S.override(0.05),
                envs.SGLANG_ENCODER_DISPATCH_WINDOW.override(1),
            ):
                results = await receiver.encode_and_recv_items(
                    "deadline",
                    _image_specs(3),
                    return_exceptions=True,
                    on_item_error=lambda spec, err: failures.append(spec.item_index),
                )
            assert results[0].item_index == 0
            assert failures == [1, 2]
            assert started == [0, 1]
            assert releases == ["deadline:1#a0"]
            assert [r.status_code for r in results[1:]] == [504, 504]
            assert not receiver._inflight_patches_by_url
        finally:
            await receiver.close_tokenizer_receiver()

    asyncio.run(run())


def test_cancel_upload_waiter():
    from sglang.srt.disaggregation.encoder.flow_control import MediaWindow

    async def run():
        receiver = _make_bare_receiver(["http://e"])
        window = receiver._upload_window = MediaWindow(2, 3)
        receiver._dispatch_and_wait_item = AsyncMock(
            return_value=EncodedItemResult(0, torch.ones(1), None, Modality.IMAGE)
        )
        try:
            async with window.reserve(3, wait=True):
                blocked = asyncio.create_task(
                    receiver.encode_and_recv_items("wait", _image_specs(1))
                )
                await asyncio.sleep(0.01)
                blocked.cancel()
                await asyncio.gather(blocked, return_exceptions=True)
                receiver._dispatch_and_wait_item.assert_not_called()
            await asyncio.wait_for(
                receiver.encode_and_recv_items("next", _image_specs(1)), 1
            )
            assert window.items == window.bytes == 0
        finally:
            await receiver.close_tokenizer_receiver()

    asyncio.run(run())


def test_pack_failure_does_not_leave_pending_part():
    async def run():
        receiver = _make_bare_receiver(["http://e"])
        try:
            with (
                patch.object(
                    receiver,
                    "_build_encode_bin_body",
                    side_effect=ValueError("invalid media"),
                ),
                pytest.raises(ValueError),
            ):
                await receiver.encode_and_recv_items("invalid", _image_specs(1))
            assert not receiver._active_parts
        finally:
            await receiver.close_tokenizer_receiver()

    asyncio.run(run())


def test_media_held_until_worker_terminal():
    from sglang.srt.disaggregation.encoder.flow_control import MediaWindow

    async def run():
        dispatcher = _make_dispatcher(2)
        window = MediaWindow(1, 10)
        async with window.reserve(7, wait=False) as media:
            dispatcher._record_inflight_patches(0, "a", 1, media)
            dispatcher._record_inflight_patches(1, "b", 2, media)
        dispatcher._release_inflight_patches("a")
        assert (window.items, window.bytes) == (1, 7)
        dispatcher._fail_pending_for_rank(1, "exit", "worker")
        dispatcher._release_inflight_patches("b")
        assert window.items == window.bytes == 0
        assert dispatcher.inflight_patches == [0, 0]

    asyncio.run(run())


def test_close_with_pending_release():
    async def run():
        receiver = _make_bare_receiver(["http://e"])
        started = asyncio.Event()

        async def dispatch(*args, **kwargs):
            started.set()
            await asyncio.sleep(1)

        receiver._dispatch_and_wait_item = dispatch
        releases = []
        receiver._fire_and_forget_release = lambda url, rid: releases.append(rid)
        task = asyncio.create_task(
            receiver.encode_and_recv_items("closing", _image_specs(1))
        )
        await started.wait()
        await receiver.close_tokenizer_receiver()
        try:
            assert releases == ["closing:0#a0"]
            assert not receiver._inflight_patches_by_url
            assert receiver._http_session is None
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize("return_exceptions", [False, True])
def test_failed_item_releases_packed_media(return_exceptions):
    import gc
    import weakref

    async def run():
        receiver = _make_bare_receiver(["http://e"])
        receiver._get_http_session = lambda: None
        receiver._record_local_url_failure = lambda url: None
        refs = []

        class PackedBody:
            pass

        def build(*args, **kwargs):
            body = PackedBody()
            refs.append(weakref.ref(body))
            return body

        async def fail(*args, **kwargs):
            raise EncoderItemError("busy", 503)

        receiver._build_encode_bin_body = build
        receiver._post_encode_bin_once = fail
        try:
            with envs.SGLANG_ENCODER_MAX_RETRIES.override(1):
                if return_exceptions:
                    results = await receiver.encode_and_recv_items(
                        "leak", _image_specs(1), return_exceptions=True
                    )
                    assert isinstance(results[0], EncoderItemError)
                    assert results[0].status_code == 503
                else:
                    with pytest.raises(EncoderItemError) as exc:
                        await receiver.encode_and_recv_items("leak", _image_specs(1))
                    assert exc.value.status_code == 503
            gc.collect()
            assert len(refs) == 2
            assert all(ref() is None for ref in refs)
        finally:
            await receiver.close_tokenizer_receiver()

    asyncio.run(run())


def test_received_embedding_survives_slow_http_ack():
    async def run():
        receiver = _make_bare_receiver(["http://e"])
        receiver._get_http_session = lambda: None
        receiver._build_encode_bin_body = lambda *args, **kwargs: b"body"
        cancelled = asyncio.Event()

        async def slow_http(session, url, body, part_req_id, timeout_s):
            receiver._active_parts[part_req_id].set_result(
                EmbeddingData(
                    req_id=part_req_id,
                    num_parts=1,
                    part_idx=0,
                    grid_dim=torch.tensor([[1, 2, 2]], dtype=torch.int64),
                    modality=Modality.IMAGE,
                    embedding=torch.ones(2),
                )
            )
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        receiver._post_encode_bin_once = slow_http
        try:
            with envs.SGLANG_ENCODER_MATERIALIZE_TIMEOUT_S.override(0.05):
                results = await asyncio.wait_for(
                    receiver.encode_and_recv_items("late-http", _image_specs(1)), 1.0
                )
            assert results[0].item_index == 0
            assert results[0].embedding.shape == (2,)
            assert cancelled.is_set()
        finally:
            await receiver.close_tokenizer_receiver()

    asyncio.run(run())


@pytest.mark.parametrize("executing", [False, True])
def test_scheduler_duplicate_preserves_owner(executing):
    from sglang.srt.disaggregation.encoder.flow_control import MediaWindow

    async def run():
        entered, finish = asyncio.Event(), asyncio.Event()

        async def encode(requests, modality):
            entered.set()
            await finish.wait()
            return [(0, 0, 0, None, None)]

        enc = SimpleNamespace(
            batch_encode=encode,
            encode_dispatch_lock=asyncio.Lock(),
            transfer_backend="zmq_to_tokenizer",
            release_request=AsyncMock(),
        )
        sched = EncoderScheduler(enc, [], 1)
        window = MediaWindow(2, 10)
        original = asyncio.create_task(sched.submit(_req("dup", 7)))
        await asyncio.sleep(0)
        try:
            if executing:
                sched.start()
                await asyncio.wait_for(entered.wait(), 1)
            async with window.reserve(5, wait=False) as media:
                with pytest.raises(MMError, match="Duplicate") as exc:
                    await asyncio.wait_for(
                        encoder_runtime.execute_encode_pipeline(
                            enc, sched, _req("dup", 9), media=media
                        ),
                        0.3,
                    )
                assert exc.value.code == 400
            assert window.items == window.bytes == 0
            assert sched.inflight_patches == 7
            enc.release_request.assert_not_called()
            finish.set()
            sched.start()
            await asyncio.wait_for(original, 1)
            assert sched.inflight_patches == 0
        finally:
            finish.set()
            original.cancel()
            await asyncio.gather(original, return_exceptions=True)
            await sched.stop()

    asyncio.run(run())


def test_split_ingress_atomic_charge():
    from sglang.srt.disaggregation.encoder.flow_control import MediaWindow, WindowFull

    async def run():
        dispatcher = _make_dispatcher(2)
        dispatcher._dispatch_single = AsyncMock(return_value={"content": None})
        window = MediaWindow(3, 10)
        req = _req("split", 3, mm_items=[{"bytes": b"x"}] * 3, split_multi_image=True)
        async with window.reserve(7, wait=False) as media:
            async with window.reserve(1, wait=False):
                with pytest.raises(WindowFull):
                    await dispatcher.dispatch(req, media=media)
                dispatcher._dispatch_single.assert_not_called()
                assert (window.items, window.bytes, window.rejections) == (2, 8, 1)
            await dispatcher.dispatch(req, media=media)
            assert (window.items, window.bytes) == (3, 7)
        assert window.items == window.bytes == 0

    asyncio.run(run())


def test_zmq_429_is_backpressure():
    async def run():
        receiver = _make_bare_receiver(["http://e"])
        failures = []
        receiver._record_local_url_failure = failures.append

        async def post(session, url, body, rid, timeout):
            receiver._active_parts[rid].set_exception(EncoderItemError("busy", 429))
            await asyncio.Event().wait()

        receiver._post_encode_bin_once = post
        try:
            with envs.SGLANG_ENCODER_MAX_RETRIES.override(0):
                [error] = await receiver.encode_and_recv_items(
                    "busy", _image_specs(1), return_exceptions=True
                )
            assert error.status_code == 503
            assert not failures
        finally:
            await receiver.close_tokenizer_receiver()

    asyncio.run(run())


def test_failed_pick_preserves_sibling_retry():
    from sglang.srt.disaggregation.encoder.receiver import EncoderIngressFull

    async def run():
        receiver = _make_bare_receiver(["http://e"])
        receiver._dispatch_and_wait_item = AsyncMock(
            side_effect=[
                EncoderIngressFull("busy"),
                EncoderItemError("transient", 503),
                EncodedItemResult(1, torch.ones(1), None, Modality.IMAGE),
            ]
        )
        try:
            with (
                envs.SGLANG_ENCODER_MAX_RETRIES.override(1),
                envs.SGLANG_ENCODER_DISPATCH_WINDOW.override(1),
            ):
                first, second = await receiver.encode_and_recv_items(
                    "retry", _image_specs(2), return_exceptions=True
                )
            assert isinstance(first, EncoderIngressFull)
            assert isinstance(second, EncodedItemResult)
        finally:
            await receiver.close_tokenizer_receiver()

    asyncio.run(run())


@pytest.mark.parametrize("fallback", [False, True])
def test_external_cancel_during_http_cleanup_stops_dispatch(fallback):
    async def run():
        receiver = _make_bare_receiver(["http://e"])
        receiver._fire_and_forget_release = lambda *_: None
        cleaning = asyncio.Event()
        cleaners = 0
        sent = []

        async def post(session, url, body, rid, timeout):
            nonlocal cleaners
            sent.append(rid)
            receiver._active_parts[rid].set_result(
                EmbeddingData(
                    rid,
                    1,
                    0,
                    torch.tensor([[1, 2, 2]]),
                    Modality.IMAGE,
                    embedding=torch.ones(2),
                )
            )
            try:
                await asyncio.Event().wait()
            finally:
                if len(sent) <= 8:
                    cleaners += 1
                    if cleaners == 8:
                        cleaning.set()
                    await asyncio.Event().wait()

        receiver._post_encode_bin_once = post
        try:
            with (
                envs.SGLANG_ENCODER_DISPATCH_WINDOW.override(8),
                envs.SGLANG_ENCODER_MATERIALIZE_TIMEOUT_S.override(0.5),
            ):
                task = asyncio.create_task(
                    receiver.encode_and_recv_items(
                        "cancel", _image_specs(24), return_exceptions=fallback
                    )
                )
                await asyncio.wait_for(cleaning.wait(), 1)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            assert len(sent) == 8
            assert not receiver._active_parts
            assert receiver._upload_window.items == 0
        finally:
            await receiver.close_tokenizer_receiver()

    asyncio.run(run())


def test_dead_rank_does_not_release_blocked_push_media():
    from sglang.srt.disaggregation.encoder.flow_control import MediaWindow

    async def run():
        dispatcher = _make_dispatcher(1)
        started, resume = asyncio.Event(), asyncio.Event()
        window = MediaWindow(1, 100)

        async def send(*args):
            started.set()
            await resume.wait()

        with patch.object(encoder_runtime, "async_sock_send", send):
            try:
                async with window.reserve(100, wait=False) as media:
                    task = asyncio.create_task(
                        dispatcher.dispatch(_req("blocked", 1), media=media)
                    )
                    await asyncio.wait_for(started.wait(), 1)
                    dispatcher._fail_pending_for_rank(0, "exit", "WorkerDied")
                    assert (await task)["_error_code"] == 503
                assert window.bytes == 100
            finally:
                resume.set()
                await asyncio.gather(*dispatcher.background_tasks)
            assert window.bytes == window.items == 0

    asyncio.run(run())


def test_old_dp_result_cannot_retire_reused_id():
    from sglang.srt.disaggregation.encoder.flow_control import MediaWindow

    async def run():
        dispatcher = _make_dispatcher(1)
        sent = asyncio.Queue()
        window = MediaWindow(2, 100)

        async def send(sock, payload):
            await sent.put(unwrap_from_pickle(payload))

        with patch.object(encoder_runtime, "async_sock_send", send):
            a = asyncio.create_task(dispatcher.dispatch(_req("same", 1)))
            old = await asyncio.wait_for(sent.get(), 1)
            dispatcher.release("same")
            await a
            release = await asyncio.wait_for(sent.get(), 1)
            ack = dict(release, _dp_type=_DP_RELEASE_ACK, cancelled=True)
            dispatcher._handle_result_msg(ack)
            async with window.reserve(30, wait=False) as media:
                b = asyncio.create_task(
                    dispatcher.dispatch(_req("same", 999), media=media)
                )
                new = await asyncio.wait_for(sent.get(), 1)
            dispatcher._handle_result_msg(
                dict(old, _dp_type="encode", _error="late", _error_code=504)
            )
            assert dispatcher.inflight_patches == [999]
            assert window.bytes == 30
            assert (
                old["_dp_generation"]
                == release["_dp_generation"]
                != new["_dp_generation"]
            )
            dispatcher.release("same")
            await b
            dispatcher._handle_result_msg(ack)
            assert window.bytes == 30
            dispatcher._handle_result_msg(
                dict(new, _dp_type=_DP_RELEASE_ACK, cancelled=True)
            )
            assert window.bytes == 0

    asyncio.run(run())


@pytest.mark.parametrize("status", [400, 421, 422])
def test_binary_error_headers_outlive_stalled_body(status):
    async def run():
        gate = asyncio.Event()

        async def reject(request):
            await request.read()
            response = aiohttp.web.StreamResponse(status=status)
            await response.prepare(request)
            await gate.wait()
            return response

        app = aiohttp.web.Application()
        app.router.add_post("/encode_bin", reject)
        runner = aiohttp.web.AppRunner(app)
        await runner.setup()
        await aiohttp.web.TCPSite(runner, "127.0.0.1", 0).start()
        receiver = _make_bare_receiver([f"http://127.0.0.1:{runner.addresses[0][1]}"])
        failures = []
        receiver._record_local_url_failure = failures.append
        try:
            with (
                envs.SGLANG_ENCODER_MAX_RETRIES.override(0),
                envs.SGLANG_ENCODER_ITEM_TIMEOUT_S.override(0.15),
                pytest.raises(EncoderItemError) as exc,
            ):
                await receiver.encode_and_recv_items("headers", _image_specs(1))
            assert exc.value.status_code == status
            assert not failures
        finally:
            gate.set()
            await receiver.close_tokenizer_receiver()
            await runner.cleanup()

    asyncio.run(run())


@pytest.mark.parametrize("bootstrap", [False, True])
def test_legacy_local_serialization_never_evicts(monkeypatch, bootstrap):
    async def run():
        url = "http://e"
        post = AsyncMock(side_effect=TypeError("not JSON"))
        receiver = _legacy_fanout(monkeypatch, [url], bootstrap, post)
        receiver._extract_url_data = lambda _: [
            {"url": object(), "modality": Modality.IMAGE}
        ]
        receiver._assign_items_by_modality = lambda *_: {Modality.IMAGE: [1]}
        with envs.SGLANG_ENCODER_FAIL_EVICT_THRESHOLD.override(1):
            assert await receiver.recv_mm_data(object(), None, []) is None
        assert receiver._list_healthy_urls() == [url]
        post.assert_not_called()

    asyncio.run(run())


def test_shared_retry_reserved_before_router_pick():
    async def run():
        receiver = _make_bare_receiver(["http://e"])
        picks = []

        async def pick(rid, *args, **kwargs):
            picks.append(rid)
            await asyncio.sleep(0)
            return "http://e", True

        receiver._pick_encoder = pick
        receiver._fire_and_forget_router_outcome = lambda *_: None
        receiver._dispatch_and_wait_item = AsyncMock(
            side_effect=EncoderItemError("fail", 503)
        )
        try:
            with envs.SGLANG_ENCODER_MAX_RETRIES.override(2):
                await receiver.encode_and_recv_items(
                    "pick", _image_specs(4), return_exceptions=True
                )
            assert len(picks) == receiver._dispatch_and_wait_item.await_count == 6
        finally:
            await receiver.close_tokenizer_receiver()

    asyncio.run(run())


def test_mooncake_duplicate_preserves_staged_embedding():
    async def run():
        enc = SimpleNamespace(
            transfer_backend="mooncake",
            release_request=AsyncMock(),
            req_states={"dup": SimpleNamespace(embedding_data=object())},
        )
        sched = SimpleNamespace(submit=AsyncMock(return_value=(1, 1, 1, None, None)))
        with (
            patch.object(
                encoder_runtime.server_module.meta_registry, "publish", AsyncMock()
            ),
            pytest.raises(MMError, match="Duplicate") as exc,
        ):
            await encoder_runtime.execute_encode_pipeline(enc, sched, _req("dup", 1))
        assert exc.value.code == 400
        sched.submit.assert_not_called()
        enc.release_request.assert_not_called()

    asyncio.run(run())


def test_legacy_image_bytes_round_trip_before_post():
    import base64

    async def run():
        receiver = _make_bare_receiver(["http://e"])
        payload = b"\x89PNG\r\n\x1a\n\x00\xff"
        bodies = []

        async def send(url, **kwargs):
            bodies.append(json.loads(kwargs["data"]._value))
            return SimpleNamespace(status=200)

        session = AsyncMock()
        session.__aenter__.return_value = SimpleNamespace(post=send)
        with patch.object(aiohttp, "ClientSession", return_value=session):
            error = await receiver.encode(
                "bytes",
                [{"url": payload, "modality": Modality.IMAGE}],
                9000,
                "encode",
                num_items_assigned={Modality.IMAGE: [1]},
            )
        assert error is None
        image = bodies[0]["mm_items"][0]
        assert base64.b64decode(image.split(",")[-1], validate=True) == payload

    asyncio.run(run())


def test_failed_old_push_cannot_drop_new_dispatch():
    async def run():
        dispatcher = _make_dispatcher(2)
        first, second, fail = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def send(sock, payload):
            if sock is dispatcher.dispatch_sockets[0]:
                first.set()
                await fail.wait()
                raise RuntimeError("rank exited")
            second.set()

        with patch.object(encoder_runtime, "async_sock_send", send):
            a = asyncio.create_task(dispatcher.dispatch(_req("reuse", 1)))
            await asyncio.wait_for(first.wait(), 1)
            old_tasks = list(dispatcher.background_tasks)
            dispatcher._dead_ranks.add(0)
            dispatcher._fail_pending_for_rank(0, "exit", "WorkerDied")
            dispatcher.req_id_to_rank.pop("reuse", None)
            assert (await a)["_error_code"] == 503
            b = asyncio.create_task(dispatcher.dispatch(_req("reuse", 22)))
            await asyncio.wait_for(second.wait(), 1)
            gen = dispatcher.req_id_to_patches["reuse"].generation
            fail.set()
            await asyncio.gather(*old_tasks)
            assert dispatcher.inflight_patches == [0, 22]
            dispatcher._handle_result_msg(
                {"req_id": "reuse", "_dp_generation": gen, "content": None}
            )
            assert (await asyncio.wait_for(b, 1))["content"] is None

    asyncio.run(run())


@pytest.mark.parametrize("release_first", [False, True])
def test_mooncake_release_keeps_dispatch_generation(release_first):
    async def run():
        dispatcher = _make_dispatcher(1)
        messages = asyncio.Queue()

        async def send(sock, payload):
            messages.put_nowait(unwrap_from_pickle(payload))

        with patch.object(encoder_runtime, "async_sock_send", send):
            task = asyncio.create_task(dispatcher.dispatch(_req("mc", 1)))
            request = await asyncio.wait_for(messages.get(), 1)
            await asyncio.gather(*dispatcher.background_tasks)
            if release_first:
                assert dispatcher.release("mc")
            dispatcher._handle_result_msg(dict(request, content={"embedding_size": 8}))
            if not release_first:
                assert dispatcher.release("mc")
            await task
            await asyncio.gather(*dispatcher.background_tasks)
            assert not messages.empty()
            release = messages.get_nowait()
            assert release["_dp_generation"] == request["_dp_generation"]
            assert not dispatcher.req_id_to_patches

    asyncio.run(run())


def test_refunded_retry_reaches_waiting_sibling():
    async def run():
        receiver = _make_bare_receiver(["http://e"])
        receiver._fire_and_forget_router_outcome = lambda *_: None
        calls = []

        async def pick(rid, patches, timeout, tried, last_error, **kwargs):
            if last_error and not rid.startswith("refund:2"):
                await asyncio.sleep(0.02)
                raise last_error
            return "http://e", True

        async def dispatch(url, rid, spec, *args, **kwargs):
            calls.append(rid)
            if rid.endswith("#a0"):
                raise EncoderItemError("transient", 503)
            return EncodedItemResult(2, torch.ones(1), None, Modality.IMAGE)

        receiver._pick_encoder = pick
        receiver._dispatch_and_wait_item = dispatch
        try:
            with envs.SGLANG_ENCODER_MAX_RETRIES.override(2):
                results = await receiver.encode_and_recv_items(
                    "refund", _image_specs(3), return_exceptions=True
                )
            assert isinstance(results[2], EncodedItemResult)
            assert len(calls) == 4
        finally:
            await receiver.close_tokenizer_receiver()

    asyncio.run(run())


def test_legacy_421_headers_preempt_pending_siblings(monkeypatch):
    async def run():
        urls = ["http://a", "http://b", "http://c", "http://d"]

        async def post(url, deliver):
            if url == urls[0]:
                return SimpleNamespace(status=421, json=asyncio.Event().wait)
            if url == urls[1]:
                await asyncio.Event().wait()
            deliver()
            return SimpleNamespace(status=200)

        receiver = _legacy_fanout(monkeypatch, urls, False, post)
        receiver.recv_timeout = 0.5
        receiver._assign_items_by_modality = lambda _, n: {
            Modality.IMAGE: [1, 1, 0, 0] if n == 4 else [0, 1, 1]
        }
        processor = SimpleNamespace(get_validated_mm_data=lambda *a, **kw: "ok")
        assert await receiver.recv_mm_data(object(), processor, []) == "ok"

    asyncio.run(run())


def test_split_hashes_and_parent_release():
    async def run():
        dispatcher = _make_dispatcher(2)
        sent = asyncio.Queue()

        async def send(sock, payload):
            sent.put_nowait(unwrap_from_pickle(payload))

        req = _req(
            "parent",
            2,
            split_multi_image=True,
            mm_items=[{"bytes": b"a"}, {"bytes": b"b"}],
            hashes=[11, 22],
        )
        with patch.object(encoder_runtime, "async_sock_send", send):
            task = asyncio.create_task(dispatcher.dispatch(req))
            try:
                children = [await asyncio.wait_for(sent.get(), 1) for _ in range(2)]
                assert [
                    child["hashes"]
                    for child in sorted(children, key=lambda c: c["part_idx"])
                ] == [[11], [22]]
                assert dispatcher.release("parent")
                result = await asyncio.wait_for(task, 1)
                assert result["_error_code"] == 504
                for _ in children:
                    release = await asyncio.wait_for(sent.get(), 1)
                    dispatcher._handle_result_msg(
                        dict(release, _dp_type=_DP_RELEASE_ACK, cancelled=True)
                    )
                assert not dispatcher.req_id_to_patches
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                await asyncio.gather(*dispatcher.background_tasks)

    asyncio.run(run())


def test_generationless_release_cannot_clear_new_mooncake_owner():
    async def run():
        enc = SimpleNamespace(
            clear_abandoned_request=lambda _: None, release_request=AsyncMock()
        )
        tracker = _DPWorkerReleaseTracker(enc, None, AsyncMock())
        entry = tracker.mark_queued("same", {"req_id": "same", "_dp_generation": 2})
        await tracker.handle_release("same")
        assert not entry["cancelled"]
        tracker.discard_queued("same", entry)
        task = asyncio.create_task(asyncio.sleep(0))
        tracker.register_encode_task("same", task, 2)
        await task
        await tracker.handle_release("same", 1)
        await tracker.handle_release("same")
        enc.release_request.assert_not_called()
        await tracker.handle_release("same", 2)
        enc.release_request.assert_awaited_once_with("same")

    asyncio.run(run())


@pytest.mark.parametrize("exit_path", ["result", "cancel", "timeout", "cancel_encode"])
def test_release_racing_mooncake_completion(exit_path):
    async def run():
        dispatcher = _make_dispatcher(1)
        sent = asyncio.Queue()

        async def send(sock, payload):
            sent.put_nowait(unwrap_from_pickle(payload))

        with patch.object(encoder_runtime, "async_sock_send", send):
            task = asyncio.create_task(dispatcher.dispatch(_req("mc", 1)))
            request = await asyncio.wait_for(sent.get(), 1)
            await asyncio.gather(*dispatcher.background_tasks)
            dispatcher._handle_result_msg(dict(request, content={"embedding_size": 8}))
            if exit_path == "cancel_encode":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                await task
                with patch.object(
                    encoder_runtime.server_module, "ENCODER_REQ_TIMEOUT", 0.2
                ):
                    sending = asyncio.create_task(
                        dispatcher.dispatch_send(
                            dict(
                                req_id="mc",
                                prefill_host="127.0.0.1",
                                embedding_port=9191,
                            )
                        )
                    )
                    msg = await asyncio.wait_for(sent.get(), 1)
                    assert dispatcher.release("mc")
                    if exit_path == "result":
                        dispatcher._handle_result_msg(dict(msg, content=None))
                        await sending
                    elif exit_path == "cancel":
                        sending.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await sending
                    else:
                        assert (await sending)["_error_code"] == 504
            await asyncio.gather(*dispatcher.background_tasks)
            assert "mc" not in dispatcher.req_id_to_rank
            assert "mc" not in dispatcher._staged_generation
            assert sent.get_nowait()["_dp_generation"] == request["_dp_generation"]

    asyncio.run(run())


def test_split_cancel_spares_reused_child_id():
    async def run():
        dispatcher = _make_dispatcher(2)
        sent = asyncio.Queue()

        async def send(sock, payload):
            sent.put_nowait(unwrap_from_pickle(payload))

        with patch.object(encoder_runtime, "async_sock_send", send):
            parent = asyncio.create_task(
                dispatcher.dispatch(
                    _req(
                        "parent",
                        2,
                        split_multi_image=True,
                        mm_items=[{"bytes": b"a"}, {"bytes": b"b"}],
                    )
                )
            )
            first, second = [await asyncio.wait_for(sent.get(), 1) for _ in range(2)]
            await asyncio.gather(*dispatcher.background_tasks)
            dispatcher._handle_result_msg(dict(first, content=None))
            await dispatcher._split_tasks["parent"][first["part_idx"]]
            other = asyncio.create_task(dispatcher.dispatch(_req(first["req_id"], 17)))
            new = await asyncio.wait_for(sent.get(), 1)
            assert dispatcher.release("parent")
            assert (await parent)["_error_code"] == 504
            dispatcher._handle_result_msg(dict(new, content=None))
            assert "_error" not in await asyncio.wait_for(other, 1)
            await asyncio.gather(*dispatcher.background_tasks)
            assert sent.get_nowait()["req_id"] == second["req_id"]
            assert sent.empty()

    asyncio.run(run())


def test_exhausted_retry_skips_upload_queue():
    from sglang.srt.disaggregation.encoder.flow_control import MediaWindow

    async def run():
        receiver = _make_bare_receiver(["http://e"])
        receiver._upload_window = MediaWindow(1, 100)
        started = asyncio.Event()

        async def dispatch(*args, **kwargs):
            started.set()
            await asyncio.sleep(0)
            raise EncoderItemError("mismatch", 421)

        receiver._dispatch_and_wait_item = dispatch

        async def compete():
            await started.wait()
            async with receiver._upload_window.reserve(1, wait=True):
                await asyncio.Event().wait()

        waiter = asyncio.create_task(compete())
        try:
            with (
                envs.SGLANG_ENCODER_MAX_RETRIES.override(0),
                envs.SGLANG_ENCODER_MATERIALIZE_TIMEOUT_S.override(0.2),
                pytest.raises(EncoderItemError) as exc,
            ):
                await receiver.encode_and_recv_items("full", _image_specs(1))
            assert exc.value.status_code == 421
        finally:
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)
            await receiver.close_tokenizer_receiver()

    asyncio.run(run())


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
