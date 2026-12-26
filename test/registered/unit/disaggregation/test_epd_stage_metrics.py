"""SGLANG_EPD_STAGE_METRICS: off by default, E fills and returns its stage
record, P attaches per-item timings and logs one EPD_STAGE line per request.
"""

from __future__ import annotations

import asyncio
import json
import logging
import pickle
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import aiohttp.web
import torch
import zmq
import zmq.asyncio

from sglang.srt.disaggregation.encoder import http_server, stage_metrics
from sglang.srt.disaggregation.encoder import runtime as encoder_runtime
from sglang.srt.disaggregation.encoder.receiver import (
    EmbeddingData,
    EncodeItemSpec,
    MMReceiverHTTP,
)
from sglang.srt.disaggregation.encoder.runtime import EncoderScheduler
from sglang.srt.disaggregation.encoder.wire import unpack_encode_bin
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import unwrap_from_pickle
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

E_STAGE = {"e_queue_ms": 1.5, "e_vit_ms": 20.0, "e_send_ms": 3.0, "e_handler_ms": 30.0}


def test_stage_records_are_off_by_default():
    assert envs.SGLANG_EPD_STAGE_METRICS.get() is False
    assert stage_metrics.new_record() is None
    request = {"req_id": "r"}
    assert stage_metrics.request_record(request) is None
    assert stage_metrics.STAGE_KEY not in request


def test_finish_stage_returns_record_only_for_zmq_content():
    request = {"req_id": "r", "modality": "IMAGE", "patch_count": 64}
    stage = {"e_t_handler": 1.0, "e_queue_ms": 2.0}
    content = http_server._finish_stage(request, stage, 0.25, None)
    assert content == {"epd_stage": {"e_queue_ms": 2.0, "e_handler_ms": 250.0}}
    mooncake_content = {"embedding_size": 10}
    assert (
        http_server._finish_stage(request, {"e_queue_ms": 1.0}, 0.1, mooncake_content)
        is mooncake_content
    )
    assert http_server._finish_stage(request, None, 0.1, None) is None


def test_scheduler_records_queue_wait_and_dp_envelope_carries_record():
    async def run():
        async def fake_batch_encode(requests, modality):
            return [(8, 1, 4, None, None) for _ in requests]

        enc = SimpleNamespace(
            encode_dispatch_lock=asyncio.Lock(),
            batch_encode=fake_batch_encode,
            release_request=AsyncMock(),
        )
        sched = EncoderScheduler(
            encoder=enc, send_sockets=[], max_batch_size=2, request_timeout=5.0
        )
        sched.start()
        try:
            stage = {}
            request = {
                "req_id": "q",
                "modality": "IMAGE",
                "mm_items": [{"bytes": b"x"}],
                "num_parts": 1,
                "part_idx": 0,
                stage_metrics.STAGE_KEY: stage,
            }
            await sched.submit(request)
            assert stage["e_queue_ms"] >= 0.0
            assert stage["e_batch_size"] == 1
        finally:
            await sched.stop()

        sent = []

        async def fake_pipeline(_enc, _sched, req):
            req[stage_metrics.STAGE_KEY]["e_vit_ms"] = 12.0
            return None

        async def capture(_sock, payload):
            sent.append(unwrap_from_pickle(payload))

        with (
            patch.object(encoder_runtime, "execute_encode_pipeline", fake_pipeline),
            patch.object(encoder_runtime, "async_sock_send", capture),
        ):
            await encoder_runtime._dp_worker_handle_request(
                SimpleNamespace(),
                None,
                object(),
                asyncio.Lock(),
                0,
                {"req_id": "d", stage_metrics.STAGE_KEY: {"e_dispatch_ms": 0.5}},
                "encode",
            )
        assert sent[0]["_epd_stage"] == {"e_dispatch_ms": 0.5, "e_vit_ms": 12.0}

    with envs.SGLANG_EPD_STAGE_METRICS.override(True):
        asyncio.run(run())


def _mock_e_server():
    async def handle_encode_bin(request: aiohttp.web.Request):
        req = unpack_encode_bin(await request.read())
        emb = torch.ones((4, 8), dtype=torch.float32)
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
                [pickle.dumps(meta.copy_without_embedding()), emb.numpy()]
            )
        finally:
            push.close(linger=1000)
        return aiohttp.web.json_response({"epd_stage": E_STAGE})

    app = aiohttp.web.Application()
    app.router.add_post("/encode_bin", handle_encode_bin)
    return app


def test_p_attaches_item_stages_and_logs_one_record(caplog):
    async def run():
        runner = aiohttp.web.AppRunner(_mock_e_server())
        await runner.setup()
        site = aiohttp.web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        r = MMReceiverHTTP.__new__(MMReceiverHTTP)
        r.host = "127.0.0.1"
        r.encode_urls = [url]
        r.bootstrap_server = None
        r.recv_timeout = 10.0
        r._active_parts = {}
        r._tokenizer_recv_socket = None
        r._tokenizer_recv_port = None
        r._tokenizer_recv_task = None
        r._http_session = None
        r._dropped_stale_embeddings = 0
        spec = EncodeItemSpec(
            item_index=0,
            modality=Modality.IMAGE,
            payload=b"img",
            expected_grid_thw=(1, 2, 2),
            patch_count=4,
        )
        try:
            [res] = await r.encode_and_recv_items("req", [spec])
        finally:
            await r.close_tokenizer_receiver()
            await runner.cleanup()
        return res

    with (
        envs.SGLANG_EPD_STAGE_METRICS.override(True),
        caplog.at_level(logging.INFO, logger=stage_metrics.__name__),
    ):
        res = asyncio.run(run())

    assert res.stage["e"] == E_STAGE
    assert res.stage["p_remote_wait_ms"] > 0
    assert res.stage["p_recv_materialize_ms"] >= 0
    assert res.stage["p_embedding_bytes"] == 4 * 8 * 4
    assert res.stage["attempts"] == 1 and res.stage["router"] is False
    lines = [m for m in caplog.messages if m.startswith("EPD_STAGE ")]
    assert len(lines) == 1
    record = json.loads(lines[0][len("EPD_STAGE ") :])
    assert record["side"] == "p" and record["req_id"] == "req"
    assert record["n_items"] == 1 and record["critical_item"] == 0
    assert record["items"][0]["e"] == E_STAGE


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__]))
