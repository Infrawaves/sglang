"""CPU-only unit tests for DP worker inflight semaphore and control-plane liveness (F-DP-02 / T1-DP-02)."""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import torch
import zmq
import zmq.asyncio

from sglang.srt.disaggregation.encoder import http_server
from sglang.srt.disaggregation.encoder import runtime as encoder_runtime
from sglang.srt.disaggregation.encoder import server as encoder_server
from sglang.srt.disaggregation.encoder.receiver import EmbeddingData
from sglang.srt.disaggregation.encoder.wire import pack_encode_bin
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    async_sock_recv,
    async_sock_send,
    wrap_as_pickle,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.utils.network import get_zmq_socket
from sglang.srt.utils.serialization import safe_pickle_loads
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_fake_encoder():
    enc = SimpleNamespace(
        model_type="qwen2_vl",
        encode_dispatch_lock=asyncio.Lock(),
        transfer_backend="zmq_to_tokenizer",
        profiler=None,
        abandoned_req_ids=set(),
        registered_destinations=[],
    )
    enc.has_pending_embeddings = lambda: False
    enc.supports_modality = lambda _modality: False
    enc.clear_abandoned_request = lambda req_id: enc.abandoned_req_ids.discard(req_id)

    async def _release_request(req_id: str, **_kwargs) -> None:
        enc.abandoned_req_ids.discard(req_id)

    async def _abandon_request(req_id: str) -> None:
        enc.abandoned_req_ids.add(req_id)

    async def _register_embedding_destinations(
        req_id: str, receive_count: int, receive_urls: list[str]
    ) -> None:
        enc.registered_destinations.append((req_id, receive_count, receive_urls))

    enc.release_request = _release_request
    enc.abandon_request = _abandon_request
    enc.register_embedding_destinations = _register_embedding_destinations
    return enc


def _make_fake_scheduler():
    sched = SimpleNamespace(
        inflight_patches=0,
        pending_queue=asyncio.Queue(),
        _worker_task=None,
    )
    sched.start = lambda: None
    sched.cancel_queued = lambda _req_id: False
    sched.is_executing = lambda _req_id: False

    async def _wait_execution_finished(_req_id: str) -> None:
        return None

    sched.wait_execution_finished = _wait_execution_finished
    return sched


def _encode_req(req_id: str) -> dict:
    return {
        "req_id": req_id,
        "modality": "IMAGE",
        "num_parts": 1,
        "part_idx": 0,
        "mm_items": [{"bytes": b"x"}],
        "patch_count": 64,
    }


@contextlib.asynccontextmanager
async def _running_dp_worker(
    *,
    max_inflight: int,
    fake_enc=None,
    fake_sched=None,
    fake_execute_encode_pipeline=None,
    fake_handle_request=None,
):
    if fake_enc is None:
        fake_enc = _make_fake_encoder()
    if fake_sched is None:
        fake_sched = _make_fake_scheduler()

    tag = uuid.uuid4().hex[:10]
    ipc_files = [
        f"/tmp/dp_test_{tag}_dispatch",
        f"/tmp/dp_test_{tag}_release",
        f"/tmp/dp_test_{tag}_result",
    ]
    dispatch_path = f"ipc://{ipc_files[0]}"
    release_path = f"ipc://{ipc_files[1]}"
    result_path = f"ipc://{ipc_files[2]}"

    parent_ctx = zmq.asyncio.Context(2)
    dispatch_sock = get_zmq_socket(parent_ctx, zmq.PUSH, dispatch_path, True)
    release_sock = get_zmq_socket(parent_ctx, zmq.PUSH, release_path, True)
    result_sock = get_zmq_socket(parent_ctx, zmq.PULL, result_path, True)

    fake_obs = SimpleNamespace(enable_metrics=False, extra_metric_labels=None)

    patches = [
        patch.object(encoder_runtime, "MMEncoder", return_value=fake_enc),
        patch.object(encoder_runtime, "EncoderScheduler", return_value=fake_sched),
        patch.object(encoder_runtime, "get_observability", return_value=fake_obs),
        patch.object(
            encoder_runtime,
            "_resolve_encoder_batch_policy",
            return_value=(min(2, max_inflight), False),
        ),
        envs.SGLANG_ENCODER_DP_WORKER_MAX_INFLIGHT.override(max_inflight),
    ]
    if fake_execute_encode_pipeline is not None:
        patches.append(
            patch.object(
                encoder_runtime,
                "execute_encode_pipeline",
                side_effect=fake_execute_encode_pipeline,
            )
        )
    if fake_handle_request is not None:
        patches.append(
            patch.object(
                encoder_runtime,
                "_dp_worker_handle_request",
                side_effect=fake_handle_request,
            )
        )

    worker_task = None
    with contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        worker_task = asyncio.create_task(
            encoder_runtime.run_dp_worker(
                server_args=SimpleNamespace(),
                dp_rank=0,
                gpu_id=0,
                dispatch_path=dispatch_path,
                release_path=release_path,
                result_path=result_path,
            )
        )
        # Let run_dp_worker initialize its sockets and start loops.
        await asyncio.sleep(0.05)
        try:
            yield SimpleNamespace(
                dispatch_sock=dispatch_sock,
                release_sock=release_sock,
                result_sock=result_sock,
                worker_task=worker_task,
                enc=fake_enc,
                sched=fake_sched,
            )
        finally:
            if worker_task is not None and not worker_task.done():
                worker_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await worker_task
            parent_ctx.destroy(linger=0)
            for path in ipc_files:
                with contextlib.suppress(OSError):
                    os.unlink(path)


async def _recv_until(
    result_sock,
    target_req_ids: set[str],
    *,
    timeout: float = 5.0,
    collected: dict[str, dict] | None = None,
) -> dict[str, dict]:
    if collected is None:
        collected = {}
    deadline = time.monotonic() + timeout
    while not target_req_ids.issubset(collected.keys()):
        remaining = deadline - time.monotonic()
        assert remaining > 0, (
            f"Timed out waiting for {sorted(target_req_ids - collected.keys())}; "
            f"got {sorted(collected.keys())}"
        )
        msg = await asyncio.wait_for(async_sock_recv(result_sock), timeout=remaining)
        collected[msg["req_id"]] = msg
    return collected


@pytest.mark.parametrize("dp", [False, True])
@pytest.mark.parametrize(
    "backend,modality",
    [
        ("zmq_to_tokenizer", "IMAGE"),
        ("zmq_to_tokenizer", "VIDEO"),
        ("zmq_to_tokenizer", "AUDIO"),
        ("zmq_to_scheduler", "IMAGE"),
        ("mooncake", "IMAGE"),
    ],
)
def test_encode_bin_scheduled_delivery(dp, backend, modality):
    """Exercise HTTP -> real scheduler -> send, replacing just the GPU forward."""

    async def run():
        enc = encoder_server.MMEncoder.__new__(encoder_server.MMEncoder)
        enc.rank = 0
        enc.model_type = "kimi_k3"
        enc.transfer_backend = backend
        enc.encode_dispatch_lock = asyncio.Lock()
        enc.req_states = {}
        enc.abandoned_req_ids = set()
        enc.send_timeout = 2
        enc.scheduler_send_locks = {}
        enc.scheduler_send_sockets = {}
        enc.delivery = (
            encoder_server.MooncakeDelivery(enc)
            if backend == "mooncake"
            else encoder_server.ZmqDelivery(
                enc, cleanup_receive_state=backend == "zmq_to_scheduler"
            )
        )
        embedding = torch.ones((2, 4))

        async def stage(req_id, num_parts, part_idx, modality, **kwargs):
            state = enc._acquire_encode_ref(req_id)
            enc._stage_embedding(
                EmbeddingData(req_id, num_parts, part_idx, None, modality, embedding)
            )
            await enc._release_encode_ref(state)
            return (embedding.nbytes, *embedding.shape, None, None)

        async def batch_encode(requests, modality):
            return [
                await stage(req["req_id"], req["num_parts"], req["part_idx"], modality)
                for req in requests
            ]

        enc.encode = stage
        enc.batch_encode = batch_encode
        enc.send = AsyncMock(wraps=enc.send)
        sched = encoder_runtime.EncoderScheduler(enc, [], max_batch_size=2)
        async with contextlib.AsyncExitStack() as stack:
            enc.context = zmq.asyncio.Context()
            stack.callback(enc.context.destroy, linger=0)
            stack.callback(enc._get_zmq_wait_executor().shutdown)
            stack.push_async_callback(sched.stop)
            stack.enter_context(
                get_context().override_server_args(encoder_transfer_backend=backend)
            )
            stack.enter_context(
                patch.object(
                    encoder_server,
                    "meta_registry",
                    encoder_server.EncoderMetaRegistry(wait_timeout=2, sweep_timeout=2),
                )
            )
            dispatcher = None
            if dp:
                w = await stack.enter_async_context(
                    _running_dp_worker(max_inflight=2, fake_enc=enc, fake_sched=sched)
                )
                dispatcher = encoder_runtime.DPDispatcher(
                    1, [w.dispatch_sock], [w.release_sock], w.result_sock, []
                )
                listener = asyncio.create_task(dispatcher._result_listener())
                stack.push_async_callback(
                    asyncio.gather, listener, return_exceptions=True
                )
                stack.callback(listener.cancel)
            else:
                sched.start()
            stack.enter_context(
                patch.multiple(
                    http_server,
                    encoder=enc,
                    encoder_scheduler=sched,
                    dp_dispatcher=dispatcher,
                )
            )
            pulls = [
                enc.context.socket(zmq.PULL)
                for _ in range(2 if backend == "zmq_to_scheduler" else 1)
            ]
            ports = [s.bind_to_random_port("tcp://127.0.0.1") for s in pulls]
            header = dict(
                req_id="delivery",
                num_parts=3,
                part_idx=1,
                modality=modality,
                prefill_host="127.0.0.1",
                embedding_port=ports if backend == "zmq_to_scheduler" else ports[0],
                items=[{}],
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=http_server.app),
                base_url="http://encoder",
            ) as client:
                resp = await asyncio.wait_for(
                    client.post(
                        "/encode_bin", content=pack_encode_bin(header, [b"media"])
                    ),
                    timeout=5,
                )
            assert resp.status_code == 200, resp.text
            assert sched.inflight_patches == 0
            if backend == "mooncake":
                content = resp.json()
                for key in header.keys() - {"items"}:
                    assert content[key] == header[key]
                assert "mm_items" not in content
                enc.send.assert_not_awaited()
                await enc.release_request(header["req_id"])
            else:
                assert enc.send.await_count == len(ports)
                for pull in pulls:
                    meta, data = await asyncio.wait_for(
                        pull.recv_multipart(), timeout=2
                    )
                    part = safe_pickle_loads(meta)
                    assert part.req_id == "delivery"
                    assert (part.part_idx, part.num_parts) == (1, 3)
                    assert data == embedding.numpy().tobytes()
                    assert not await pull.poll(timeout=10)
            assert not enc.req_states

    asyncio.run(run())


def test_dp_worker_health_encode_not_starved_when_max_inflight_saturated():
    """T1-DP-02: saturating max_inflight=4 with slow encodes (plus a 5th queued
    encode ahead of health_encode) must not starve health_encode."""

    async def run():
        fake_enc = _make_fake_encoder()
        fake_sched = _make_fake_scheduler()
        encode_gate = asyncio.Event()
        all_four_active = asyncio.Event()
        active_encodes = 0
        max_active_encodes = 0
        started_order: list[str] = []

        async def _slow_encode(_enc, _sched, req: dict):
            nonlocal active_encodes, max_active_encodes
            req_id = req["req_id"]
            started_order.append(req_id)
            active_encodes += 1
            max_active_encodes = max(max_active_encodes, active_encodes)
            fake_sched.inflight_patches += int(req.get("patch_count", 1))
            if active_encodes == 4:
                all_four_active.set()
            try:
                await encode_gate.wait()
                return {"req_id": req_id, "ok": True}
            finally:
                fake_sched.inflight_patches = max(
                    0, fake_sched.inflight_patches - int(req.get("patch_count", 1))
                )
                active_encodes -= 1

        async with _running_dp_worker(
            max_inflight=4,
            fake_enc=fake_enc,
            fake_sched=fake_sched,
            fake_execute_encode_pipeline=_slow_encode,
        ) as w:
            # 1. Saturate all 4 inflight_sem slots with slow encode calls.
            for i in range(1, 5):
                await async_sock_send(
                    w.dispatch_sock, wrap_as_pickle(_encode_req(f"enc-{i}"))
                )
            await asyncio.wait_for(all_four_active.wait(), timeout=2.0)
            assert active_encodes == 4
            assert max_active_encodes == 4

            # 2. Send a 5th encode ahead of health_encode on the same recv_sock
            #    to verify no head-of-line blocking, then send health_encode.
            await async_sock_send(
                w.dispatch_sock, wrap_as_pickle(_encode_req("enc-5"))
            )
            t_health_start = time.monotonic()
            await async_sock_send(
                w.dispatch_sock,
                wrap_as_pickle({"_dp_type": "health_encode", "req_id": "health-1"}),
            )

            collected: dict[str, dict] = {}
            await _recv_until(
                w.result_sock, {"health-1"}, timeout=2.0, collected=collected
            )
            health_elapsed = time.monotonic() - t_health_start
            assert health_elapsed < 2.0
            assert collected["health-1"]["_dp_type"] == "health_encode"
            assert "_error" not in collected["health-1"]

            # enc-5 must still be waiting on inflight_sem while enc-1..4 hold slots.
            assert active_encodes == 4
            assert max_active_encodes == 4
            assert "enc-5" not in started_order

            # 3. Unblock enc-1..4 and verify enc-5 proceeds and completes cleanly.
            encode_gate.set()
            await _recv_until(
                w.result_sock,
                {"enc-1", "enc-2", "enc-3", "enc-4", "enc-5"},
                timeout=3.0,
                collected=collected,
            )
            for i in range(1, 6):
                assert "_error" not in collected[f"enc-{i}"]
            assert active_encodes == 0
            assert max_active_encodes == 4
            assert started_order[-1] == "enc-5"

            # 4. Verify all 4 slots released cleanly by saturating all 4 slots again.
            encode_gate.clear()
            all_four_active.clear()
            for i in range(6, 10):
                await async_sock_send(
                    w.dispatch_sock, wrap_as_pickle(_encode_req(f"enc-{i}"))
                )
            await asyncio.wait_for(all_four_active.wait(), timeout=2.0)
            assert active_encodes == 4
            encode_gate.set()
            await _recv_until(
                w.result_sock,
                {"enc-6", "enc-7", "enc-8", "enc-9"},
                timeout=3.0,
                collected=collected,
            )
            assert active_encodes == 0
            assert max_active_encodes == 4

    asyncio.run(run())


def test_dp_worker_control_messages_bypass_inflight_sem():
    """start_profile, register_destinations, wait_metadata, and send must also
    bypass inflight_sem even behind queued encode requests."""

    async def run():
        fake_enc = _make_fake_encoder()
        encode_gate = asyncio.Event()
        two_active = asyncio.Event()
        active_encodes = 0
        max_active_encodes = 0
        handled_types: list[tuple[str, str]] = []

        async def _fake_handle(
            enc,
            sched,
            send_sock,
            send_lock,
            dp_rank,
            req: dict,
            dp_type: str,
            release_tracker=None,
        ):
            nonlocal active_encodes, max_active_encodes
            req_id = req.get("req_id", "")
            handled_types.append((req_id, dp_type))
            if dp_type == "encode":
                active_encodes += 1
                max_active_encodes = max(max_active_encodes, active_encodes)
                if active_encodes == 2:
                    two_active.set()
                try:
                    await encode_gate.wait()
                finally:
                    active_encodes -= 1
            envelope = {"req_id": req_id, "_dp_type": dp_type, "content": None}
            for key_name in (
                "_dp_send_key",
                "_dp_register_key",
                "_dp_metadata_key",
            ):
                if req.get(key_name) is not None:
                    envelope[key_name] = req[key_name]
            async with send_lock:
                await async_sock_send(send_sock, wrap_as_pickle(envelope))

        async with _running_dp_worker(
            max_inflight=2,
            fake_enc=fake_enc,
            fake_handle_request=_fake_handle,
        ) as w:
            await async_sock_send(
                w.dispatch_sock, wrap_as_pickle(_encode_req("enc-1"))
            )
            await async_sock_send(
                w.dispatch_sock, wrap_as_pickle(_encode_req("enc-2"))
            )
            await asyncio.wait_for(two_active.wait(), timeout=2.0)

            # Queue enc-3 ahead of control/follow-up messages.
            await async_sock_send(
                w.dispatch_sock, wrap_as_pickle(_encode_req("enc-3"))
            )
            control_msgs = [
                {"_dp_type": "start_profile", "req_id": "prof-1"},
                {
                    "_dp_type": "register_destinations",
                    "req_id": "enc-3",
                    "_dp_register_key": "reg-k",
                    "receive_count": 1,
                    "receive_url": "tcp://127.0.0.1:1234",
                },
                {
                    "_dp_type": "wait_metadata",
                    "req_id": "enc-3",
                    "_dp_metadata_key": "meta-k",
                },
                {
                    "_dp_type": "send",
                    "req_id": "enc-0",
                    "_dp_send_key": "send-k",
                },
            ]
            for msg in control_msgs:
                await async_sock_send(w.dispatch_sock, wrap_as_pickle(msg))

            collected: dict[str, dict] = {}
            deadline = time.monotonic() + 2.0
            seen_controls: list[str] = []
            while len(seen_controls) < len(control_msgs):
                remaining = deadline - time.monotonic()
                assert remaining > 0
                env = await asyncio.wait_for(
                    async_sock_recv(w.result_sock), timeout=remaining
                )
                seen_controls.append(env["_dp_type"])
                collected[f"{env['_dp_type']}:{env['req_id']}"] = env

            assert set(seen_controls) == {
                "start_profile",
                "register_destinations",
                "wait_metadata",
                "send",
            }
            assert active_encodes == 2
            assert max_active_encodes == 2
            assert ("enc-3", "encode") not in handled_types

            encode_gate.set()
            await _recv_until(
                w.result_sock, {"enc-1", "enc-2", "enc-3"}, timeout=3.0
            )
            assert active_encodes == 0
            assert max_active_encodes == 2

    asyncio.run(run())


def test_dp_worker_inflight_slots_released_on_exception_cancellation_and_shutdown():
    """Exceptions and CancelledError inside encode tasks must release inflight_sem
    exactly once, and worker shutdown must cancel queued/running tasks cleanly."""

    async def run():
        gate_ok = asyncio.Event()
        two_ok_active = asyncio.Event()
        active_ok = 0
        max_active_ok = 0
        shutdown_gate = asyncio.Event()
        one_shutdown_active = asyncio.Event()

        async def _exec(_enc, _sched, req: dict):
            nonlocal active_ok, max_active_ok
            req_id = req["req_id"]
            if req_id == "enc-err":
                raise RuntimeError("boom")
            if req_id == "enc-cancel":
                raise asyncio.CancelledError()
            if req_id.startswith("enc-ok-"):
                active_ok += 1
                max_active_ok = max(max_active_ok, active_ok)
                if active_ok == 2:
                    two_ok_active.set()
                try:
                    await gate_ok.wait()
                    return {"req_id": req_id}
                finally:
                    active_ok -= 1
            if req_id.startswith("enc-shutdown-"):
                one_shutdown_active.set()
                await shutdown_gate.wait()
            return {"req_id": req_id}

        async with _running_dp_worker(
            max_inflight=2,
            fake_execute_encode_pipeline=_exec,
        ) as w:
            # Trigger both an exception (caught inside _dp_worker_handle_request)
            # and a CancelledError (unwinding directly through _run's finally).
            await async_sock_send(
                w.dispatch_sock, wrap_as_pickle(_encode_req("enc-err"))
            )
            await async_sock_send(
                w.dispatch_sock, wrap_as_pickle(_encode_req("enc-cancel"))
            )

            collected = await _recv_until(w.result_sock, {"enc-err"}, timeout=2.0)
            assert collected["enc-err"]["_error"] == "boom"
            await asyncio.sleep(0.05)

            # Both slots (max_inflight=2) must be free and run concurrently.
            await async_sock_send(
                w.dispatch_sock, wrap_as_pickle(_encode_req("enc-ok-1"))
            )
            await async_sock_send(
                w.dispatch_sock, wrap_as_pickle(_encode_req("enc-ok-2"))
            )
            await asyncio.wait_for(two_ok_active.wait(), timeout=2.0)
            assert active_ok == 2
            assert max_active_ok == 2

            gate_ok.set()
            await _recv_until(
                w.result_sock,
                {"enc-ok-1", "enc-ok-2"},
                timeout=2.0,
                collected=collected,
            )
            assert active_ok == 0

            # Leave tasks both running and queued in encode_queue on worker shutdown.
            for i in range(1, 5):
                await async_sock_send(
                    w.dispatch_sock, wrap_as_pickle(_encode_req(f"enc-shutdown-{i}"))
                )
            await asyncio.wait_for(one_shutdown_active.wait(), timeout=2.0)

        # Context manager cancelled worker_task and exited cleanly without errors.
        assert w.worker_task.done()

    asyncio.run(run())


def test_dp_worker_pre_released_encode_drops_request_payload():
    async def run():
        fake_enc = _make_fake_encoder()
        released = asyncio.Event()
        original_release = fake_enc.release_request

        async def release_request(req_id: str, **kwargs) -> None:
            await original_release(req_id, **kwargs)
            released.set()

        fake_enc.release_request = release_request
        async with _running_dp_worker(max_inflight=2, fake_enc=fake_enc) as w:
            req_id = "pre-1"
            await async_sock_send(
                w.release_sock, wrap_as_pickle({"req_id": req_id})
            )
            await asyncio.wait_for(released.wait(), timeout=2.0)
            await async_sock_send(
                w.dispatch_sock, wrap_as_pickle(_encode_req(req_id))
            )
            await _recv_until(w.result_sock, {req_id}, timeout=2.0)
            await asyncio.sleep(0.05)
            frames = [
                frame
                for frame in w.worker_task.get_stack()
                if frame.f_code.co_name == "run_dp_worker"
            ]
            assert frames
            assert frames[0].f_locals.get("request") is None

    asyncio.run(run())


def test_dp_worker_generation_scopes_release_and_result():
    async def run():
        enc = _make_fake_encoder()
        released = asyncio.Event()
        enc.release_request = AsyncMock(side_effect=lambda *_: released.set())
        async with _running_dp_worker(max_inflight=1, fake_enc=enc) as w:
            rid = "reuse"
            await async_sock_send(
                w.release_sock, wrap_as_pickle({"req_id": rid, "_dp_generation": 5})
            )
            await asyncio.wait_for(released.wait(), 2)
            await async_sock_send(
                w.dispatch_sock,
                wrap_as_pickle(dict(_encode_req(rid), _dp_generation=5)),
            )
            ack = (await _recv_until(w.result_sock, {rid}, timeout=2))[rid]
            assert ack["_dp_type"] == encoder_runtime._DP_RELEASE_ACK
            assert ack.get("_dp_generation") == 5
            with patch.object(
                encoder_runtime, "execute_encode_pipeline", AsyncMock(return_value=None)
            ):
                await async_sock_send(
                    w.dispatch_sock,
                    wrap_as_pickle(dict(_encode_req(rid), _dp_generation=6)),
                )
                reply = (await _recv_until(w.result_sock, {rid}, timeout=2))[rid]
                assert reply["_dp_type"] == "encode"
                assert reply["_dp_generation"] == 6
                assert not reply.get("_error")

    asyncio.run(run())


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
