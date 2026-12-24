import asyncio
import pickle
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import zmq
import zmq.asyncio
from fastapi import HTTPException

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.disaggregation.encoder.receiver import (
    EmbeddingData,
    MMReceiverHTTP,
    WaitingMMRequestStatus,
    WaitingZmqRequest,
)
from sglang.srt.disaggregation.encoder.server import MMEncoder
from sglang.srt.managers.tokenizer_manager import (
    _reject_missing_dispatched_encoder_embedding,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_context, publish, reset_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


def test_epd_rejection_reads_the_resolved_transfer_backend():
    """This guard fires on the *resolved* backend.

    The record is produced by actual resolution -- a language-only Kimi-K3
    launch at TP2, whose `encoder_transfer_backend` starts at the argument
    default `"auto"` and is filled in by `resolve_encoder_transfer_backend` to
    `"zmq_to_tokenizer"`. The guard
    reads that resolved value out of the published bags, so the rejection
    survives the record going raw: what a reader must never do is go back to
    the record for this field.
    Fixed doubles cannot trip on that change, so the record here must come
    from resolution, not a SimpleNamespace.
    """
    import json
    import os
    import shutil
    import tempfile

    from sglang.srt.server_args import ServerArgs

    def env_field_flags():
        from sglang.srt.environ import EnvField, envs

        return {
            name: field._set_to_none
            for klass in reversed(type(envs).__mro__)
            for name, field in vars(klass).items()
            if isinstance(field, EnvField)
        }

    config_dir = tempfile.mkdtemp(prefix="epd_tripwire_")
    try:
        payload = {
            "architectures": ["KimiK3ForConditionalGeneration"],
            "model_type": "kimi_k3",
            "text_config": {
                "architectures": ["DeepseekV3ForCausalLM"],
                "model_type": "deepseek_v3",
                "hidden_size": 16,
                "intermediate_size": 32,
                "moe_intermediate_size": 32,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "num_hidden_layers": 2,
                "n_routed_experts": 8,
                "n_shared_experts": 1,
                "num_experts_per_tok": 2,
                "first_k_dense_replace": 1,
                "vocab_size": 128,
                "max_position_embeddings": 2048,
                "kv_lora_rank": 8,
                "q_lora_rank": 8,
                "qk_nope_head_dim": 8,
                "qk_rope_head_dim": 8,
                "v_head_dim": 8,
                "topk_method": "greedy",
                "scoring_func": "softmax",
            },
            "vision_config": {
                "model_type": "kimi_k3_vision",
                "hidden_size": 16,
                "num_heads": 2,
                "depth": 2,
                "patch_size": 14,
                "merge_kernel_size": [2, 2],
            },
        }
        with open(os.path.join(config_dir, "config.json"), "w") as handle:
            json.dump(payload, handle)
        environ_before = dict(os.environ)
        flags_before = env_field_flags()
        try:
            resolved = ServerArgs(
                model_path=config_dir,
                device="cuda",
                random_seed=42,
                language_only=True,
                tp_size=2,
                # Resolution branches on the host device for the hybrid
                # state-cache sizing (extra_buffer asserts a GPU stack, which
                # the CPU CI runner does not have); the guard under test reads
                # `encoder_transfer_backend`, independent of that branch, so
                # pin the strategy every host can resolve.
                mamba_radix_cache_strategy="no_buffer",
                disable_overlap_schedule=True,
            )
            resolved.resolve_once()
        finally:
            os.environ.clear()
            os.environ.update(environ_before)
            from sglang.srt.environ import envs

            for name, was_none in flags_before.items():
                getattr(type(envs), name)._set_to_none = was_none
    finally:
        shutil.rmtree(config_dir, ignore_errors=True)

    assert resolution_result(resolved, "encoder_transfer_backend") == "zmq_to_tokenizer"
    # Publish that record: the guard reads the resolved value out of the bags,
    # so a raw record does not silently disable the rejection.
    publish(resolved, role="tokenizer")
    try:
        request = SimpleNamespace(need_wait_for_mm_inputs=True)
        with pytest.raises(HTTPException) as exc_info:
            _reject_missing_dispatched_encoder_embedding(request, None)
        assert getattr(exc_info.value, "status_code", None) == 503
    finally:
        reset_context()


def test_epd_scheduler_contains_invalid_embedding_part_metadata():
    waiting = WaitingZmqRequest.__new__(WaitingZmqRequest)
    waiting.rid = "request"
    waiting.recv_req = SimpleNamespace(rid="request")
    waiting.status = WaitingMMRequestStatus.PENDING
    waiting.recv_embedding_data = None
    waiting.model_type = None
    waiting._fail_and_release = Mock()
    invalid = EmbeddingData(
        req_id="request_local_part_2",
        num_parts=2,
        part_idx=2,
        grid_dim=None,
        modality=Modality.IMAGE,
        embedding=torch.ones(1, 2),
    )

    waiting.consume_parts(
        [pickle.dumps(invalid.copy_without_embedding()), invalid.embedding.numpy()]
    )

    waiting._fail_and_release.assert_called_once()


def test_epd_tokenizer_contains_duplicate_embedding_part():
    class FakeSocket:
        def __init__(self, messages):
            self.messages = messages
            self.closed = False

        async def recv_multipart(self, copy=False):
            return self.messages.pop(0)

        def close(self):
            self.closed = True

    async def run_test():
        embedding = torch.tensor([[1.0, 2.0]])
        part = EmbeddingData(
            req_id="request_local_part_0",
            num_parts=2,
            part_idx=0,
            grid_dim=torch.tensor([[1, 2, 2]]),
            modality=Modality.IMAGE,
            embedding=embedding,
        )
        frame = [pickle.dumps(part.copy_without_embedding()), embedding.numpy()]
        socket = FakeSocket([frame, frame])
        receiver = MMReceiverHTTP.__new__(MMReceiverHTTP)
        receiver.model_type = None

        result = await receiver._recv_mm_data(
            "request", socket, SimpleNamespace(), "prompt"
        )

        assert result is None
        assert socket.closed

    asyncio.run(run_test())


def test_epd_tokenizer_ignores_foreign_part_before_current_embedding():
    class FakeSocket:
        def __init__(self, messages):
            self.messages = list(messages)
            self.closed = False

        async def recv_multipart(self, copy=False):
            return self.messages.pop(0)

        def close(self):
            self.closed = True

    async def run_test():
        stale_error = EmbeddingData(
            req_id="stale_local_part_0",
            num_parts=1,
            part_idx=0,
            grid_dim=None,
            modality=Modality.IMAGE,
            error_msg="stale failure",
            error_code=500,
        )
        embedding = torch.tensor([[1.0, 2.0]])
        current = EmbeddingData(
            req_id="current_local_part_0",
            num_parts=1,
            part_idx=0,
            grid_dim=None,
            modality=Modality.IMAGE,
            embedding=embedding,
        )
        socket = FakeSocket(
            [
                [pickle.dumps(stale_error)],
                [pickle.dumps(current.copy_without_embedding()), embedding.numpy()],
            ]
        )
        receiver = MMReceiverHTTP.__new__(MMReceiverHTTP)
        receiver.model_type = None
        processor = SimpleNamespace(
            get_mm_data=lambda _prompt, embeddings, **_kwargs: embeddings,
            get_validated_mm_data=lambda _prompt, embeddings, **_kwargs: embeddings,
        )

        result = await receiver._recv_mm_data("current", socket, processor, "prompt")

        torch.testing.assert_close(result[Modality.IMAGE], embedding)
        assert socket.closed

    asyncio.run(run_test())


def test_epd_scheduler_routes_many_requests_over_one_receive_socket():
    context = zmq.Context()
    receiver = MMReceiverHTTP.__new__(MMReceiverHTTP)
    receiver.scheduler_recv_socket = context.socket(zmq.PULL)
    port = receiver.scheduler_recv_socket.bind_to_random_port("tcp://127.0.0.1")
    received = []

    class Sink:
        def consume_parts(self, parts):
            received.append(pickle.loads(parts[0]).req_id)

    receiver.waiting_by_rid = {f"rid-{i}": Sink() for i in range(32)}
    sender = context.socket(zmq.PUSH)
    try:
        sender.connect(f"tcp://127.0.0.1:{port}")
        sender.send_multipart([b"not a pickle"])
        sender.send_multipart([pickle.dumps("not embedding data")])
        for i in range(32):
            mm_data = EmbeddingData(
                req_id=f"rid-{i}_local_part_0",
                num_parts=1,
                part_idx=0,
                grid_dim=None,
                modality=Modality.IMAGE,
                error_msg="probe",
                error_code=599,
            )
            sender.send_multipart([pickle.dumps(mm_data)])

        deadline = time.monotonic() + 2
        while len(received) < 32 and time.monotonic() < deadline:
            receiver._drain_scheduler_embeddings()
            time.sleep(0.01)
        assert received == [f"rid-{i}_local_part_0" for i in range(32)]
    finally:
        sender.close(linger=0)
        receiver.scheduler_recv_socket.close(linger=0)
        context.term()


def test_epd_encoder_reuses_scheduler_zmq_peer():
    async def send_twice():
        context = zmq.asyncio.Context()
        receiver = context.socket(zmq.PULL)
        port = receiver.bind_to_random_port("tcp://127.0.0.1")
        encoder = MMEncoder.__new__(MMEncoder)
        config_override = get_context().override_server_args(
            encoder_transfer_backend="zmq_to_scheduler"
        )
        with config_override as server_args:
            encoder.server_args = server_args
            encoder.transfer_backend = "zmq_to_scheduler"
            encoder.use_mooncake = False
            encoder.send_timeout = 3
            encoder.context = context
            encoder.scheduler_send_sockets = {}
            encoder.scheduler_send_locks = {}
            mm_data = EmbeddingData(
                req_id="test-rid_local_part_0",
                num_parts=1,
                part_idx=0,
                grid_dim=None,
                modality=Modality.IMAGE,
                error_msg="probe",
                error_code=599,
            )
            try:
                for _ in range(2):
                    await encoder._send(None, mm_data, url=f"127.0.0.1:{port}")
                    parts = await asyncio.wait_for(receiver.recv_multipart(), timeout=1)
                    assert pickle.loads(parts[0]).req_id == mm_data.req_id
                assert len(encoder.scheduler_send_sockets) == 1
            finally:
                for socket in encoder.scheduler_send_sockets.values():
                    socket.close(linger=0)
                receiver.close(linger=0)
                context.term()

    asyncio.run(send_twice())


def test_epd_encoder_pipelines_zero_copy_sends_per_peer():
    class FakeTracker:
        done = False

        def __init__(self, release):
            self.release = release

        def wait(self, timeout):
            assert self.release.wait(timeout)

    class FakeSocket:
        def __init__(self, release, second_queued):
            self.release = release
            self.second_queued = second_queued
            self.send_count = 0

        def setsockopt(self, *_args):
            pass

        def connect(self, _endpoint):
            pass

        def close(self, **_kwargs):
            pass

        async def send_multipart(self, _frames, **_kwargs):
            self.send_count += 1
            if self.send_count == 2:
                self.second_queued.set()
            return FakeTracker(self.release)

    class FakeContext:
        def __init__(self, socket):
            self.socket_instance = socket

        def socket(self, _socket_type):
            return self.socket_instance

    async def run_test():
        release = threading.Event()
        second_queued = asyncio.Event()
        socket = FakeSocket(release, second_queued)
        encoder = MMEncoder.__new__(MMEncoder)
        config_override = get_context().override_server_args(
            encoder_transfer_backend="zmq_to_scheduler"
        )
        with config_override as server_args:
            encoder.server_args = server_args
            encoder.transfer_backend = "zmq_to_scheduler"
            encoder.use_mooncake = False
            encoder.send_timeout = 1
            encoder.context = FakeContext(socket)
            encoder.scheduler_send_sockets = {}
            encoder.scheduler_send_locks = {}
            mm_data = EmbeddingData(
                req_id="test-rid_local_part_0",
                num_parts=1,
                part_idx=0,
                grid_dim=None,
                modality=Modality.IMAGE,
                error_msg="probe",
                error_code=599,
            )

            first = asyncio.create_task(
                encoder._send(None, mm_data, url="127.0.0.1:12345")
            )
            while socket.send_count < 1:
                await asyncio.sleep(0)
            second = asyncio.create_task(
                encoder._send(None, mm_data, url="127.0.0.1:12345")
            )
            try:
                await asyncio.wait_for(second_queued.wait(), timeout=0.5)
            finally:
                release.set()
            await asyncio.gather(first, second)

            assert socket.send_count == 2

    asyncio.run(run_test())


def test_epd_encoder_reuses_persistent_socket_for_zmq_to_tokenizer():
    async def send_twice():
        context = zmq.asyncio.Context()
        receiver = context.socket(zmq.PULL)
        port = receiver.bind_to_random_port("tcp://127.0.0.1")
        encoder = MMEncoder.__new__(MMEncoder)
        config_override = get_context().override_server_args(
            encoder_transfer_backend="zmq_to_tokenizer"
        )
        with config_override as server_args:
            encoder.server_args = server_args
            encoder.transfer_backend = "zmq_to_tokenizer"
            encoder.use_mooncake = False
            encoder.send_timeout = 3
            encoder.context = context
            encoder.scheduler_send_sockets = {}
            encoder.scheduler_send_locks = {}
            mm_data = EmbeddingData(
                req_id="test-tok-rid_local_part_0",
                num_parts=1,
                part_idx=0,
                grid_dim=None,
                modality=Modality.IMAGE,
                error_msg="probe",
                error_code=599,
            )
            try:
                for _ in range(2):
                    await encoder._send(None, mm_data, url=f"127.0.0.1:{port}")
                    parts = await asyncio.wait_for(receiver.recv_multipart(), timeout=1)
                    assert pickle.loads(parts[0]).req_id == mm_data.req_id
                assert len(encoder.scheduler_send_sockets) == 1
            finally:
                for socket in encoder.scheduler_send_sockets.values():
                    socket.close(linger=0)
                receiver.close(linger=0)
                context.term()

    asyncio.run(send_twice())


@pytest.mark.parametrize("block_send", [False, True])
def test_epd_encoder_socket_lru_eviction_and_deferred_close_on_timeout(block_send):
    """Peer PUSH sockets evict idle/LRU entries, run tracker.wait on a dedicated
    executor, and defer close() until concurrent trackers finish."""

    async def run():
        created_sockets = []

        class FakeTracker:
            done = False

            def __init__(self, fail_event=None, release_event=None):
                self.fail_event = fail_event
                self.release_event = release_event

            def wait(self, timeout):
                if self.fail_event is not None:
                    self.fail_event.wait(timeout)
                    raise zmq.Again("simulated peer stall")
                if self.release_event is not None:
                    assert self.release_event.wait(timeout)

        class FakeSocket:
            def __init__(self, trackers):
                self.trackers = list(trackers)
                self.closed = False
                self.send_count = 0

            def setsockopt(self, *_args):
                pass

            def connect(self, _endpoint):
                pass

            async def send_multipart(self, _frames, copy=False, track=True):
                assert copy is False and track is True
                self.send_count += 1
                if block_send and self.send_count == 2:
                    await sent_b.wait()
                return self.trackers.pop(0) if self.trackers else FakeTracker()

            def close(self, linger=0):
                self.closed = True

        sent_b = asyncio.Event()
        fail_a = threading.Event()
        release_b = threading.Event()
        shared_sock = FakeSocket(
            [FakeTracker(fail_event=fail_a), FakeTracker(release_event=release_b)]
        )

        class FakeContext:
            def socket(self, _sock_type):
                sock = shared_sock if not created_sockets else FakeSocket([])
                created_sockets.append(sock)
                return sock

        encoder = MMEncoder.__new__(MMEncoder)
        config_override = get_context().override_server_args(
            encoder_transfer_backend="zmq_to_tokenizer"
        )
        with config_override as server_args:
            encoder.server_args = server_args
            encoder.transfer_backend = "zmq_to_tokenizer"
            encoder.use_mooncake = False
            encoder.send_timeout = 2.0
            encoder.context = FakeContext()
            encoder.scheduler_send_sockets = {}
            encoder.scheduler_send_locks = {}
            encoder._peer_send_socket_max_entries = 2
            encoder._peer_send_socket_idle_ttl_s = 300.0

            def _mm(rid: str):
                return EmbeddingData(
                    req_id=rid,
                    num_parts=1,
                    part_idx=0,
                    grid_dim=None,
                    modality=Modality.IMAGE,
                    error_msg="probe",
                    error_code=599,
                )

            # Two concurrent sends share shared_sock; A times out while B is still waiting.
            t_a = asyncio.create_task(
                encoder._send(None, _mm("req-a"), url="127.0.0.1:41001")
            )
            t_b = asyncio.create_task(
                encoder._send(None, _mm("req-b"), url="127.0.0.1:41001")
            )
            await asyncio.sleep(0.02)
            assert shared_sock.send_count == 2
            fail_a.set()
            with pytest.raises(zmq.Again):
                await t_a
            # Retired from active map, but NOT closed yet while B is still inflight!
            assert "tcp://127.0.0.1:41001" not in encoder.scheduler_send_sockets
            assert shared_sock.closed is False
            sent_b.set()
            release_b.set()
            await t_b
            assert shared_sock.closed is True
            assert encoder._zmq_wait_executor is not None

            # Bounded LRU evicts oldest idle endpoint (max_entries=2).
            for port in (41002, 41003, 41004):
                await encoder._send(None, _mm(f"req-{port}"), url=f"127.0.0.1:{port}")
            assert len(encoder.scheduler_send_sockets) <= 2
            assert len(encoder.scheduler_send_locks) <= 2
            assert created_sockets[1].closed is True
            encoder._zmq_wait_executor.shutdown(wait=True)

    asyncio.run(run())


def test_non_dp_direct_embedding_offloads_blocking_forward_from_event_loop():
    """Synchronous ViT forward + .cpu() runs on _gpu_forward_executor so the
    FastAPI event loop stays responsive for /health during slow video encodes."""
    from sglang.srt.disaggregation.encoder.preprocessor import EncoderPreprocessResult
    from sglang.srt.disaggregation.encoder.server import EncodeContext

    async def run():
        encoder = MMEncoder.__new__(MMEncoder)
        encoder.device = "cpu"
        encoder.gpu_id = None
        encoder.model_type = "kimi_k3"
        encoder.cache_namespace = "test"
        encoder.mm_cache = None
        encoder.mm_cache_lock = asyncio.Lock()

        started = threading.Event()
        release = threading.Event()

        def slow_vit(_items):
            started.set()
            assert release.wait(timeout=2.0)
            return torch.ones((4, 8), dtype=torch.float32)

        encoder._build_model_mm_items = lambda *_a, **_kw: [object()]
        ctx = EncodeContext(
            req_id="vid-slow",
            modality=Modality.IMAGE,
            preprocess_result=EncoderPreprocessResult(
                mm_inputs={}, grid_thw=[[1, 2, 2]], token_counts=[4]
            ),
            get_feature_fn=slow_vit,
            mm_feature=None,
            num_items=1,
            items_per_req=[1],
            aux_data={},
            str_mm_hashes=None,
            use_global_cache=False,
            is_health_check=False,
        )

        with get_context().override_server_args(enable_prefix_mm_cache=False):
            task = asyncio.create_task(
                encoder._compute_direct_embedding(ctx, keep_on_gpu=False)
            )
            # Event loop must remain unblocked while slow_vit is running!
            loop_ticks = 0
            while not started.is_set():
                await asyncio.sleep(0.005)
            for _ in range(5):
                await asyncio.sleep(0.005)
                loop_ticks += 1
            assert loop_ticks == 5
            assert not task.done()
            release.set()
            emb = await task
            assert emb.shape == (4, 8)
            encoder._gpu_forward_executor.shutdown(wait=True)

    asyncio.run(run())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


@pytest.mark.parametrize(
    "arch", ["KimiK3ForConditionalGeneration", "KimiK31ForConditionalGeneration"]
)
def test_kimi_auto_backend_independent_of_tp(arch):
    from sglang.srt.server_args import resolve_encoder_transfer_backend

    for tp in (1, 8):
        assert resolve_encoder_transfer_backend("auto", arch, tp) == "zmq_to_tokenizer"
        assert resolve_encoder_transfer_backend("mooncake", arch, tp) == "mooncake"
    assert resolve_encoder_transfer_backend("auto", "other", 1) == "zmq_to_scheduler"


def test_shared_scheduler_preserves_custom_rid_suffixes():
    from sglang.srt.disaggregation.encoder.receiver import create_part_req_id

    ids = ["job", "job_dpitem_1", "job_local_part_0", "job_dpitem_1_local_part_0"]
    receiver = MMReceiverHTTP.__new__(MMReceiverHTTP)
    received = []
    receiver.waiting_by_rid = {
        rid: SimpleNamespace(consume_parts=lambda parts, key=rid: received.append(key))
        for rid in ids
    }
    messages = [
        [
            pickle.dumps(
                EmbeddingData(
                    create_part_req_id(rid, 0),
                    1,
                    0,
                    None,
                    Modality.IMAGE,
                    embedding_shape=(1,),
                )
            )
        ]
        for rid in reversed(ids)
    ]
    receiver.scheduler_recv_socket = Mock()
    receiver.scheduler_recv_socket.recv_multipart.side_effect = [*messages, zmq.Again()]
    receiver._drain_scheduler_embeddings()
    assert received == ids[::-1]


def test_grpc_scheduler_uses_exact_external_rid():
    from sglang.srt.disaggregation.encoder.receiver import (
        MMReceiverGrpc,
        WaitingZmqRequestGrpc,
    )

    rid = "job_dpitem_1"
    data = EmbeddingData(rid, 1, 0, None, Modality.IMAGE, embedding_shape=(1,))
    receiver = MMReceiverGrpc.__new__(MMReceiverGrpc)
    receiver.scheduler_recv_socket = Mock()
    receiver.scheduler_recv_socket.recv_multipart.side_effect = [
        [pickle.dumps(data)],
        zmq.Again(),
    ]
    receiver.waiting_by_rid = {"job": Mock(), rid: Mock()}
    receiver._drain_scheduler_embeddings()
    receiver.waiting_by_rid["job"].consume_parts.assert_not_called()
    receiver.waiting_by_rid[rid].consume_parts.assert_called_once()
    waiting = WaitingZmqRequestGrpc.__new__(WaitingZmqRequestGrpc)
    waiting.recv_req = SimpleNamespace(rid=rid)
    assert waiting._is_valid_embedding_part(data)


def test_completed_tracker_bypasses_saturated_executor():
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import AsyncMock

    async def run():
        enc = MMEncoder.__new__(MMEncoder)
        enc.transfer_backend = "zmq_to_tokenizer"
        enc.use_mooncake = False
        enc.send_timeout = 2
        enc.scheduler_send_sockets = {}
        enc.scheduler_send_locks = {}
        enc.context = Mock()
        tracker = SimpleNamespace(done=True, wait=Mock())
        enc.context.socket.return_value.send_multipart = AsyncMock(return_value=tracker)
        data = EmbeddingData(
            "fast", 1, 0, None, Modality.IMAGE, error_msg="probe", error_code=599
        )
        gate = threading.Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            enc._zmq_wait_executor = pool
            pool.submit(gate.wait, 2)
            task = asyncio.create_task(enc._send(None, data, url="127.0.0.1:41001"))
            try:
                await asyncio.wait({task}, timeout=0.2)
                assert task.done()
            finally:
                gate.set()
                await task

    with get_context().override_server_args(
        encoder_transfer_backend="zmq_to_tokenizer"
    ):
        asyncio.run(run())


def test_peer_lock_handoff_blocks_eviction():
    from unittest.mock import AsyncMock

    async def run():
        enc = MMEncoder.__new__(MMEncoder)
        enc.transfer_backend = "zmq_to_tokenizer"
        enc.use_mooncake = False
        enc.send_timeout = 2
        enc.scheduler_send_sockets = {}
        enc.scheduler_send_locks = {}
        enc.context = Mock()
        enc.context.socket.return_value.send_multipart = AsyncMock(
            return_value=SimpleNamespace(done=True, wait=Mock())
        )
        data = EmbeddingData(
            "lock", 1, 0, None, Modality.IMAGE, error_msg="probe", error_code=599
        )
        await enc._send(None, data, url="127.0.0.1:41001")
        endpoint, lock = next(iter(enc.scheduler_send_locks.items()))
        await lock.acquire()
        waiter = asyncio.create_task(lock.acquire())
        await asyncio.sleep(0)
        lock.release()
        try:
            assert not enc._evict_peer_send_endpoint(endpoint)
            assert enc.scheduler_send_locks[endpoint] is lock
        finally:
            await waiter
            lock.release()
            if getattr(enc, "_zmq_wait_executor", None):
                enc._zmq_wait_executor.shutdown()

    with get_context().override_server_args(
        encoder_transfer_backend="zmq_to_tokenizer"
    ):
        asyncio.run(run())
