"""Regression tests for all 15 upstream community fixes ported in Commit 6."""

import asyncio
import base64
import io
import sys
import threading
import unittest
from array import array
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import numpy as np
import pytest
import torch
import zmq
import zmq.asyncio
from PIL import Image

from sglang.srt.disaggregation.encoder import http_server
from sglang.srt.disaggregation.encoder import server as encoder_server
from sglang.srt.disaggregation.encoder.preprocessor import EncoderPreprocessor
from sglang.srt.disaggregation.encoder.receiver import (
    MMReceiverHTTP,
    WaitingMMRequestStatus,
)
from sglang.srt.disaggregation.encoder.runtime import EncoderScheduler, PendingRequest
from sglang.srt.disaggregation.encoder.server import MMEncoder
from sglang.srt.disaggregation.encoder.wire import pack_encode_bin
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    AbortReq,
    GenerateReqInput,
    ImagesReadyReq,
    MaterializeImagesReq,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.mm_utils import ShmPointerMMData, wrap_shm_features
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
    padded_prompt_binds_media,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.tokenizer_manager import ReqState, TokenizerManager
from sglang.srt.models import kimi_k3
from sglang.srt.multimodal import media_io
from sglang.srt.multimodal.cache import MultimodalPreprocessCache, snapshot_media
from sglang.srt.multimodal.media_artifacts import (
    MediaArtifactCacheMixin,
    MediaArtifactInput,
)
from sglang.srt.multimodal.media_artifacts import base as artifact_base
from sglang.srt.multimodal.media_budget import (
    MediaBudgetExceeded,
    MediaThreadPool,
    decoding_admitted_media,
    media_budget,
)
from sglang.srt.multimodal.mm_utils import (
    iter_frame_bounded_image_batches,
    run_dp_sharded_mrope_vision_model,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.kimi_k25 import _resize_bicubic_if_needed
from sglang.srt.multimodal.processors.kimi_k3 import KimiK3ImageProcessor
from sglang.srt.multimodal.transport.cuda_ipc import CudaIpcTensorTransportProxy
from sglang.srt.multimodal.transport.feature_transport import MultimodalFeatureTransport
from sglang.srt.multimodal.transport.memory_pool import InactivePoolLeaseError
from sglang.srt.runtime_context import get_context, get_disagg, get_parallel, publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import video_decoder
from sglang.srt.utils.network import await_zmq_send
from sglang.srt.utils.video_decoder import VideoDecoderWrapper
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _png_bytes(width=8, height=8, color=(10, 20, 30)):
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _jpeg_bytes(mode="RGB", width=8, height=8):
    buf = io.BytesIO()
    Image.new(mode, (width, height), color=128 if mode == "L" else (10, 20, 30)).save(
        buf, format="JPEG"
    )
    return buf.getvalue()


# ---------------------------------------------------------------------------
# #54156: Propagate need_wait_for_mm_inputs to cached batch sub-requests
# ---------------------------------------------------------------------------
def test_54156_epd_decision_propagates_to_cached_sub_requests():
    tm = object.__new__(TokenizerManager)
    tm.mm_processor = object()
    tm.mm_receiver = Mock()
    tm.enable_trace = False
    tm.rid_to_state = {}
    tm.encoder_dispatch_ready = {}

    img = "data:image/png;base64," + base64.b64encode(_png_bytes()).decode()
    obj = GenerateReqInput(
        text=["describe", "plain text"],
        image_data=[[img], []],
        sampling_params={"max_new_tokens": 4},
    )
    obj.normalize_batch_and_arguments()
    # Pre-populate cached sub-objects as _init_req_state does.
    child0 = obj[0]
    child1 = obj[1]
    assert child0.need_wait_for_mm_inputs is None
    assert child1.need_wait_for_mm_inputs is None

    publish(
        ServerArgs(
            model_path="dummy",
            language_only=True,
            encoder_transfer_backend="zmq_to_tokenizer",
            enable_adaptive_dispatch_to_encoder=False,
        ),
        role="tokenizer",
    )
    try:
        tm._handle_epd_disaggregation_encode_request(obj)
        assert obj.need_wait_for_mm_inputs is True
        assert child0.need_wait_for_mm_inputs is True
        assert child1.need_wait_for_mm_inputs is False

        # Adaptive batch dispatch declines -> both children stay False.
        get_context().override(
            "test-54156-adaptive",
            enable_adaptive_dispatch_to_encoder=True,
        )
        tm._handle_epd_disaggregation_encode_request(obj)
        assert obj.need_wait_for_mm_inputs is False
        assert child0.need_wait_for_mm_inputs is False
        assert child1.need_wait_for_mm_inputs is False
    finally:
        reset_context()


# ---------------------------------------------------------------------------
# #54198: video_decoder runtime CUDA->CPU fallback & guarded pin_memory
# ---------------------------------------------------------------------------
def test_54198_video_decoder_runtime_cuda_fallback_and_guarded_pin():
    frames = np.arange(4 * 2 * 3 * 3, dtype=np.uint8).reshape(4, 2, 3, 3)

    def _tc_decoder(fail_decode=False):
        dec = Mock()
        dec.metadata = SimpleNamespace(height=2, width=3)
        if fail_decode:
            dec.get_frames_at.side_effect = RuntimeError("CUDA decode error")
        else:
            dec.get_frames_at.side_effect = lambda idxs: SimpleNamespace(
                data=torch.from_numpy(frames[idxs])
            )
        return dec

    pin_mock = Mock(side_effect=RuntimeError("cudaHostRegister failed"))

    def fake_pin(tensor):
        pin_mock()
        return tensor

    for num_threads in (1, 2):
        constructor_kwargs = []

        def construct(source, **kwargs):
            constructor_kwargs.append(dict(kwargs))
            if kwargs.get("device") == "cuda:0":
                return _tc_decoder(fail_decode=True)
            return _tc_decoder(fail_decode=False)

        with (
            patch.object(video_decoder, "_BACKEND", "torchcodec"),
            patch.object(video_decoder, "_try_cuda_backend", return_value=True),
            patch.object(video_decoder, "_is_cpu_engine", return_value=False),
            patch.object(video_decoder, "VideoDecoder", side_effect=construct, create=True),
            patch.object(torch.Tensor, "pin_memory", fake_pin),
            patch.object(torch.version, "cuda", "12.4"),
            patch.object(torch.version, "hip", None),
            patch.object(torch.cuda, "is_initialized", return_value=True),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "set_device"),
        ):
            pin_mock.reset_mock()
            dec = VideoDecoderWrapper(b"video", device="cuda", num_decode_threads=num_threads)
            out = dec.get_frames_as_tensor([0, 1, 2, 3], num_threads=num_threads)
            assert torch.equal(out, torch.from_numpy(frames))
            # CPU fallback from CUDA request must not call pin_memory.
            pin_mock.assert_not_called()
            assert constructor_kwargs[0]["device"] == "cuda:0"
            assert "device" not in dec._tc_kwargs

    # pyav path also goes through _maybe_pin_cpu_frames (uninitialized CUDA -> no pin).
    dec = VideoDecoderWrapper.__new__(VideoDecoderWrapper)
    dec._backend = "pyav"
    dec._requested_device = "cpu"
    dec._num_decode_threads = 1
    dec._tc_kwargs = {}
    dec._decoder = SimpleNamespace(
        height=2,
        width=3,
        get_frames_at=lambda idxs: frames[idxs],
        close=lambda: None,
    )
    with (
        patch.object(video_decoder, "_is_cpu_engine", return_value=False),
        patch.object(torch.Tensor, "pin_memory", fake_pin),
        patch.object(torch.version, "cuda", "12.4"),
        patch.object(torch.version, "hip", None),
        patch.object(torch.cuda, "is_initialized", return_value=False),
    ):
        pin_mock.reset_mock()
        out = dec.get_frames_as_tensor([0, 2], num_threads=1)
        assert torch.equal(out, torch.from_numpy(frames[[0, 2]]))
        pin_mock.assert_not_called()


# ---------------------------------------------------------------------------
# #53064: await_zmq_send + pending_handles / IPC cleanup on dispatch cancel
# ---------------------------------------------------------------------------
def test_53064_await_zmq_send_and_cleanup_on_cancelled_dispatch():
    async def run():
        # 1. Completed future invokes on_sent even if waiter cancels right after.
        sent_called = []
        fut = asyncio.get_running_loop().create_future()
        fut.set_result(None)
        await await_zmq_send(fut, lambda: sent_called.append(True))
        assert sent_called == [True]

        # 2. Failed future does NOT invoke on_sent.
        sent_called.clear()
        failed = asyncio.get_running_loop().create_future()
        failed.set_exception(RuntimeError("zmq failed"))
        with pytest.raises(RuntimeError, match="zmq failed"):
            await await_zmq_send(failed, lambda: sent_called.append(True))
        assert sent_called == []

        # 3. _send_one_request unlinks pending_handles & cancels CUDA IPC on send cancel.
        tm = object.__new__(TokenizerManager)
        tm.rid_to_state = {"r1": ReqState([], False, asyncio.Event(), Mock(), None)}
        tm.encoder_dispatch_ready = {}
        tm.canary_info_hook = None
        tm.unsent_to_ranks = None
        tm.cuda_vmm_feature_transport = SimpleNamespace(
            prepare_for_dispatch_async=AsyncMock(return_value=["vmm-item"]),
            cancel_for_dispatch=Mock(),
        )
        tm.positional_embeds_transport = SimpleNamespace(
            prepare_for_dispatch=Mock(return_value=["pos-item"]),
            cancel_for_dispatch=Mock(),
        )
        pool = Mock()
        pool.cancel_proxy.side_effect = [None, InactivePoolLeaseError("inactive")]
        tm.mm_processor = SimpleNamespace(cudaipc_mmfeature_pool=pool)

        proxy1 = Mock(spec=CudaIpcTensorTransportProxy)
        proxy1.proxy_state = {"ipc_extra": {"pool_handle": b"p1"}}
        proxy1.ready_byte_offset = 0
        proxy1.ack_byte_offset = 4
        proxy1.generation = 1
        proxy2 = Mock(spec=CudaIpcTensorTransportProxy)
        proxy2.proxy_state = {"ipc_extra": {"pool_handle": b"p1"}}
        proxy2.ready_byte_offset = 8
        proxy2.ack_byte_offset = 12
        proxy2.generation = 2

        pending_ptr = Mock()

        def fake_wrap(obj, *, pending_handles=None):
            if pending_handles is not None:
                pending_handles.append(pending_ptr)
            return obj

        never_sent = asyncio.get_running_loop().create_future()
        tm._dispatch_to_scheduler = Mock(return_value=never_sent)
        tm.send_to_scheduler = None

        tokenized = SimpleNamespace(
            rid="r1",
            mm_inputs=MultimodalProcessorOutput(
                mm_items=[
                    MultimodalDataItem(
                        modality=Modality.IMAGE,
                        feature=proxy1,
                        precomputed_embeddings=proxy2,
                    )
                ]
            ),
            time_stats=SimpleNamespace(
                set_api_server_dispatch_time=Mock(),
                set_api_server_dispatch_finish_time=Mock(),
            ),
            wrap_pickle_fields=Mock(),
        )

        with patch(
            "sglang.srt.managers.tokenizer_manager.wrap_shm_features",
            side_effect=fake_wrap,
        ):
            task = asyncio.create_task(tm._send_one_request(tokenized))
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        pending_ptr.close_and_unlink.assert_called_once()
        tm.cuda_vmm_feature_transport.cancel_for_dispatch.assert_called_once_with(
            ["vmm-item"]
        )
        tm.positional_embeds_transport.cancel_for_dispatch.assert_called_once_with(
            ["pos-item"]
        )
        assert pool.cancel_proxy.call_count == 2
        assert tm.rid_to_state["r1"].dispatched is False

    asyncio.run(run())


# ---------------------------------------------------------------------------
# #51776: Drain blocking RDMA transfer on event-loop task cancellation
# ---------------------------------------------------------------------------
def test_51776_mooncake_transfer_drains_on_all_tasks_cancel():
    async def run():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release_transfer = threading.Event()
        transfer_finished = threading.Event()
        deregistration = []

        def transfer_sync(*_args):
            loop.call_soon_threadsafe(started.set)
            assert release_transfer.wait(timeout=5)
            transfer_finished.set()
            return 0

        encoder = MMEncoder.__new__(MMEncoder)
        encoder._element_size = 2
        encoder.engine = SimpleNamespace(
            register=lambda _addr, _nbytes: None,
            transfer_sync=transfer_sync,
            deregister=lambda addr: deregistration.append(
                (addr, transfer_finished.is_set())
            ),
        )
        embedding = torch.zeros((1, 2), dtype=torch.bfloat16)
        data = SimpleNamespace(req_id="req", shape=embedding.shape, _mr_ptr=None)
        with patch.object(
            encoder_server,
            "get_disagg",
            return_value=SimpleNamespace(encoder_transfer_backend="mooncake"),
        ):
            send = asyncio.create_task(
                encoder._send(
                    embedding,
                    data,
                    url="127.0.0.1:12345",
                    session_id="session",
                    buffer_address=1234,
                )
            )
            try:
                await asyncio.wait_for(started.wait(), timeout=5)
                tasks = asyncio.all_tasks() - {asyncio.current_task()}
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*(tasks - {send}), return_exceptions=True)
                done, _ = await asyncio.wait({send}, timeout=0.05)
                assert not done
                assert deregistration == []
            finally:
                release_transfer.set()
                with pytest.raises(asyncio.CancelledError):
                    await send

        assert deregistration == [(embedding.data_ptr(), True)]

    asyncio.run(run())


# ---------------------------------------------------------------------------
# #44209: EncoderScheduler stop rejects first dequeued request during coalesce
# ---------------------------------------------------------------------------
def test_44209_encoder_scheduler_stop_rejects_dequeued_request():
    async def run():
        scheduler = EncoderScheduler(
            encoder=None,
            send_sockets=[],
            max_batch_size=8,
            coalesce_same_turn=True,
        )
        loop = asyncio.get_running_loop()
        reqs = [
            PendingRequest(
                {"req_id": f"r{i}", "modality": "image", "mm_items": ["x"]},
                loop,
                patch_count=10,
            )
            for i in range(2)
        ]
        for p in reqs:
            scheduler._pending_by_req_id[p.request["req_id"]] = p
            scheduler.inflight_patches += p.patch_count
            await scheduler.pending_queue.put(p)

        scheduler.start()
        await asyncio.sleep(0)
        try:
            assert scheduler.pending_queue.qsize() == 1
        finally:
            await scheduler.stop()

        errors = [p.future.exception() if p.future.done() else None for p in reqs]
        assert all(isinstance(err, RuntimeError) for err in errors)
        assert all(str(err) == "EncoderScheduler stopped" for err in errors)
        assert scheduler.inflight_patches == 0

    asyncio.run(run())


# ---------------------------------------------------------------------------
# #54188: SGLANG_K3_VISION_MAX_FRAMES_PER_BATCH frame-bounded ViT batching
# ---------------------------------------------------------------------------
def test_54188_frame_bounded_vision_batching():
    grids = [[3, 2, 2], [1, 2, 2], [2, 2, 2], [4, 2, 2]]
    assert list(iter_frame_bounded_image_batches([3, 0, 2, 1], grids, 5)) == [
        [3],
        [0, 2],
        [1],
    ]
    with pytest.raises(ValueError, match="temporal item does not fit"):
        list(iter_frame_bounded_image_batches([3], grids, 3))

    class _CPUTower(torch.nn.Module):
        device = torch.device("cpu")
        merge_kernel_size = (2, 2)
        patch_size = 2

        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=2)
            self.patch_embed = SimpleNamespace(
                proj=SimpleNamespace(weight=torch.empty(1, dtype=torch.float32))
            )
            self.calls = 0

        def forward(self, pixels, *, grid_hw, grid_thw_list, max_seqlen):
            self.calls += 1
            out = []
            offset = 0
            for t, h, w in grid_thw_list:
                val = pixels[offset, 0].item()
                out.append(torch.full((h * w // 4, 4, 2), val))
                offset += t * h * w
            return out

    model = kimi_k3.KimiK3ForConditionalGeneration.__new__(
        kimi_k3.KimiK3ForConditionalGeneration
    )
    torch.nn.Module.__init__(model)
    model.use_data_parallel = False
    model.vision_tower = _CPUTower()
    model.mm_projector = torch.nn.Identity()

    def _item(grid, val):
        return MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.full((grid[0] * grid[1] * grid[2], 2), val),
            model_specific_data={"image_grid_thw": torch.tensor([grid])},
        )

    with envs.SGLANG_K3_VISION_MAX_FRAMES_PER_BATCH.override(3):
        actual = model.get_image_feature(
            [_item([3, 2, 2], 11.0), _item([1, 4, 2], 13.0), _item([2, 2, 2], 17.0)]
        )
        expected = torch.cat(
            [
                torch.full((1, 4, 2), 11.0),
                torch.full((2, 4, 2), 13.0),
                torch.full((1, 4, 2), 17.0),
            ]
        )
        torch.testing.assert_close(actual, expected)
        assert model.vision_tower.calls == 2

        with pytest.raises(ValueError, match="temporal item does not fit"):
            model.get_image_feature([_item([4, 2, 2], 1.0)])


# ---------------------------------------------------------------------------
# #46646: Oversized single-image CPU bicubic resize fallback
# ---------------------------------------------------------------------------
def test_46646_oversized_single_image_resizes_on_cpu():
    img = torch.randint(0, 256, (1, 3, 20, 20), dtype=torch.uint8)
    cpu_calls = []

    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data)

        def cpu(self):
            cpu_calls.append(self.shape)
            return self.detach().as_subclass(torch.Tensor).clone()

    wrapped = _FakeCudaTensor(img)
    out = _resize_bicubic_if_needed(wrapped, 8, 8, max_gpu_resize_pixels=100)
    assert cpu_calls == [(1, 3, 20, 20)]
    assert out.shape == (1, 3, 8, 8)

    cpu_calls.clear()
    out_uncapped = _resize_bicubic_if_needed(wrapped, 8, 8, max_gpu_resize_pixels=None)
    assert cpu_calls == []
    assert out_uncapped.shape == (1, 3, 8, 8)


# ---------------------------------------------------------------------------
# #52984: 1280 MiB per-request encoded media budget & decoding_admitted_media
# ---------------------------------------------------------------------------
def test_52984_media_budget_and_admitted_no_double_charge():
    png = _png_bytes(8, 8)
    b64 = base64.b64encode(png).decode()

    # Budget charges once for snapshot, not again inside decoding_admitted_media.
    with media_budget(len(png) + 16) as budget:
        snap = snapshot_media(png)
        assert budget.remaining == 16
        with decoding_admitted_media(snap.data):
            img, _ = media_io.load_image(snap.data, gpu_image_decode=False)
            assert img.size == (8, 8)
        assert budget.remaining == 16

    # Exceeding budget raises MediaBudgetExceeded (ValueError -> 400).
    with media_budget(len(png) - 1):
        with pytest.raises(MediaBudgetExceeded):
            media_io.get_image_bytes(b64)

    # MediaThreadPool propagates ContextVar budget across worker threads.
    with media_budget(len(png) + 4) as budget:
        with MediaThreadPool(max_workers=2) as pool:
            res = pool.submit(media_io.get_image_bytes, png).result()
            assert res == png
            assert budget.remaining == 4

    # /encode_bin rejects bodies over MAX_REQUEST_BYTES with HTTP 400.
    class _FakeRawRequest:
        headers = {"content-length": str((1280 << 20) + 1)}

        async def body(self):
            raise AssertionError("should reject by content-length before reading body")

    resp = asyncio.run(http_server.handle_encode_bin_request(_FakeRawRequest()))
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# #54011: pop_if & non-fatal featureless preprocess cache drift replacement
# ---------------------------------------------------------------------------
def test_54011_pop_if_and_nonfatal_drift_replacement(caplog):
    cache = MultimodalPreprocessCache[str, bytes](max_size_bytes=1024)
    cache.put("a", b"keep", size_bytes=10)
    cache.put("b", b"drop", size_bytes=20)
    assert cache.pop_if("b", lambda v: False) is None
    assert cache.current_size_bytes == 30
    assert cache.pop_if("b", lambda v: True) == b"drop"
    assert cache.current_size_bytes == 10

    class _Art:
        def __init__(self, d, k, h, f):
            self.content_digest = d
            self.artifact_key = k
            self.feature_hash = h
            self.feature = f

        @property
        def has_feature(self):
            return self.feature is not None

        def cache_value(self):
            return _Art(self.content_digest, self.artifact_key, self.feature_hash, None)

        def cache_size_items(self):
            return (self.content_digest, self.artifact_key, self.feature_hash)

    class _Proc(MediaArtifactCacheMixin):
        artifact_modality = Modality.IMAGE

        def __init__(self):
            self.processor_fingerprint = "fp"
            self.trust_mm_content_hashes = False
            self.mm_preprocess_cache = MultimodalPreprocessCache(1024 * 1024)
            self.mm_processor_executor = None
            self.io_executor = MediaThreadPool(max_workers=2)
            self.ver = 1

        def decode_media_snapshot(self, snapshot, modality):
            return snapshot.data

        def prepare_artifact_batch(self, entries):
            return [
                _Art(e.content_digest, e.artifact_key, self.ver, e.media)
                for e in entries
            ]

    proc = _Proc()
    try:
        (first,) = asyncio.run(proc.prepare_media_artifacts([b"img"]))
        proc.ver = 2
        with caplog.at_level("WARNING", logger=artifact_base.logger.name):
            (second,) = asyncio.run(proc.prepare_media_artifacts([b"img"]))
        assert second.feature_hash == 2
        assert proc.mm_preprocess_cache.stats()["drifts"] == 1
        assert any("replacing the cached entry" in r.message for r in caplog.records)
    finally:
        proc.io_executor.shutdown()


# ---------------------------------------------------------------------------
# #53380: KimiK3ImageProcessor.prepare_artifact_batch clones CPU split views
# ---------------------------------------------------------------------------
def test_53380_prepare_artifact_batch_clones_cpu_split_views():
    processor = object.__new__(KimiK3ImageProcessor)
    processor._feature_transport = MultimodalFeatureTransport(
        "cpu", base_gpu_id=0, skip_mm_pool=True
    )

    patch_counts = [4, 8]
    batch = torch.arange(sum(patch_counts) * 2, dtype=torch.float32).view(-1, 2)
    resize_cfg = {
        "num_tokens": 1,
        "new_width": 2,
        "new_height": 2,
        "pad_width": 0,
        "pad_height": 0,
    }
    hf_proc = SimpleNamespace(
        preprocess_config=None,
        prepare_image_features=lambda images, use_gpu=None: (
            list(batch.split(patch_counts)),
            [(2, 2)] * len(images),
            [resize_cfg] * len(images),
            [(1, 1, 4), (1, 2, 4)],
        ),
    )
    processor._processor = hf_proc
    entries = [
        MediaArtifactInput(
            content_digest=f"sha256:{i:064d}",
            artifact_key=f"sha256:{i:064d}",
            modality=Modality.IMAGE,
            media=Image.new("RGB", (2, 2)),
        )
        for i in range(2)
    ]
    artifacts = processor.prepare_artifact_batch(entries, use_gpu=False)

    assert len(artifacts) == len(patch_counts)
    for art, count in zip(artifacts, patch_counts):
        feat = art.feature
        assert feat.shape[0] == count
        assert feat.untyped_storage().nbytes() == feat.numel() * feat.element_size()


# ---------------------------------------------------------------------------
# #54385: padded_prompt_binds_media smart cache namespace + legacy env compat
# ---------------------------------------------------------------------------
def test_54385_padded_prompt_binds_media_and_env_compat():
    item_a = MultimodalDataItem(modality=Modality.IMAGE, feature=torch.zeros(8))
    item_b = MultimodalDataItem(modality=Modality.IMAGE, feature=torch.ones(8))
    item_a.set_pad_value()
    item_b.set_pad_value()
    item_a.offsets = [(4, 11)]
    item_b.offsets = [(16, 23)]

    turn1_ids = [1] * 4 + item_a.padding_sequence(8) + [2] * 4
    turn2_ids = turn1_ids + item_b.padding_sequence(8) + [3] * 4

    assert padded_prompt_binds_media(turn1_ids, [item_a]) is True
    assert padded_prompt_binds_media(turn2_ids, [item_a, item_b]) is True
    # Unowned sentinel in text-only prompt -> False.
    assert padded_prompt_binds_media(turn1_ids, []) is False
    # Short (1-token) span cannot carry 4 wide sentinels -> False.
    short_item = MultimodalDataItem(modality=Modality.IMAGE, feature=torch.zeros(8))
    short_item.set_pad_value()
    short_item.offsets = [(4, 4)]
    assert padded_prompt_binds_media([1] * 4 + [short_item.pad_value], [short_item]) is False

    # Turn 1 and Turn 2 keep user cache_salt when padding binds media.
    r1 = Req("r1", None, turn1_ids, SamplingParams(), cache_salt="tenant")
    r1.extend_image_inputs(MultimodalInputs(mm_items=[item_a]))
    r2 = Req("r2", None, turn2_ids, SamplingParams(), cache_salt="tenant")
    r2.extend_image_inputs(MultimodalInputs(mm_items=[item_a, item_b]))
    assert r1.cache_salt == "tenant"
    assert r2.cache_salt == "tenant"

    # Unowned sentinels get isolated namespace.
    r_unowned = Req("r3", None, turn1_ids, SamplingParams(), cache_salt="tenant")
    assert r_unowned.cache_salt.startswith("sglang-mm-v1:")

    # SGLANG_FORCE_MM_KV_NAMESPACE=1 forces request namespace.
    with envs.SGLANG_FORCE_MM_KV_NAMESPACE.override(True):
        r_force = Req("r4", None, turn1_ids, SamplingParams(), cache_salt="tenant")
        r_force.extend_image_inputs(MultimodalInputs(mm_items=[item_a]))
        assert r_force.cache_salt.startswith("sglang-mm-v1:")

    # Legacy SGLANG_MM_DISABLE_REQUEST_CACHE_NAMESPACE=1 keeps user salt even for unowned/short spans.
    with envs.SGLANG_MM_DISABLE_REQUEST_CACHE_NAMESPACE.override(True):
        r_legacy = Req("r5", None, turn1_ids, SamplingParams(), cache_salt="tenant")
        assert r_legacy.cache_salt == "tenant"


# ---------------------------------------------------------------------------
# #47243, #51519, #51822, #52502: Safe P2 quick wins
# ---------------------------------------------------------------------------
def test_47243_receiver_create_req_handles_none_input_ids():
    receiver = MMReceiverHTTP.__new__(MMReceiverHTTP)
    receiver.scheduler = SimpleNamespace(
        model_config=SimpleNamespace(hf_eos_token_id=set(), token_id_vocab_size=32000),
        disaggregation_mode=None,
        metrics_collector=None,
        metrics_reporter=SimpleNamespace(enable_metrics=False),
        dllm_config=None,
        tokenizer=None,
    )
    recv_req = TokenizedGenerateReqInput(
        rid="req-none-ids",
        input_text="",
        input_ids=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=SamplingParams(),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
        input_embeds=None,
    )
    req = receiver.create_req(recv_req)
    assert isinstance(req.origin_input_ids, array)
    assert len(req.origin_input_ids) == 0


def test_51519_abort_in_waiting_requests_order_only():
    receiver = MMReceiverHTTP.__new__(MMReceiverHTTP)
    receiver.wait_timeout = 10.0
    receiver.recv_timeout = 10.0
    receiver.tp_size = 1
    receiver.tp_group = SimpleNamespace(cpu_group=None)
    receiver._drain_scheduler_embeddings = Mock()
    receiver.create_req = lambda recv_req: recv_req
    receiver.waiting_list = []
    receiver.waiting_by_rid = {}
    receiver.mm_processor = None
    receiver.model_type = None
    receiver.hostname = "localhost"
    receiver.scheduler_recv_socket = None
    receiver.scheduler_context = None
    receiver.scheduler_embedding_port = 0

    recv_req = Mock(
        spec=TokenizedGenerateReqInput,
        rid="new",
        need_wait_for_mm_inputs=True,
        encoder_urls=["http://encoder"],
    )

    def waiting_cls(*, rid, recv_req, **kwargs):
        w = SimpleNamespace(
            rid=rid,
            recv_req=recv_req,
            start_time=1e18,
            status=WaitingMMRequestStatus.PENDING,
            error_msg=None,
            error_code=None,
            release_resources=Mock(),
            close_recv_socket=Mock(),
            send_encode_request=Mock(),
            _try_recv_mm_data=lambda: None,
        )

        def fail_and_release(msg, code=None):
            w.error_msg = msg
            w.error_code = code
            w.status = WaitingMMRequestStatus.FAIL

        w._fail_and_release = fail_and_release
        return w

    abort = AbortReq(abort_all=True)
    with patch("torch.distributed.all_reduce"):
        new_recv_reqs, abort_reqs = receiver._process_waiting_requests(
            [abort, recv_req], waiting_cls
        )
    scheduler = SimpleNamespace(
        mm_receiver=receiver,
        request_lists=lambda: {},
        collect_inflight_reqs=lambda: [],
    )
    for req in new_recv_reqs:
        Scheduler.abort_request(scheduler, req)

    # Request arriving AFTER AbortReq(abort_all=True) must remain PENDING.
    assert new_recv_reqs == [abort]
    assert abort_reqs == []
    assert len(receiver.waiting_list) == 1
    assert receiver.waiting_list[0].status == WaitingMMRequestStatus.PENDING


def test_51822_gpu_decode_jpeg_forces_rgb_mode():
    from torchvision.io import ImageReadMode, decode_jpeg

    def decode_on_cpu(data, *, mode, device):
        assert device == "cuda"
        assert mode == "RGB"
        encoded = torch.frombuffer(bytearray(data), dtype=torch.uint8)
        return decode_jpeg(encoded, mode=ImageReadMode.RGB)

    outputs = []
    for mode in ("L", "RGB"):
        data = _jpeg_bytes(mode=mode)
        with (
            patch.object(media_io, "is_jpeg_with_cuda", return_value=True),
            patch.dict(
                sys.modules,
                {"torchcodec.decoders": SimpleNamespace(decode_jpeg=decode_on_cpu)},
            ),
        ):
            actual = media_io._load_image(data, gpu_image_decode=True)
        assert isinstance(actual, torch.Tensor)
        assert actual.shape == (3, 8, 8)
        outputs.append(actual)
    assert torch.stack(outputs).shape == (2, 3, 8, 8)


def test_52502_kimi_k3_architectures_in_language_model_only():
    for arch in (
        "KimiK3ForConditionalGeneration",
        "KimiK31ForConditionalGeneration",
    ):
        assert arch in ServerArgs.LANGUAGE_MODEL_ONLY_ARCHITECTURES


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
