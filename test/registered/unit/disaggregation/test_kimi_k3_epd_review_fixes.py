"""Regression tests for Commit 5 P0/P1/P2 review fixes across Kimi-K3/K3.1 EPD."""

from __future__ import annotations

import asyncio
import base64
import errno
import io
import itertools
import threading
from collections import deque
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import av
import numpy as np
import pytest
import torch
import zmq
from PIL import Image

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.encoder import runtime as encoder_runtime  # noqa: E402
from sglang.srt.disaggregation.encoder.preprocessor import (  # noqa: E402
    EncoderPreprocessor,
)
from sglang.srt.disaggregation.encoder.receiver import (  # noqa: E402
    EncodeItemSpec,
    EncoderBootstrapServer,
    EncoderItemError,
    MMReceiverHTTP,
    extract_original_req_id,
)
from sglang.srt.disaggregation.encoder.runtime import (  # noqa: E402
    DPDispatcher,
    EncoderScheduler,
    _resolve_encoder_batch_policy,
    _retire_abandoned_encode,
    execute_encode_pipeline,
)
from sglang.srt.disaggregation.encoder.server import (  # noqa: E402
    BadRequestError,
    EncoderCancelledError,
    InternalError,
    MMEncoder,
    MMError,
    _build_mm_aux_data,
)
from sglang.srt.disaggregation.mode import DisaggregationMode  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers import mm_schedule  # noqa: E402
from sglang.srt.managers.io_struct import (  # noqa: E402
    GenerateReqInput,
    MaterializeImagesReq,
)
from sglang.srt.managers.req_types import (  # noqa: E402
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.managers.tokenizer_manager import (  # noqa: E402
    ReqState,
    TokenizerManager,
)
from sglang.srt.multimodal.encoder_preprocessing import (  # noqa: E402
    EncoderMediaProcessorConfig,
)
from sglang.srt.multimodal.kimi_k3_image_processing import (  # noqa: E402
    kimi_k3_media_proc_cfg_hash,
    prepare_kimi_k3_encoder_inputs,
    prepare_kimi_k3_encoder_video_inputs,
)
from sglang.srt.multimodal.modality import Modality  # noqa: E402
from sglang.srt.multimodal.processors.kimi_k3 import KimiK3ImageProcessor  # noqa: E402
from sglang.srt.multimodal.transport.cuda_ipc import (  # noqa: E402
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
    CudaIpcTensorTransportProxy,
)
from sglang.srt.runtime_context import publish, reset_context  # noqa: E402
from sglang.srt.server_args import ServerArgs  # noqa: E402
from sglang.srt.utils import ImageData  # noqa: E402
from sglang.srt.utils.cuda_vmm_transport_utils import (  # noqa: E402
    CudaVmmFeatureTransport,
)

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_IMAGE_TOKEN_ID = 42

_MEDIA_PROC_CFG = {
    "patch_size": 14,
    "merge_kernel_size": 2,
    "in_patch_limit": 16384,
    "in_patch_limit_each_frame": 1024,
    "in_patch_limit_video": 4096,
    "patch_limit_on_one_side": 256,
    "fixed_output_tokens": None,
    "sample_fps": 4.0,
    "max_num_frames_each_video": None,
    "temporal_merge_kernel_size": 4,
    "timestamp_mode": "hh:mm:ss.fff",
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
    "transparent_bg_config": None,
}


def _png_bytes(width: int = 28, height: int = 28, seed: int = 1) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _make_mp4(num_frames: int = 8, width: int = 56, height: int = 56, fps: int = 4) -> bytes:
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for i in range(num_frames):
            arr = np.full((height, width, 3), (i * 21) % 256, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return buf.getvalue()


class _Tokenizer:
    def encode(self, text, allowed_special=None):
        if text == "<|media_pad|>":
            return [_IMAGE_TOKEN_ID]
        if text.startswith("<|media_begin|>image "):
            return [10, 11]
        if text.endswith("<|media_begin|>video<|media_content|>"):
            return [20, sum(ord(ch) for ch in text) % 1000]
        if text == "<|media_end|>":
            return [14]
        return []


class _HFProcessor:
    def __init__(self):
        self.tokenizer = _Tokenizer()
        self.image_processor = SimpleNamespace(media_proc_cfg=dict(_MEDIA_PROC_CFG))
        self.media_processor = SimpleNamespace(media_proc_cfg=dict(_MEDIA_PROC_CFG))


def _make_k3_processor(*, language_only: bool = True, transport: str = "cpu"):
    hf_dict = {
        "model_type": "kimi_k31",
        "architectures": ["KimiK31ForConditionalGeneration"],
        "language_only": language_only,
    }
    hf_config = SimpleNamespace(
        media_placeholder_token_id=_IMAGE_TOKEN_ID,
        vision_config=SimpleNamespace(merge_kernel_size=(2, 2)),
        to_dict=lambda: dict(hf_dict),
    )
    server_args = ServerArgs(
        model_path="dummy",
        language_only=language_only,
        encoder_transfer_backend="zmq_to_tokenizer" if language_only else "auto",
        epd_enable_local_fallback=True,
        mm_feature_transport=transport,
        mm_process_config={},
        mm_io_worker_num=1,
        mm_processor_worker_num=0,
        tokenizer_worker_num=1,
        mm_preprocess_cache_size_mb=16,
    )
    publish(server_args, role="tokenizer")
    return KimiK3ImageProcessor(
        hf_config=hf_config,
        server_args=server_args,
        _processor=_HFProcessor(),
        transport_mode=None,
    )


# ---------------------------------------------------------------------------
# P0-1: VIDEO routed through EncoderScheduler + serialized under encode_dispatch_lock
# ---------------------------------------------------------------------------


def test_video_routed_through_scheduler_serialized_with_images():
    async def run():
        in_flight = 0
        max_concurrent = 0
        order: list[str] = []
        v1_started = asyncio.Event()
        v1_release = asyncio.Event()

        async def fake_encode(mm_items, modality, req_id, num_parts, part_idx, hashes=None):
            nonlocal in_flight, max_concurrent
            in_flight += 1
            max_concurrent = max(max_concurrent, in_flight)
            order.append(f"start:{req_id}")
            if req_id == "v1":
                v1_started.set()
                await v1_release.wait()
            in_flight -= 1
            order.append(f"end:{req_id}")
            return (0, 0, 0, None, None)

        async def fake_batch_encode(requests, modality):
            nonlocal in_flight, max_concurrent
            in_flight += 1
            max_concurrent = max(max_concurrent, in_flight)
            order.append(f"batch:{[r['req_id'] for r in requests]}")
            in_flight -= 1
            return [(0, 0, 0, None, None) for _ in requests]

        enc = SimpleNamespace(
            transfer_backend="mooncake",
            encode_dispatch_lock=asyncio.Lock(),
            encode=fake_encode,
            batch_encode=fake_batch_encode,
            release_request=AsyncMock(),
            abandon_request=AsyncMock(),
        )
        sched = EncoderScheduler(
            encoder=enc,
            send_sockets=[],
            max_batch_size=2,
            coalesce_same_turn=True,
            request_timeout=10.0,
        )
        sched.start()
        try:
            t_v1 = asyncio.create_task(
                execute_encode_pipeline(
                    enc,
                    sched,
                    {
                        "req_id": "v1",
                        "modality": "VIDEO",
                        "num_parts": 1,
                        "part_idx": 0,
                        "mm_items": [{"bytes": b"mp4"}],
                        "patch_count": 3000,
                    },
                )
            )
            await asyncio.wait_for(v1_started.wait(), timeout=2.0)

            # Enqueue a queued video and an image while v1 holds the GPU lock.
            t_v2 = asyncio.create_task(
                execute_encode_pipeline(
                    enc,
                    sched,
                    {
                        "req_id": "v2",
                        "modality": "VIDEO",
                        "num_parts": 1,
                        "part_idx": 0,
                        "mm_items": [{"bytes": b"mp4"}],
                        "patch_count": 500,
                    },
                )
            )
            t_img = asyncio.create_task(
                execute_encode_pipeline(
                    enc,
                    sched,
                    {
                        "req_id": "img1",
                        "modality": "IMAGE",
                        "num_parts": 1,
                        "part_idx": 0,
                        "mm_items": [{"bytes": b"png"}],
                        "patch_count": 500,
                    },
                )
            )
            await asyncio.sleep(0.02)
            # Cancel queued v2 before v1 finishes -> v2 skips encode completely.
            assert sched.cancel_queued("v2") is True
            # v1 is actively executing -> cancel_queued must return False!
            assert sched.cancel_queued("v1") is False

            v1_release.set()
            await t_v1
            await t_img
            with pytest.raises(EncoderCancelledError):
                await t_v2

            assert max_concurrent == 1
            assert "start:v2" not in order
            assert sched.inflight_patches == 0
        finally:
            await sched.stop()

    asyncio.run(run())


def test_execute_encode_pipeline_else_branch_holds_dispatch_lock():
    """Fallback else branch (sched=None, send_sockets=None) still serializes under lock."""

    async def run():
        active = 0
        max_active = 0

        async def fake_encode(**_kw):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.02)
            active -= 1
            return (0, 0, 0, None, None)

        enc = SimpleNamespace(
            transfer_backend="mooncake",
            encode_dispatch_lock=asyncio.Lock(),
            encode=fake_encode,
            release_request=AsyncMock(),
        )
        req1 = {
            "req_id": "a",
            "modality": "VIDEO",
            "num_parts": 1,
            "part_idx": 0,
            "mm_items": [{"bytes": b"v"}],
        }
        req2 = {**req1, "req_id": "b"}
        await asyncio.gather(
            execute_encode_pipeline(enc, None, req1, send_sockets=None),
            execute_encode_pipeline(enc, None, req2, send_sockets=None),
        )
        assert max_active == 1

    asyncio.run(run())


# ---------------------------------------------------------------------------
# P0-2: model_type == "kimi_k31" parity across encoder/
# ---------------------------------------------------------------------------


def test_kimi_k31_model_type_parity_across_encoder():
    assert _resolve_encoder_batch_policy("kimi_k31", 8, False) == (2, True)
    assert _build_mm_aux_data({"original_image_sizes": [[28, 28]]}, "kimi_k31") == {
        "video_timestamps": None,
        "second_per_grid_ts": None,
        "original_image_sizes": [[28, 28]],
    }

    preproc = EncoderPreprocessor.__new__(EncoderPreprocessor)
    preproc.model_type = "kimi_k31"
    preproc.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            vision_config=SimpleNamespace(merge_kernel_size=(2, 2))
        )
    )
    assert preproc.get_num_tokens([4, 2, 4], Modality.VIDEO) == 2
    assert preproc._grid_count_per_leaf(
        [{"video_chunks": [{"chunk_idx": 0}, {"chunk_idx": 1}]}], Modality.VIDEO
    ) == [2]
    assert preproc._get_mm_grid_dim(
        {"grid_thws": np.array([[1, 4, 4]]), "image_grid_hws": np.array([[99, 99]])},
        Modality.IMAGE,
    ).tolist() == [[1, 4, 4]]

    enc = MMEncoder.__new__(MMEncoder)
    enc.model_type = "kimi_k31"
    enc.cache_namespace = "ns"
    enc.preprocessor = preproc
    feats = torch.zeros(8, 3, 14, 14)
    grids = torch.tensor([[1, 2, 2], [1, 2, 2]], dtype=torch.int64)
    prep_res = SimpleNamespace(
        mm_inputs={"pixel_values": feats, "grid_thws": grids},
        grid_thw=grids,
        token_counts=[1, 1],
    )
    items = enc._build_model_mm_items(feats, prep_res, [0, 1], Modality.IMAGE)
    assert len(items) == 2


# ---------------------------------------------------------------------------
# P0-3: cancel_queued returns False when actively running -> calls abandon_request
#       + duplicate/empty req_id accounting conservation
# ---------------------------------------------------------------------------


def test_cancel_queued_does_not_steal_running_request_and_conserves_patches():
    async def run():
        started = asyncio.Event()
        release = asyncio.Event()

        async def fake_batch_encode(requests, modality):
            started.set()
            await release.wait()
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
            t1 = asyncio.create_task(
                sched.submit(
                    {
                        "req_id": "dup",
                        "modality": "IMAGE",
                        "num_parts": 1,
                        "part_idx": 0,
                        "mm_items": [{"bytes": b"a"}],
                        "patch_count": 100,
                    }
                )
            )
            await asyncio.wait_for(started.wait(), timeout=2.0)

            # Actively running request: _retire_abandoned_encode must call abandon_request!
            await _retire_abandoned_encode(enc, t1, "dup", sched=sched)
            enc.abandon_request.assert_awaited_once_with("dup")

            # Duplicate req_id submitted while first is running: inflight_patches stays exact.
            t2 = asyncio.create_task(
                sched.submit(
                    {
                        "req_id": "dup",
                        "modality": "IMAGE",
                        "num_parts": 1,
                        "part_idx": 0,
                        "mm_items": [{"bytes": b"b"}],
                        "patch_count": 200,
                    }
                )
            )
            await asyncio.sleep(0.01)
            assert sched.inflight_patches == 300
            release.set()
            await asyncio.gather(t1, t2)
            assert sched.inflight_patches == 0
        finally:
            await sched.stop()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# P0-4: _materialize_images_epd never swallows CancelledError
# ---------------------------------------------------------------------------


def test_materialize_images_epd_reraises_cancelled_error_with_local_fallback():
    png = _png_bytes(28, 28, seed=4)
    req_input = SimpleNamespace(
        audio_data=None, video_data=None, mm_content_hashes=None, mm_hashes=None
    )

    async def run():
        proc = _make_k3_processor(language_only=True)
        try:
            _meta, demand = await proc.process_mm_metadata_async(
                [ImageData(url="data:image/png;base64," + base64.b64encode(png).decode())],
                [1, _IMAGE_TOKEN_ID, 2],
                req_input,
                ticket=1,
            )
            tm = object.__new__(TokenizerManager)
            tm.disaggregation_mode = DisaggregationMode.PREFILL
            tm.mm_processor = proc
            tm.mm_receiver = Mock()
            tm.mm_receiver.encode_and_recv_items = AsyncMock(
                return_value=[asyncio.CancelledError()]
            )
            tm.enable_trace = False
            tm.enable_metrics = False
            tm.rid_to_state = {}
            proc.materialize_images_async = AsyncMock()

            with pytest.raises(asyncio.CancelledError):
                await tm._materialize_images_epd(
                    MaterializeImagesReq(
                        rid="rid-cancel", ticket=1, materialization_id=0, image_indices=[0]
                    ),
                    demand,
                )
            proc.materialize_images_async.assert_not_called()
        finally:
            proc.shutdown()
            reset_context()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# P0-5: Corrupt media raises 400 (ValueError); non-demand EPD sync helper;
#       adaptive dispatch + local fallback stays local when need_wait=False
# ---------------------------------------------------------------------------


def test_epd_corrupt_media_raises_value_error_not_503():
    async def run():
        proc = _make_k3_processor(language_only=True)
        try:
            bad_img = ImageData(
                url="data:image/png;base64," + base64.b64encode(b"not-an-image").decode()
            )
            req_input = SimpleNamespace(
                audio_data=None, video_data=None, mm_content_hashes=None, mm_hashes=None
            )
            with pytest.raises(ValueError, match="Could not decode image header"):
                await proc.process_mm_metadata_async(
                    [bad_img],
                    [1, _IMAGE_TOKEN_ID, 2],
                    req_input,
                    ticket=1,
                    require_preprocess_cache=False,
                    allow_video=True,
                    raise_on_corrupt_media=True,
                )
        finally:
            proc.shutdown()
            reset_context()

    asyncio.run(run())


def test_epd_sync_path_for_non_demand_request_and_adaptive_local_bypass():
    png = _png_bytes(28, 28, seed=7)

    async def run():
        proc = _make_k3_processor(language_only=True)
        try:
            tm = object.__new__(TokenizerManager)
            tm.disaggregation_mode = DisaggregationMode.NULL
            tm.mm_processor = proc
            tm.mm_receiver = Mock()
            tm.mm_receiver.encode_and_recv_items = AsyncMock()
            tm.mm_receiver.recv_mm_data = AsyncMock(return_value=None)
            tm.enable_trace = False
            tm.enable_metrics = False
            tm.max_req_input_len = 4096
            tm.rid_to_state = {}
            tm._mm_demand_supported = None
            tm._mm_demand_tickets = itertools.count(1)
            tm.model_config = SimpleNamespace(
                hf_config=SimpleNamespace(architectures=["KimiK31ForConditionalGeneration"])
            )
            tm.tokenizer = None
            tm.served_model_name = "k31"
            tm._drop_decode_mm_features = False
            tm._validate_mm_limits = Mock()
            tm._validate_one_request = Mock()
            tm._prepare_cache_media_digests = AsyncMock()
            tm._prepare_cache_plan = AsyncMock()
            tm._create_tokenized_object = Mock(
                side_effect=lambda obj, txt, ids, emb, mm, tti: SimpleNamespace(
                    obj=obj, input_ids=ids, mm_inputs=mm
                )
            )

            # A. Non-demand request (n=2) uses _encode_epd_sync via /encode_bin.
            fake_emb = torch.ones((1, 8), dtype=torch.float32)
            tm.mm_receiver.encode_and_recv_items = AsyncMock(
                return_value=[
                    SimpleNamespace(
                        item_index=0,
                        embedding=fake_emb,
                        grid_thw=torch.tensor([[1, 2, 2]], dtype=torch.int64),
                        modality=Modality.IMAGE,
                    )
                ]
            )
            obj_n2 = GenerateReqInput(
                input_ids=[1, _IMAGE_TOKEN_ID, 2],
                image_data=[
                    ImageData(
                        url="data:image/png;base64," + base64.b64encode(png).decode()
                    )
                ],
                sampling_params={"n": 2},
                rid="rid-n2",
            )
            obj_n2.need_wait_for_mm_inputs = True
            tok = await tm._tokenize_one_request(obj_n2)
            tm.mm_receiver.encode_and_recv_items.assert_awaited_once()
            tm.mm_receiver.recv_mm_data.assert_not_awaited()
            assert tok.mm_inputs is not None
            assert len(tok.mm_inputs.mm_items) == 1
            assert torch.equal(tok.mm_inputs.mm_items[0].precomputed_embeddings, fake_emb)

            # B. Adaptive dispatch local bypass: need_wait_for_mm_inputs=False stays local!
            tm.mm_receiver.encode_and_recv_items.reset_mock()
            proc.process_mm_data_async = AsyncMock(
                return_value=SimpleNamespace(
                    input_ids=[1, 2, 3], mm_items=[], token_type_ids=None
                )
            )
            obj_local = GenerateReqInput(
                input_ids=[1, _IMAGE_TOKEN_ID, 2],
                image_data=[
                    ImageData(
                        url="data:image/png;base64," + base64.b64encode(png).decode()
                    )
                ],
                rid="rid-local",
            )
            obj_local.need_wait_for_mm_inputs = False
            await tm._tokenize_one_request(obj_local)
            tm.mm_receiver.encode_and_recv_items.assert_not_awaited()
            proc.process_mm_data_async.assert_awaited_once()
        finally:
            proc.shutdown()
            reset_context()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# P0-6: VMM reconstruct consumer_count, release_features clears precomputed,
#       separate packed VMM groups, video fallback DEFER flag, mm_schedule pop
# ---------------------------------------------------------------------------


def test_vmm_and_mixed_precomputed_fixes():
    # 1. reconstruct forwards consumer_count to precomputed_embeddings proxy.
    class _FakeProxy(CudaIpcTensorTransportProxy):
        def __init__(self):
            self.total_consumer_count = 8
            self.calls = []

        def reconstruct_on_target_device(self, target_device, consumer_count=None):
            self.calls.append((target_device, consumer_count))
            return torch.ones(2, 4)

    proxy = _FakeProxy()
    item = MultimodalDataItem(
        modality=Modality.IMAGE,
        feature=None,
        precomputed_embeddings=proxy,
    )
    item.reconstruct(target_device=0, ipc_consumer_count=8)
    assert proxy.calls == [(0, 8)]

    # 2. release_features clears both feature and precomputed_embeddings.
    mm = MultimodalInputs(mm_items=[item])
    mm.release_features()
    assert item.feature is None
    assert item.precomputed_embeddings is None

    # 3. CudaVmmFeatureTransport.wrap_items packs feature and precomputed separately.
    transport = object.__new__(CudaVmmFeatureTransport)
    packed_groups: list[list[torch.Tensor]] = []

    class _FakePool:
        def wrap_tensors(self, tensors):
            packed_groups.append(list(tensors))
            return [SimpleNamespace(packed=i) for i in range(len(tensors))]

        def wrap_tensor(self, tensor):
            return SimpleNamespace(single=tensor.shape)

    transport.pool = _FakePool()
    f0, f1 = torch.ones(2, 2), torch.ones(2, 2)
    p0, p1 = torch.ones(3, 4), torch.ones(3, 4)
    items = [
        MultimodalDataItem(modality=Modality.IMAGE, feature=f0),
        MultimodalDataItem(modality=Modality.IMAGE, precomputed_embeddings=p0),
        MultimodalDataItem(modality=Modality.IMAGE, feature=f1),
        MultimodalDataItem(modality=Modality.IMAGE, precomputed_embeddings=p1),
    ]
    transport.wrap_items(items)
    assert len(packed_groups) == 2
    assert len(packed_groups[0]) == 2 and all(t.shape == (2, 2) for t in packed_groups[0])
    assert len(packed_groups[1]) == 2 and all(t.shape == (3, 4) for t in packed_groups[1])

    # 4. mm_schedule pops duplicate cache_key from unique_misses when later item has precomputed.
    mm_schedule.init_mm_embedding_cache(0)
    shared_id = b"A" * 32
    miss_item = MultimodalDataItem(
        modality=Modality.IMAGE, feature=torch.zeros(4, 2), offsets=[(0, 3)]
    )
    miss_item.set_identity(shared_id)
    precomp_item = MultimodalDataItem(
        modality=Modality.IMAGE,
        feature=None,
        precomputed_embeddings=torch.full((4, 2), 9.0),
        offsets=[(0, 3)],
    )
    precomp_item.set_identity(shared_id)
    vit_called = False

    def _fail_vit(_items):
        nonlocal vit_called
        vit_called = True
        raise AssertionError("ViT must not run when precomputed embedding is present")

    out = mm_schedule._batch_encode_per_image_misses(
        _fail_vit,
        [
            mm_schedule.PerImageRequestInfo(0, [miss_item], [(0, 3)], 0, 4),
            mm_schedule.PerImageRequestInfo(1, [precomp_item], [(0, 3)], 0, 4),
        ],
        device=torch.device("cpu"),
    )
    assert not vit_called
    assert torch.all(out[(shared_id, 4)] == 9.0)


def test_video_fallback_sets_defer_cuda_ipc_key_only_for_cuda_ipc():
    mp4 = _make_mp4(num_frames=4, width=56, height=56, fps=4)

    class _StubDecoder:
        def get_frames_as_tensor(self, indices, num_threads=1):
            return torch.zeros((len(indices), 56, 56, 3), dtype=torch.uint8)

        def close(self):
            pass

    async def run():
        for transport, expected_defer in (("cuda_ipc", True), ("cuda_vmm", None)):
            proc = _make_k3_processor(language_only=True, transport=transport)
            try:
                req_input = SimpleNamespace(
                    rid=f"vid-defer-{transport}",
                    audio_data=None,
                    video_data=[mp4],
                    modalities=["video"],
                    mm_content_hashes=None,
                    mm_hashes=None,
                )
                _, demand = await proc.process_mm_metadata_async(
                    [],
                    [1, _IMAGE_TOKEN_ID, 2],
                    req_input,
                    ticket=1,
                    require_preprocess_cache=False,
                    allow_video=True,
                )
                with patch(
                    "sglang.srt.utils.common.load_video", return_value=_StubDecoder()
                ):
                    out = await proc.materialize_video_chunks_async(demand, [0])
                assert (
                    out.mm_items[0].model_specific_data.get(
                        DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY
                    )
                    is expected_defer
                )
            finally:
                proc.shutdown()
                reset_context()

    asyncio.run(run())


def test_k3_video_env_overrides_applied_on_e_and_reflected_in_cfg_hash():
    base_hash = kimi_k3_media_proc_cfg_hash(_MEDIA_PROC_CFG)
    changed_cfg = dict(_MEDIA_PROC_CFG, sample_fps=2.0)
    assert kimi_k3_media_proc_cfg_hash(changed_cfg) != base_hash

    preproc = EncoderPreprocessor.__new__(EncoderPreprocessor)
    preproc.model_type = "kimi_k31"
    fake_img_proc = SimpleNamespace(media_proc_cfg=dict(_MEDIA_PROC_CFG))
    with (
        envs.SGLANG_K3_VIDEO_SAMPLE_FPS.override(2.0),
        envs.SGLANG_K3_VIDEO_MAX_NUM_FRAMES.override(128),
        envs.SGLANG_K3_VIDEO_IN_PATCH_LIMIT.override(2048),
        patch("transformers.AutoImageProcessor.from_pretrained", return_value=fake_img_proc),
        patch("transformers.AutoVideoProcessor.from_pretrained", return_value=None),
        patch(
            "sglang.srt.disaggregation.encoder.preprocessor.AutoProcessor.from_pretrained",
            side_effect=RuntimeError("no audio"),
        ),
        patch(
            "sglang.srt.disaggregation.encoder.preprocessor.resolve_image_processor_backend",
            return_value="auto",
        ),
        patch("sglang.srt.disaggregation.encoder.preprocessor.get_mm"),
        patch("sglang.srt.disaggregation.encoder.preprocessor.get_serving"),
        patch("sglang.srt.disaggregation.encoder.preprocessor.get_model"),
    ):
        preproc._load_mm_processor(server_args=SimpleNamespace())

    assert preproc.image_processor.media_proc_cfg["sample_fps"] == 2.0
    assert preproc.image_processor.media_proc_cfg["max_num_frames_each_video"] == 128
    assert preproc.image_processor.media_proc_cfg["in_patch_limit_video"] == 2048


# ---------------------------------------------------------------------------
# P0-7: _tokenizer_recv_loop fatal recovery, bootstrap URL norm & no-evict when
#       health check disabled, abort_request cancels demand tasks, /release on 502
# ---------------------------------------------------------------------------


def test_tokenizer_recv_loop_recovers_on_fatal_zmq_error_and_bootstrap_safety():
    async def run():
        receiver = MMReceiverHTTP.__new__(MMReceiverHTTP)
        receiver._active_parts = {}
        receiver._dropped_stale_embeddings = 0
        fut = asyncio.get_running_loop().create_future()
        receiver._active_parts["p1"] = fut
        fake_sock = SimpleNamespace(
            recv_multipart=AsyncMock(
                side_effect=[
                    zmq.ZMQError(errno.EINTR),
                    zmq.ZMQError(zmq.ETERM),
                ]
            ),
            close=Mock(),
        )
        receiver._tokenizer_recv_socket = fake_sock
        receiver._tokenizer_recv_port = 55555

        await receiver._tokenizer_recv_loop()
        assert fut.done()
        with pytest.raises(EncoderItemError) as exc_info:
            fut.result()
        assert exc_info.value.status_code == int(HTTPStatus.BAD_GATEWAY)
        assert receiver._tokenizer_recv_socket is None
        assert receiver._tokenizer_recv_port is None
        fake_sock.close.assert_called_once_with(linger=0)

    asyncio.run(run())

    # Bootstrap URL normalization and no eviction when health_check_interval <= 0.
    bs = object.__new__(EncoderBootstrapServer)
    bs._urls = []
    bs._lock = threading.Lock()
    bs._health_fail_counts = {}
    bs._evicted_urls = {}
    bs._req_fail_timestamps = {}
    bs._health_check_interval = 0.0
    assert bs.register("http://e1:8000/") is True
    assert bs.list_urls() == ["http://e1:8000"]
    with envs.SGLANG_ENCODER_FAIL_EVICT_THRESHOLD.override(1):
        assert bs.record_request_failure("http://e1:8000/", now=10.0) is False
    assert bs.list_urls() == ["http://e1:8000"]


def test_abort_request_cancels_active_mm_demand_tasks():
    async def run():
        tm = object.__new__(TokenizerManager)
        tm.rid_to_state = {
            "rid-1": ReqState(
                out_list=[],
                finished=False,
                event=asyncio.Event(),
                obj=Mock(),
                time_stats=None,
            )
        }
        tm._mm_demand_tasks = set()
        tm._mm_demand_tasks_by_rid = {}
        tm._dispatch_to_scheduler = Mock()
        tm.enable_metrics = False
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def _slow_materialize(_recv_req):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        tm._materialize_images = _slow_materialize
        tm._handle_materialize_images_req(
            MaterializeImagesReq(rid="rid-1", ticket=1, materialization_id=0, image_indices=[0])
        )
        await asyncio.wait_for(started.wait(), timeout=1.0)
        tm.abort_request(rid="rid-1")
        await asyncio.wait_for(cancelled.wait(), timeout=1.0)

    asyncio.run(run())


# ---------------------------------------------------------------------------
# P0-8: DPDispatcher split_multi_image cancels siblings on error & strips _dpitem_
# ---------------------------------------------------------------------------


def test_dp_dispatcher_split_multi_image_cancels_siblings_and_strips_dpitem():
    assert extract_original_req_id("abc_local_part_0_dpitem_2") == "abc"
    assert extract_original_req_id("abc_dpitem_1") == "abc"

    async def run():
        dispatcher = DPDispatcher(
            dp_size=2,
            dispatch_sockets=[object(), object()],
            release_sockets=[object(), object()],
            result_socket=object(),
            worker_processes=[],
        )
        cancelled_sub = asyncio.Event()

        async def fake_dispatch_single(sr):
            if sr["req_id"].endswith("_dpitem_0"):
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled_sub.set()
                    raise
            await asyncio.sleep(0.01)
            raise MMError("worker unavailable", code=HTTPStatus.SERVICE_UNAVAILABLE)

        dispatcher._dispatch_single = fake_dispatch_single
        req = {
            "req_id": "base",
            "modality": "IMAGE",
            "num_parts": 1,
            "part_idx": 0,
            "mm_items": [{"bytes": b"a"}, {"bytes": b"b"}],
            "split_multi_image": True,
        }
        with pytest.raises(MMError):
            await asyncio.wait_for(dispatcher.dispatch(req), timeout=1.0)
        assert cancelled_sub.is_set()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# P1: IMAGE media_proc_cfg_hash -> InternalError (500), malformed content_hash -> 400
# ---------------------------------------------------------------------------


def test_image_cfg_hash_mismatch_is_500_and_malformed_content_hash_is_400():
    img_proc = SimpleNamespace(media_proc_cfg=dict(_MEDIA_PROC_CFG))
    pil = Image.fromarray(np.zeros((28, 28, 3), dtype=np.uint8))

    with pytest.raises(InternalError, match="media_proc_cfg mismatch"):
        prepare_kimi_k3_encoder_inputs(
            [
                {
                    "type": "image",
                    "image": pil,
                    "media_proc_cfg_hash": "sha256:" + "00" * 32,
                }
            ],
            img_proc,
        )

    # Matching cfg hash + mismatched expected_grid_thw -> InternalError (500).
    with pytest.raises(InternalError, match="image grid mismatch"):
        prepare_kimi_k3_encoder_inputs(
            [
                {
                    "type": "image",
                    "image": pil,
                    "media_proc_cfg_hash": kimi_k3_media_proc_cfg_hash(_MEDIA_PROC_CFG),
                    "expected_grid_thw": [1, 8, 8],
                }
            ],
            img_proc,
        )

    # Malformed content_hash in EncoderPreprocessor._load_single_item -> BadRequestError (400).
    preproc = EncoderPreprocessor.__new__(EncoderPreprocessor)
    preproc.use_image_processor_gpu = False
    preproc.encoder_media_processor_config = EncoderMediaProcessorConfig()
    with pytest.raises(BadRequestError):
        preproc._load_single_item(
            {"bytes": _png_bytes(), "content_hash": "not-a-valid-sha256"},
            Modality.IMAGE,
        )
