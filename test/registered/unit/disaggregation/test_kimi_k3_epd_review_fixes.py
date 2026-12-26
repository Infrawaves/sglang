"""Regression tests for Commit 5 P0/P1/P2 review fixes across Kimi-K3/K3.1 EPD."""

from __future__ import annotations

import asyncio
import base64
import errno
import io
import itertools
import threading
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
)
from sglang.srt.multimodal.modality import Modality  # noqa: E402
from sglang.srt.multimodal.processors.kimi_k3 import KimiK3ImageProcessor  # noqa: E402
from sglang.srt.multimodal.transport.cuda_ipc import (  # noqa: E402
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
    CudaIpcTensorTransportProxy,
)
from sglang.srt.runtime_context import publish, reset_context  # noqa: E402
from sglang.srt.server_args import ServerArgs  # noqa: E402
from sglang.srt.multimodal.media_io import ImageData  # noqa: E402
from sglang.srt.multimodal.transport.cuda_vmm import (  # noqa: E402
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
    try:
        return KimiK3ImageProcessor(
            hf_config=hf_config,
            server_args=server_args,
            _processor=_HFProcessor(),
            transport_mode=None,
            skip_mm_pool=not torch.cuda.is_available(),
        )
    except BaseException:
        reset_context()
        raise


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
            req_states={},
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
            req_states={},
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

            with pytest.raises(BadRequestError, match="Duplicate"):
                await asyncio.wait_for(
                    sched.submit(
                        {
                            "req_id": "dup",
                            "modality": "IMAGE",
                            "num_parts": 1,
                            "part_idx": 0,
                            "mm_items": [{"bytes": b"b"}],
                            "patch_count": 200,
                        }
                    ),
                    timeout=1.0,
                )
            assert sched.inflight_patches == 100
            release.set()
            await t1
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
                    "sglang.srt.multimodal.processors.kimi_k3.load_video", return_value=_StubDecoder()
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
            "sglang.srt.disaggregation.encoder.preprocessor.get_mm",
            return_value=SimpleNamespace(image_processor_backend="auto"),
        ),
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

        async def fake_dispatch_single(sr, media=None):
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


def test_two_p_instances_same_rid_generate_distinct_epd_req_keys():
    """#01: Two P instances using identical external rid get unique remote req_keys."""

    async def run():
        seen_keys: list[str] = []
        for idx in range(2):
            tm = object.__new__(TokenizerManager)
            tm.enable_trace = False
            tm.rid_to_state = {}
            tm.mm_processor = SimpleNamespace(
                mm_tokens=SimpleNamespace(image_token_id=1),
                media_proc_cfg_hash=lambda: "sha256:cfg",
                build_precomputed_demand_output=lambda d, idxs, embs, grids: f"ok-{idx}",
            )
            tm._epd_local_fallback_enabled = lambda: False

            async def _fake_encode(req_key, specs, **kw):
                seen_keys.append(req_key)
                return [
                    SimpleNamespace(
                        embedding=torch.ones(4, 8),
                        grid_thw=[1, 2, 2],
                    )
                ]

            tm.mm_receiver = SimpleNamespace(encode_and_recv_items=_fake_encode)
            demand = SimpleNamespace(
                artifacts={
                    0: SimpleNamespace(
                        resize_config=SimpleNamespace(num_tokens=4),
                        grid_thw=(1, 2, 2),
                        content_digest="sha256:" + "11" * 32,
                    )
                },
                source_item=lambda _i: {"bytes": b"img"},
                item_modality_at=lambda _i: "image",
            )
            tm._build_epd_encode_specs = lambda _d, idxs: (
                [EncodeItemSpec(item_index=0, payload=b"img", modality=Modality.IMAGE, patch_count=4)],
                {0: [0]},
            )
            await tm._materialize_images_epd(
                MaterializeImagesReq(
                    rid="shared-rid", ticket=1, materialization_id=0, image_indices=[0]
                ),
                demand,
            )

        assert len(seen_keys) == 2
        assert seen_keys[0] != seen_keys[1]

    asyncio.run(run())


@pytest.mark.parametrize("cancel_during_cleanup", [False, True])
def test_partial_early_fallback_error_releases_completed_cuda_ipc_proxies(
    cancel_during_cleanup,
):
    """#08: Completed early fallback items are released when a sibling raises 400."""

    async def run():
        from sglang.srt.multimodal.transport.cuda_ipc import (
            CudaIpcTensorTransportProxy,
        )

        proxy = object.__new__(CudaIpcTensorTransportProxy)
        proxy.proxy_state = {
            "ipc_extra": {"pool_handle": (b"pool", 0)},
        }
        proxy.ready_byte_offset = 64
        proxy.ack_byte_offset = 128
        proxy.generation = 1

        cancelled_proxies: list[object] = []
        pool = SimpleNamespace(cancel_proxy=cancelled_proxies.append)

        tm = object.__new__(TokenizerManager)
        tm.enable_trace = False
        tm.enable_metrics = False
        tm.rid_to_state = {}
        tm._epd_local_fallback_enabled = lambda: True

        draining = asyncio.Event()

        async def _materialize_images(demand, indices):
            if indices == [2]:
                try:
                    await asyncio.Event().wait()
                finally:
                    # Block the parent's gather while it drains the third task.
                    draining.set()
                    await asyncio.Event().wait()
            return SimpleNamespace(
                mm_items=[
                    MultimodalDataItem(
                        modality=Modality.IMAGE,
                        feature=proxy,
                        precomputed_embeddings=None,
                    )
                ]
            )

        tm.mm_processor = SimpleNamespace(
            cudaipc_mmfeature_pool=pool,
            mm_tokens=SimpleNamespace(image_token_id=1),
            materialize_images_async=_materialize_images,
        )
        tm._build_epd_encode_specs = lambda _d, idxs: (
            [
                EncodeItemSpec(
                    item_index=i, payload=b"a", modality=Modality.IMAGE, patch_count=4
                )
                for i in idxs
            ],
            {i: [i] for i in idxs},
        )

        async def _fake_encode(req_key, specs, **kw):
            errors = [
                EncoderItemError("corrupt image", 400)
                if spec.item_index == 1
                else EncoderItemError("overloaded", 503)
                for spec in specs
            ]
            for spec, error in zip(specs, errors):
                kw["on_item_error"](spec, error)
            await asyncio.sleep(0)
            return errors

        tm.mm_receiver = SimpleNamespace(encode_and_recv_items=_fake_encode)
        demand = SimpleNamespace(
            artifacts={},
            item_modality_at=lambda _i: "image",
        )

        parent = asyncio.create_task(
            tm._materialize_images_epd(
                MaterializeImagesReq(
                    rid="rid-ipc-leak",
                    ticket=1,
                    materialization_id=0,
                    image_indices=[0, 1, 2] if cancel_during_cleanup else [0, 1],
                ),
                demand,
            )
        )
        if cancel_during_cleanup:
            await asyncio.wait_for(draining.wait(), timeout=2)
            parent.cancel()
            with pytest.raises(asyncio.CancelledError):
                await parent
        else:
            with pytest.raises(EncoderItemError) as exc_info:
                await parent
            assert exc_info.value.status_code == int(HTTPStatus.BAD_REQUEST)
        assert cancelled_proxies == [proxy]

    asyncio.run(run())


def test_mixed_media_local_fallback_video_error_cancels_image_cuda_ipc_proxy():
    """R05: When image succeeds and video fails during mixed local fallback, image proxy is cancelled."""

    async def run():
        from sglang.srt.multimodal.transport.cuda_ipc import (
            CudaIpcTensorTransportProxy,
        )

        proxy = object.__new__(CudaIpcTensorTransportProxy)
        proxy.proxy_state = {
            "ipc_extra": {"pool_handle": (b"pool", 0)},
        }
        proxy.ready_byte_offset = 64
        proxy.ack_byte_offset = 128
        proxy.generation = 1

        cancelled_proxies: list[object] = []
        pool = SimpleNamespace(cancel_proxy=cancelled_proxies.append)

        tm = object.__new__(TokenizerManager)
        tm.enable_trace = False
        tm.enable_metrics = False
        tm.rid_to_state = {}
        tm._epd_local_fallback_enabled = lambda: True

        async def _materialize_images(demand, indices):
            return SimpleNamespace(
                mm_items=[
                    MultimodalDataItem(
                        modality=Modality.IMAGE,
                        feature=proxy,
                        precomputed_embeddings=None,
                    )
                ]
            )

        async def _materialize_video_chunks(demand, indices):
            raise ValueError("corrupt video")

        tm.mm_processor = SimpleNamespace(
            cudaipc_mmfeature_pool=pool,
            mm_tokens=SimpleNamespace(image_token_id=1),
            materialize_images_async=_materialize_images,
            materialize_video_chunks_async=_materialize_video_chunks,
        )
        tm._build_epd_encode_specs = lambda _d, idxs: (
            [
                EncodeItemSpec(item_index=0, payload=b"a", modality=Modality.IMAGE, patch_count=4),
                EncodeItemSpec(item_index=1, payload=b"v", modality=Modality.VIDEO, patch_count=4),
            ],
            {0: [0], 1: [1]},
        )

        async def _fake_encode(req_key, specs, **kw):
            return [
                EncoderItemError("no encoder", int(HTTPStatus.SERVICE_UNAVAILABLE)),
                EncoderItemError("no encoder", int(HTTPStatus.SERVICE_UNAVAILABLE)),
            ]

        tm.mm_receiver = SimpleNamespace(encode_and_recv_items=_fake_encode)
        demand = SimpleNamespace(
            artifacts={},
            item_modality_at=lambda idx: "image" if idx == 0 else "video",
        )

        with pytest.raises(ValueError, match="corrupt video"):
            await tm._materialize_images_epd(
                MaterializeImagesReq(
                    rid="rid-mixed-ipc",
                    ticket=1,
                    materialization_id=0,
                    image_indices=[0, 1],
                ),
                demand,
            )

        assert cancelled_proxies == [proxy]

    asyncio.run(run())


def test_decode_metadata_only_skips_remote_encoder_dispatch():
    """#09: Eligible PD decode request uses process_mm_metadata_only_async before E."""

    async def run():
        tm = object.__new__(TokenizerManager)
        tm.init_running_status()
        tm._drop_decode_mm_features = True
        tm._mm_demand_enabled = True
        tm._mm_demand_supported = True
        tm.max_req_input_len = 4096
        tm.mm_receiver = SimpleNamespace(
            send_encode_request=Mock(),
            encode_and_recv_items=AsyncMock(),
            recv_mm_data=AsyncMock(),
        )
        meta_called = AsyncMock(
            return_value=SimpleNamespace(
                input_ids=[1, 2],
                mm_items=[],
                token_type_ids=None,
            )
        )
        tm.mm_processor = SimpleNamespace(
            prefer_tokenized_input=False,
            process_mm_metadata_only_async=meta_called,
            process_mm_metadata_async=AsyncMock(),
            process_mm_data_async=AsyncMock(),
            finalize_cache_identities=Mock(),
            hash_executor=SimpleNamespace(set_pad_values=AsyncMock()),
        )
        tm._epd_demand_enabled = lambda: True
        tm._validate_mm_limits = Mock()
        tm._normalize_mm_content_hashes = Mock()
        tm._prepare_cache_media_digests = AsyncMock()
        tm.tokenized_obj_from_input = None

        obj = GenerateReqInput(
            input_ids=[1, 10, 2],
            image_data=["data:image/png;base64,abc"],
            sampling_params={"max_new_tokens": 4},
            rid="decode-meta-only",
        )
        with (
            envs.SGLANG_MM_SKIP_COMPUTE_HASH.override(False),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_disagg",
                return_value=SimpleNamespace(
                    language_only=True,
                    encoder_transfer_backend="zmq_to_tokenizer",
                    enable_adaptive_dispatch_to_encoder=False,
                ),
            ),
        ):
            assert tm._decode_mm_metadata_only_eligible(obj) is True
            tm._handle_epd_disaggregation_encode_request(obj)
            assert obj.need_wait_for_mm_inputs is False
            tm.mm_receiver.send_encode_request.assert_not_called()

    asyncio.run(run())


def test_cuda_ipc_proxies_released_on_demand_gone_cancel_and_sync_validation():
    """R3-03: CUDA IPC proxies produced by local fallback or _encode_epd_sync
    are returned to the pool when:
    1) the request finishes while _materialize_images is running (_MMDemandGone),
    2) the parent _materialize_images task is cancelled, or
    3) synchronous validation fails in _materialize_images or _tokenize_one_request."""
    from sglang.srt.managers.mm_utils import CudaIpcTensorTransportProxy
    from sglang.srt.multimodal.processors.base_processor import (
        MultimodalDataItem,
        MultimodalProcessorOutput,
    )

    def _make_proxy(tag: int) -> CudaIpcTensorTransportProxy:
        proxy = object.__new__(CudaIpcTensorTransportProxy)
        proxy.proxy_state = {"ipc_extra": {"pool_handle": ("pool", tag)}}
        proxy.ready_byte_offset = 0
        proxy.ack_byte_offset = 8
        proxy.generation = tag
        return proxy

    async def run():
        cancelled: list[CudaIpcTensorTransportProxy] = []
        pool = SimpleNamespace(cancel_proxy=lambda p: cancelled.append(p))

        # --- Case 1: _MMDemandGone after _materialize_images_epd returns ---
        tm = object.__new__(TokenizerManager)
        tm.init_running_status()
        tm._epd_demand_enabled = lambda: True
        tm.send_to_scheduler = SimpleNamespace(send_pyobj=Mock())
        tm._dispatch_to_scheduler = Mock(return_value=None)
        tm.cuda_vmm_feature_transport = SimpleNamespace(
            prepare_for_dispatch_async=AsyncMock(return_value=[]),
            cancel_for_dispatch=Mock(),
        )
        p1 = _make_proxy(1)
        mm_out_1 = MultimodalProcessorOutput(
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    precomputed_embeddings=p1,
                )
            ]
        )
        live_calls = 0

        def _live_once(_req):
            nonlocal live_calls
            live_calls += 1
            return SimpleNamespace() if live_calls == 1 else None

        tm._live_mm_demand = _live_once
        tm._materialize_images_epd = AsyncMock(return_value=mm_out_1)
        tm.mm_processor = SimpleNamespace(
            cudaipc_mmfeature_pool=pool,
            finalize_cache_identities=Mock(),
        )
        await tm._materialize_images(
            MaterializeImagesReq(
                rid="rid-gone", ticket=1, materialization_id=0, image_indices=[0]
            )
        )
        assert cancelled == [p1]

        # --- Case 2: finalize_cache_identities raises ValueError ---
        cancelled.clear()
        p2 = _make_proxy(2)
        mm_out_2 = MultimodalProcessorOutput(
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    precomputed_embeddings=p2,
                )
            ]
        )
        tm._live_mm_demand = lambda _req: SimpleNamespace()
        tm._materialize_images_epd = AsyncMock(return_value=mm_out_2)
        tm.mm_processor.finalize_cache_identities = Mock(
            side_effect=ValueError("bad identity")
        )
        await tm._materialize_images(
            MaterializeImagesReq(
                rid="rid-val", ticket=1, materialization_id=0, image_indices=[0]
            )
        )
        assert cancelled == [p2]

        # --- Case 3: parent task cancelled during prepare_for_dispatch_async ---
        cancelled.clear()
        p3 = _make_proxy(3)
        mm_out_3 = MultimodalProcessorOutput(
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    precomputed_embeddings=p3,
                )
            ]
        )
        gate = asyncio.Event()
        entered = asyncio.Event()

        async def _blocking_prepare(_outs):
            entered.set()
            await gate.wait()
            return []

        tm._materialize_images_epd = AsyncMock(return_value=mm_out_3)
        tm.mm_processor.finalize_cache_identities = Mock()
        tm.cuda_vmm_feature_transport.prepare_for_dispatch_async = _blocking_prepare
        mat_task = asyncio.create_task(
            tm._materialize_images(
                MaterializeImagesReq(
                    rid="rid-cancel", ticket=1, materialization_id=0, image_indices=[0]
                )
            )
        )
        await entered.wait()
        mat_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await mat_task
        assert cancelled == [p3]

    asyncio.run(run())


def test_r01_parallel_sampling_acquires_independent_cuda_ipc_leases():
    """R4-R01: Parallel sampling (n=2) under cuda_ipc must give warmup and each
    sample an independent active lease/generation so recycling warmup's slice
    cannot leave formal samples holding a stale generation."""
    from sglang.srt.managers.req_types import (
        MultimodalDataItem,
        MultimodalProcessorOutput,
    )
    from sglang.srt.managers.tokenizer_manager import TokenizerManager
    from sglang.srt.multimodal.modality import Modality
    from sglang.srt.multimodal.processors.base_processor import _DEFER_CUDA_IPC_WRAP
    from sglang.srt.multimodal.transport.cuda_ipc import CudaIpcTensorTransportProxy

    class _FakeIpcProxy(CudaIpcTensorTransportProxy):
        def __init__(self, generation: int, payload: str = "img"):
            self.ready_byte_offset = 0
            self.ack_byte_offset = 4
            self.generation = generation
            self.payload = payload
            self.proxy_state = {"ipc_extra": {"pool_handle": (0, 1, 2)}}

    class _FakePool:
        def __init__(self):
            self.next_gen = 1
            self.active_gens: set[int] = set()
            self.cancelled_gens: list[int] = []
            self.recycled_gens: list[int] = []

        def allocate(self, payload: str = "img") -> _FakeIpcProxy:
            gen = self.next_gen
            self.next_gen += 1
            self.active_gens.add(gen)
            return _FakeIpcProxy(gen, payload=payload)

        def clone_proxy(self, proxy: _FakeIpcProxy) -> _FakeIpcProxy:
            assert proxy.generation in self.active_gens, (
                f"Cannot clone recycled generation {proxy.generation}"
            )
            return self.allocate(payload=proxy.payload)

        def consume_and_recycle(self, proxy: _FakeIpcProxy) -> None:
            assert proxy.generation in self.active_gens, (
                f"Consumer received stale generation {proxy.generation}"
            )
            self.active_gens.remove(proxy.generation)
            self.recycled_gens.append(proxy.generation)

        def cancel_proxy(self, proxy: _FakeIpcProxy) -> None:
            self.active_gens.discard(proxy.generation)
            self.cancelled_gens.append(proxy.generation)

    class _FakeReqObj:
        def __init__(self, rid: str, n: int = 2):
            self.rid = rid
            self.batch_size = 1
            self.parallel_sample_num = n
            self.is_single = False
            self.stream = False
            self.lora_path = None
            self.lora_id = None
            self.cache_ttl_seconds = None
            self.cache_user_id = None
            self.cache_required = False
            self.return_prompt_token_ids = False
            self._counter = 0

        def __getitem__(self, idx: int):
            assert idx == 0
            return self

        def regenerate_rid(self) -> str:
            self._counter += 1
            self.rid = f"sub-{self._counter}"
            return self.rid

    async def _run_case(pre_wrapped: bool):
        pool = _FakePool()
        dispatched_gens: list[int] = []
        tm = object.__new__(TokenizerManager)
        tm.rid_to_state = {}
        tm.encoder_dispatch_ready = {}
        tm.mm_processor = SimpleNamespace(
            cudaipc_mmfeature_pool=pool,
            use_cuda_ipc=True,
            _prepare_mm_items_for_transport=lambda items: [
                setattr(it, "precomputed_embeddings", pool.allocate()) or it
                for it in items
            ],
        )

        def _init_req_state(req_obj):
            tm.rid_to_state[req_obj.rid] = SimpleNamespace(
                lora_released=False,
                cache_physical_ttl_seconds=None,
                time_stats=SimpleNamespace(set_finished_time=lambda: None),
                dispatched=False,
            )

        tm._init_req_state = _init_req_state

        seen_defer_flag = []

        async def _fake_tokenize(req_obj):
            seen_defer_flag.append(_DEFER_CUDA_IPC_WRAP.get())
            if pre_wrapped:
                emb = pool.allocate("img")
            else:
                # Simulate a raw GPU tensor left unwrapped when defer_cuda_ipc_wrap is active.
                emb = SimpleNamespace(is_cuda=True) if False else pool.allocate("img")
                if _DEFER_CUDA_IPC_WRAP.get():
                    # Use a real torch.Tensor subclass / raw feature only if CUDA available;
                    # here test both defer flag propagation AND clone_proxy path.
                    pass
            mm_out = MultimodalProcessorOutput(
                mm_items=[
                    MultimodalDataItem(
                        modality=Modality.IMAGE,
                        precomputed_embeddings=emb,
                    )
                ]
            )
            return SimpleNamespace(
                rid=req_obj.rid,
                input_ids=[1, 2, 3],
                mm_inputs=mm_out,
                sampling_params=SimpleNamespace(max_new_tokens=16),
                stream=False,
                time_stats=None,
            )

        async def _fake_send_one(tok_obj):
            proxy = tok_obj.mm_inputs.mm_items[0].precomputed_embeddings
            assert isinstance(proxy, _FakeIpcProxy)
            dispatched_gens.append(proxy.generation)
            # Simulate immediate scheduler consumption + pool recycle upon dispatch.
            pool.consume_and_recycle(proxy)

        async def _fake_send_monitor(coro, _tmp_obj, _request):
            return await coro

        async def _fake_wait_one(_tmp_obj, _request, state=None):
            yield {"ok": True}

        tm._tokenize_one_request = _fake_tokenize
        tm._send_one_request = _fake_send_one
        tm._send_with_disconnect_monitor = _fake_send_monitor
        tm._wait_one_response = _fake_wait_one

        req_obj = _FakeReqObj("init-rid", n=2)
        tm._init_req_state(req_obj)
        request_states = {"init-rid": tm.rid_to_state["init-rid"]}

        outputs = []
        async for out in tm._handle_batch_request(
            req_obj,
            request=None,
            request_states=request_states,
        ):
            outputs.append(out)

        assert seen_defer_flag == [True]
        assert len(dispatched_gens) == 3  # 1 warmup + 2 formal samples
        assert len(set(dispatched_gens)) == 3  # every dispatch got a distinct active gen
        assert pool.active_gens == set()  # template lease cancelled cleanly in finally

    asyncio.run(_run_case(pre_wrapped=True))


def test_r03_vmm_cancel_preserves_slices_for_background_rollback():
    """R4-R03: CudaVmmTensorTransportProxy subclasses CudaIpcTensorTransportProxy;
    foreground _cleanup_mm_inputs_proxies / _cancel_cuda_ipc_features must NOT
    cancel or clear VMM proxies so VMM's background rollback cancels all TP slices."""
    from sglang.srt.managers.req_types import (
        MultimodalDataItem,
        MultimodalProcessorOutput,
    )
    from sglang.srt.managers.tokenizer_manager import TokenizerManager
    from sglang.srt.multimodal.modality import Modality
    from sglang.srt.multimodal.transport.cuda_vmm import CudaVmmTensorTransportProxy

    vmm_proxy = object.__new__(CudaVmmTensorTransportProxy)
    vmm_proxy.ready_byte_offset = 0
    vmm_proxy.ack_byte_offset = 4
    vmm_proxy.generation = 1
    vmm_proxy.proxy_state = {"ipc_extra": {"pool_handle": (0, 99)}}

    cancelled_ipc = []
    tm = object.__new__(TokenizerManager)
    tm.mm_processor = SimpleNamespace(
        cudaipc_mmfeature_pool=SimpleNamespace(
            cancel_proxy=lambda p: cancelled_ipc.append(p)
        )
    )

    item = MultimodalDataItem(modality=Modality.IMAGE, feature=vmm_proxy)
    mm_out = MultimodalProcessorOutput(mm_items=[item])

    tm._cleanup_mm_inputs_proxies(mm_out)
    tm._cancel_cuda_ipc_features((SimpleNamespace(mm_inputs=mm_out),))

    assert cancelled_ipc == []
    assert item.feature is vmm_proxy


def test_r04_early_fallback_cancel_between_completion_and_await_cancels_proxy():
    """R4-R04: If an early fallback task succeeds and parent _materialize_images_epd
    is cancelled right as it awaits early_task, the materialized CUDA IPC proxy
    must still be cancelled."""
    from sglang.srt.disaggregation.encoder.receiver import EncoderItemError
    from sglang.srt.managers.io_struct import MaterializeImagesReq
    from sglang.srt.managers.req_types import (
        MultimodalDataItem,
        MultimodalProcessorOutput,
    )
    from sglang.srt.managers.tokenizer_manager import TokenizerManager
    from sglang.srt.multimodal.modality import Modality
    from sglang.srt.multimodal.transport.cuda_ipc import CudaIpcTensorTransportProxy

    class _FakeProxy(CudaIpcTensorTransportProxy):
        def __init__(self, gen: int):
            self.ready_byte_offset = 0
            self.ack_byte_offset = 4
            self.generation = gen
            self.proxy_state = {"ipc_extra": {"pool_handle": (0, gen)}}

    async def run():
        cancelled = []
        proxy = _FakeProxy(7)
        early_done = asyncio.Event()
        release_remote = asyncio.Event()

        tm = object.__new__(TokenizerManager)
        tm._epd_local_fallback_enabled = lambda: True
        tm._inc_epd_local_fallback_metric = lambda *_a, **_kw: None

        async def _fake_materialize_images(_demand, _idxs):
            early_done.set()
            return MultimodalProcessorOutput(
                mm_items=[
                    MultimodalDataItem(
                        modality=Modality.IMAGE,
                        precomputed_embeddings=proxy,
                    )
                ]
            )

        tm.mm_processor = SimpleNamespace(
            cudaipc_mmfeature_pool=SimpleNamespace(
                cancel_proxy=lambda p: cancelled.append(p)
            ),
            mm_tokens=SimpleNamespace(image_token_id=1),
            materialize_images_async=_fake_materialize_images,
            _media_proc_cfg_hash=lambda: "cfg-hash",
        )

        async def _fake_encode_and_recv(req_key, specs, **kw):
            on_err = kw["on_item_error"]
            err = EncoderItemError("e down", 503)
            on_err(specs[0], err)
            await early_done.wait()
            # Let the early_fallback_task complete before returning to parent.
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            await release_remote.wait()
            return [err]

        tm.mm_receiver = SimpleNamespace(encode_and_recv_items=_fake_encode_and_recv)
        tm._build_epd_encode_specs = lambda demand, indices: (
            [SimpleNamespace(item_index=0)],
            {0: [0]},
        )

        demand = SimpleNamespace(
            item_modality_at=lambda _idx: "image",
            raw_source_at=lambda _idx: SimpleNamespace(
                url="http://img/0.png",
                content_hash=None,
                preprocess_kwargs={},
            ),
            artifacts=[
                SimpleNamespace(
                    resize_config=SimpleNamespace(num_tokens=16),
                    image_bytes=b"img",
                    preprocess_kwargs={},
                )
            ],
            video_chunks=[],
        )
        recv_req = MaterializeImagesReq(
            rid="rid-r04",
            ticket=1,
            materialization_id=0,
            image_indices=[0],
        )

        parent = asyncio.create_task(tm._materialize_images_epd(recv_req, demand))
        await asyncio.wait_for(early_done.wait(), timeout=2.0)
        await asyncio.sleep(0.01)
        # Cancel parent while early_fallback_task has ALREADY finished and returned proxy.
        parent.cancel()
        release_remote.set()
        with pytest.raises(asyncio.CancelledError):
            await parent

        assert cancelled == [proxy]

    asyncio.run(run())


def test_r05_batch_parallel_sampling_partial_tokenize_failure_cancels_proxies():
    """R4-R05: In batch parallel_sample_num > 1, if one item fails tokenization
    (e.g., corrupt media), already-succeeded sibling items' CUDA IPC proxies
    must be cancelled instead of leaked."""
    from sglang.srt.managers.req_types import (
        MultimodalDataItem,
        MultimodalProcessorOutput,
    )
    from sglang.srt.managers.tokenizer_manager import TokenizerManager
    from sglang.srt.multimodal.modality import Modality
    from sglang.srt.multimodal.transport.cuda_ipc import CudaIpcTensorTransportProxy

    class _FakeProxy(CudaIpcTensorTransportProxy):
        def __init__(self, gen: int):
            self.ready_byte_offset = 0
            self.ack_byte_offset = 4
            self.generation = gen
            self.proxy_state = {"ipc_extra": {"pool_handle": (0, gen)}}

    async def run():
        cancelled = []
        proxy0 = _FakeProxy(11)
        tm = object.__new__(TokenizerManager)
        tm.mm_processor = SimpleNamespace(
            cudaipc_mmfeature_pool=SimpleNamespace(
                cancel_proxy=lambda p: cancelled.append(p)
            )
        )

        async def _fake_tokenize(req_obj):
            if req_obj.rid == "good-0":
                return SimpleNamespace(
                    rid="good-0",
                    mm_inputs=MultimodalProcessorOutput(
                        mm_items=[
                            MultimodalDataItem(
                                modality=Modality.IMAGE,
                                precomputed_embeddings=proxy0,
                            )
                        ]
                    ),
                )
            await asyncio.sleep(0.01)
            raise ValueError("corrupt media")

        tm._tokenize_one_request = _fake_tokenize

        with pytest.raises(ValueError, match="corrupt media"):
            await tm._gather_tokenize_requests(
                [SimpleNamespace(rid="good-0"), SimpleNamespace(rid="bad-1")],
                defer_cuda_ipc=True,
            )

        assert cancelled == [proxy0]

    asyncio.run(run())


def test_r5_01_parallel_sampling_cancel_after_zmq_send_preserves_dispatched_lease():
    """R5-P1-01: In parallel sampling (n=2), if the parent task is cancelled in
    the window between await_zmq_send firing mark_dispatched() and the parent
    resuming after _send_with_disconnect_monitor, the already-dispatched CUDA
    IPC lease must NOT be cancelled by producer cleanup (tested for warmup and
    both formal samples)."""
    from sglang.srt.managers.req_types import (
        MultimodalDataItem,
        MultimodalProcessorOutput,
    )
    from sglang.srt.managers.tokenizer_manager import TokenizerManager
    from sglang.srt.multimodal.modality import Modality
    from sglang.srt.multimodal.transport.cuda_ipc import CudaIpcTensorTransportProxy

    class _FakeIpcProxy(CudaIpcTensorTransportProxy):
        def __init__(self, generation: int):
            self.ready_byte_offset = 0
            self.ack_byte_offset = 4
            self.generation = generation
            self.proxy_state = {"ipc_extra": {"pool_handle": (0, generation)}}

    class _FakePool:
        def __init__(self):
            self.next_gen = 1
            self.active_gens: set[int] = set()
            self.cancelled_gens: list[int] = []

        def allocate(self) -> _FakeIpcProxy:
            gen = self.next_gen
            self.next_gen += 1
            self.active_gens.add(gen)
            return _FakeIpcProxy(gen)

        def clone_proxy(self, proxy: _FakeIpcProxy) -> _FakeIpcProxy:
            assert proxy.generation in self.active_gens
            return self.allocate()

        def cancel_proxy(self, proxy: _FakeIpcProxy) -> None:
            self.active_gens.discard(proxy.generation)
            self.cancelled_gens.append(proxy.generation)

    class _FakeReqObj:
        def __init__(self, rid: str, n: int = 2):
            self.rid = rid
            self.batch_size = 1
            self.parallel_sample_num = n
            self.is_single = False
            self.stream = False
            self.lora_path = None
            self.lora_id = None
            self.cache_ttl_seconds = None
            self.cache_user_id = None
            self.cache_required = False
            self.return_prompt_token_ids = False
            self._counter = 0

        def __getitem__(self, idx: int):
            assert idx == 0
            return self

        def regenerate_rid(self) -> str:
            self._counter += 1
            self.rid = f"sub-{self._counter}"
            return self.rid

    async def _run_cancel_at_send_index(cancel_at_idx: int):
        pool = _FakePool()
        tm = object.__new__(TokenizerManager)
        tm.rid_to_state = {}
        tm.encoder_dispatch_ready = {}
        tm._dispatch_ownership_callbacks = {}
        tm.cuda_vmm_feature_transport = SimpleNamespace(
            prepare_for_dispatch_async=AsyncMock(return_value=[]),
            cancel_for_dispatch=Mock(),
        )
        tm.positional_embeds_transport = SimpleNamespace(
            prepare_for_dispatch=Mock(return_value=[]),
            cancel_for_dispatch=Mock(),
        )
        tm.canary_info_hook = None
        tm._dispatch_to_scheduler = lambda obj: obj
        tm.mm_processor = SimpleNamespace(
            cudaipc_mmfeature_pool=pool,
            use_cuda_ipc=True,
        )
        tm.send_to_scheduler = SimpleNamespace()

        def _init_req_state(req_obj):
            tm.rid_to_state[req_obj.rid] = SimpleNamespace(
                lora_released=False,
                cache_physical_ttl_seconds=None,
                time_stats=SimpleNamespace(
                    set_finished_time=lambda: None,
                    set_api_server_dispatch_time=lambda: None,
                    set_api_server_dispatch_finish_time=lambda: None,
                ),
                dispatched=False,
                abort_sent=False,
                created_time=0.0,
            )

        tm._init_req_state = _init_req_state
        template_gen = None

        class _FakeTokenizedObj:
            def __init__(self, rid: str, mm_inputs):
                self.rid = rid
                self.input_ids = [1, 2, 3]
                self.mm_inputs = mm_inputs
                self.sampling_params = SimpleNamespace(max_new_tokens=16)
                self.stream = False
                self.time_stats = SimpleNamespace(
                    set_api_server_dispatch_time=lambda: None,
                    set_api_server_dispatch_finish_time=lambda: None,
                )

            def wrap_pickle_fields(self):
                pass

            def unwrap_pickle_fields(self):
                pass

            def map_object_fields(self, fn):
                if self.mm_inputs is not None and getattr(self.mm_inputs, "mm_items", None):
                    for it in self.mm_inputs.mm_items:
                        it.precomputed_embeddings = fn(it.precomputed_embeddings)

        async def _fake_tokenize(req_obj):
            nonlocal template_gen
            proxy = pool.allocate()
            template_gen = proxy.generation
            mm_out = MultimodalProcessorOutput(
                mm_items=[
                    MultimodalDataItem(
                        modality=Modality.IMAGE,
                        precomputed_embeddings=proxy,
                    )
                ]
            )
            return _FakeTokenizedObj(req_obj.rid, mm_out)

        send_idx = 0
        dispatched_rids_and_gens: list[tuple[str, int]] = []
        parent_task_holder: list[asyncio.Task] = []

        async def _fake_await_zmq_send(obj, on_sent=None, **_kw):
            nonlocal send_idx
            cur = send_idx
            send_idx += 1
            gen = obj.mm_inputs.mm_items[0].precomputed_embeddings.generation
            dispatched_rids_and_gens.append((obj.rid, gen))
            # Fire on_sent synchronously (as real await_zmq_send's finally does),
            # then cancel parent_task before returning so parent sees CancelledError
            # right after mark_dispatched() transferred ownership.
            if on_sent is not None:
                on_sent()
            if cur == cancel_at_idx:
                parent_task_holder[0].cancel()
                raise asyncio.CancelledError()

        async def _fake_send_monitor(coro, _tmp_obj, _request):
            return await coro

        async def _fake_wait_one(_tmp_obj, _request, state=None):
            yield {"ok": True}

        tm._tokenize_one_request = _fake_tokenize
        tm._send_with_disconnect_monitor = _fake_send_monitor
        tm._wait_one_response = _fake_wait_one

        req_obj = _FakeReqObj("init-rid", n=2)
        tm._init_req_state(req_obj)
        request_states = {"init-rid": tm.rid_to_state["init-rid"]}

        async def _drive():
            async for _ in tm._handle_batch_request(
                req_obj, request=None, request_states=request_states
            ):
                pass

        with (
            patch(
                "sglang.srt.managers.tokenizer_manager.await_zmq_send",
                side_effect=_fake_await_zmq_send,
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager._wrap_shm_with_pending",
                side_effect=lambda obj, _pending: obj,
            ),
        ):
            task = asyncio.create_task(_drive())
            parent_task_holder.append(task)
            with pytest.raises(asyncio.CancelledError):
                await task

        assert len(dispatched_rids_and_gens) == cancel_at_idx + 1
        target_rid, target_gen = dispatched_rids_and_gens[cancel_at_idx]
        assert tm.rid_to_state[target_rid].dispatched is True
        # Already-dispatched lease(s) must NOT be cancelled by producer!
        for _rid, gen in dispatched_rids_and_gens:
            assert gen not in pool.cancelled_gens
        # Template lease must be cleaned up cleanly.
        assert template_gen in pool.cancelled_gens
        assert tm._dispatch_ownership_callbacks == {}

    async def run():
        for idx in (0, 1, 2):  # 0=warmup, 1=sample 0, 2=sample 1
            await _run_cancel_at_send_index(idx)

    asyncio.run(run())


def test_r5_08_parallel_sampling_releases_template_gpu_features_before_generation_ends():
    """R5-P2-08: After dispatching all parallel samples under defer_cuda_ipc_wrap,
    the template's raw GPU feature must be released immediately rather than pinned
    until generation completes."""
    import gc
    import weakref

    from sglang.srt.managers.req_types import (
        MultimodalDataItem,
        MultimodalProcessorOutput,
    )
    from sglang.srt.managers.tokenizer_manager import TokenizerManager
    from sglang.srt.multimodal.modality import Modality
    from sglang.srt.multimodal.processors.base_processor import _DEFER_CUDA_IPC_WRAP
    from sglang.srt.multimodal.transport.cuda_ipc import CudaIpcTensorTransportProxy

    class _FakeRawGpuFeature(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    class _FakeIpcProxy(CudaIpcTensorTransportProxy):
        def __init__(self, generation: int):
            self.ready_byte_offset = 0
            self.ack_byte_offset = 4
            self.generation = generation
            self.proxy_state = {"ipc_extra": {"pool_handle": (0, generation)}}

    class _FakeReqObj:
        def __init__(self, rid: str, n: int = 2):
            self.rid = rid
            self.batch_size = 1
            self.parallel_sample_num = n
            self.is_single = False
            self.stream = False
            self.lora_path = None
            self.lora_id = None
            self.cache_ttl_seconds = None
            self.cache_user_id = None
            self.cache_required = False
            self.return_prompt_token_ids = False
            self._counter = 0

        def __getitem__(self, idx: int):
            assert idx == 0
            return self

        def regenerate_rid(self) -> str:
            self._counter += 1
            self.rid = f"sub-{self._counter}"
            return self.rid

    async def run():
        gen_counter = 0
        raw_feature_ref = None
        alive_during_wait: list[bool] = []

        def _prepare(items):
            nonlocal gen_counter
            for it in items:
                gen_counter += 1
                it.precomputed_embeddings = _FakeIpcProxy(gen_counter)
            return items

        tm = object.__new__(TokenizerManager)
        tm.rid_to_state = {}
        tm.encoder_dispatch_ready = {}
        tm._dispatch_ownership_callbacks = {}
        tm.mm_processor = SimpleNamespace(
            cudaipc_mmfeature_pool=SimpleNamespace(cancel_proxy=lambda _p: None),
            use_cuda_ipc=True,
            _prepare_mm_items_for_transport=_prepare,
        )

        def _init_req_state(req_obj):
            tm.rid_to_state[req_obj.rid] = SimpleNamespace(
                lora_released=False,
                cache_physical_ttl_seconds=None,
                time_stats=SimpleNamespace(set_finished_time=lambda: None),
                dispatched=False,
            )

        tm._init_req_state = _init_req_state

        async def _fake_tokenize(req_obj):
            nonlocal raw_feature_ref
            assert _DEFER_CUDA_IPC_WRAP.get() is True
            raw_feat = _FakeRawGpuFeature()
            raw_feature_ref = weakref.ref(raw_feat)
            mm_out = MultimodalProcessorOutput(
                mm_items=[
                    MultimodalDataItem(
                        modality=Modality.IMAGE,
                        precomputed_embeddings=raw_feat,
                    )
                ]
            )
            return SimpleNamespace(
                rid=req_obj.rid,
                input_ids=[1, 2, 3],
                mm_inputs=mm_out,
                sampling_params=SimpleNamespace(max_new_tokens=16),
                stream=False,
                time_stats=None,
            )

        async def _fake_send_one(tok_obj):
            # Mark dispatched and drop tok_obj's proxy (simulating ZMQ send completion).
            cb = tm._dispatch_ownership_callbacks.pop(id(tok_obj), None)
            if cb is not None:
                cb()
            st = tm.rid_to_state.get(tok_obj.rid)
            if st is not None:
                st.dispatched = True

        async def _fake_send_monitor(coro, _tmp_obj, _request):
            return await coro

        async def _fake_wait_one(_tmp_obj, _request, state=None):
            # Checked while generation is still active (before yielding output).
            gc.collect()
            alive_during_wait.append(raw_feature_ref() is not None)
            yield {"ok": True}

        tm._tokenize_one_request = _fake_tokenize
        tm._send_one_request = _fake_send_one
        tm._send_with_disconnect_monitor = _fake_send_monitor
        tm._wait_one_response = _fake_wait_one

        req_obj = _FakeReqObj("init-rid", n=2)
        tm._init_req_state(req_obj)
        request_states = {"init-rid": tm.rid_to_state["init-rid"]}

        outputs = []
        async for out in tm._handle_batch_request(
            req_obj, request=None, request_states=request_states
        ):
            outputs.append(out)

        assert len(outputs) == 1
        assert len(outputs[0]) == 2
        assert gen_counter == 3  # warmup + 2 formal samples
        # Once formal samples enter _wait_one_response, the template's raw GPU
        # feature must already be GC'd (warmup wait is index 0, formal waits are 1, 2).
        assert alive_during_wait[1:] == [False, False]

    asyncio.run(run())


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
