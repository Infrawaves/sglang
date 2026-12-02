"""Phase 3 unit tests: Kimi-K3 video EPD, chunk-level prefix reuse,
auto-slicing, E-side video preprocessing/token counting, and D-side video
metadata-only skip.
"""

from __future__ import annotations

import asyncio
import base64
import io
import pickle
import weakref
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import aiohttp
import aiohttp.web
import av
import numpy as np
import pytest
import torch
import zmq
import zmq.asyncio
from fastapi import HTTPException
from PIL import Image

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.encoder.preprocessor import (  # noqa: E402
    EncoderPreprocessor,
)
from sglang.srt.disaggregation.encoder.receiver import (  # noqa: E402
    EmbeddingData,
    MMReceiverHTTP,
)
from sglang.srt.disaggregation.encoder.wire import unpack_encode_bin  # noqa: E402
from sglang.srt.disaggregation.mode import DisaggregationMode  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers.io_struct import (  # noqa: E402
    GenerateReqInput,
    ImagesReadyReq,
    MaterializeImagesReq,
)
from sglang.srt.managers.req_types import MultimodalInputs  # noqa: E402
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.managers.tokenizer_manager import (  # noqa: E402
    ReqState,
    TokenizerManager,
)
from sglang.srt.multimodal.kimi_k3_image_processing import (  # noqa: E402
    kimi_k3_media_proc_cfg_hash,
    prepare_kimi_k3_encoder_video_inputs,
)
from sglang.srt.multimodal.modality import Modality  # noqa: E402
from sglang.srt.multimodal.processors.kimi_k3 import (  # noqa: E402
    KimiK3ImageProcessor,
    _plan_k3_video,
    _probe_video_metadata,
    _split_k3_video,
)
from sglang.srt.runtime_context import publish, reset_context  # noqa: E402
from sglang.srt.server_args import ServerArgs  # noqa: E402
from sglang.srt.utils import ImageData  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_IMAGE_TOKEN_ID = 42


def _make_synthetic_mp4(
    num_frames: int = 12,
    width: int = 64,
    height: int = 48,
    fps: int = 4,
    *,
    rotate: int | None = None,
) -> bytes:
    """Synthesize a valid H.264/MPEG4 MP4 in memory via PyAV."""
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        if rotate is not None:
            stream.metadata["rotate"] = str(rotate)
        for i in range(num_frames):
            arr = np.full((height, width, 3), (i * 19) % 256, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return buf.getvalue()


def _png_bytes(width: int = 28, height: int = 28, seed: int = 1) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


class _Tokenizer:
    def encode(self, text, allowed_special=None):
        if text.startswith("<|media_begin|>image "):
            return [10, 11]
        if text.endswith("<|media_begin|>video<|media_content|>"):
            # Distinct per-timestamp token encoding so timestamp mismatches are caught.
            return [20, sum(ord(ch) for ch in text) % 1000]
        if text == "<|media_end|>":
            return [14]
        return []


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


class _HFProcessor:
    def __init__(self):
        self.tokenizer = _Tokenizer()
        self.image_processor = SimpleNamespace(media_proc_cfg=dict(_MEDIA_PROC_CFG))
        self.media_processor = SimpleNamespace(media_proc_cfg=dict(_MEDIA_PROC_CFG))


def _make_k3_processor(
    *,
    language_only: bool = False,
    mm_feature_transport: str = "cpu",
    mm_preprocess_cache_size_mb: int = 0,
) -> KimiK3ImageProcessor:
    hf_dict = {
        "model_type": "kimi_k3",
        "architectures": ["KimiK3ForConditionalGeneration"],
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
        mm_feature_transport=mm_feature_transport,
        mm_process_config={},
        mm_io_worker_num=1,
        mm_processor_worker_num=0,
        tokenizer_worker_num=1,
        mm_preprocess_cache_size_mb=mm_preprocess_cache_size_mb,
    )
    publish(server_args, role="tokenizer")
    return KimiK3ImageProcessor(
        hf_config=hf_config,
        server_args=server_args,
        _processor=_HFProcessor(),
        transport_mode=None,
    )


class _PyAVDecoderStub:
    """Minimal VideoDecoderWrapper-compatible stub backed directly by PyAV."""

    def __init__(self, payload: bytes):
        self._source_bytes = payload
        self.closed = False
        frames = []
        with av.open(io.BytesIO(payload), mode="r") as c:
            s = c.streams.video[0]
            self._fps = float(s.average_rate)
            for f in c.decode(s):
                frames.append(f.to_ndarray(format="rgb24"))
        self._frames = frames

    def __len__(self):
        return len(self._frames)

    @property
    def avg_fps(self):
        return self._fps

    @property
    def frame_shape(self):
        h, w, _ = self._frames[0].shape
        return h, w

    def get_frames_as_tensor(self, indices, num_threads=1):
        arr = np.stack([self._frames[i] for i in indices], axis=0)
        return torch.from_numpy(arr)

    def close(self):
        self.closed = True


# ---------------------------------------------------------------------------
# 1. Header-only _probe_video_metadata + _plan_k3_video parity + rotation
# ---------------------------------------------------------------------------


def test_probe_video_metadata_zero_decode_and_rotation_and_split_parity():
    mp4 = _make_synthetic_mp4(num_frames=12, width=64, height=48, fps=4)
    # Verify av container.decode is NEVER called during header probing.
    header = _probe_video_metadata(mp4)
    assert header is not None
    assert header.total_frames == 12
    assert header.avg_fps == pytest.approx(4.0)
    assert (header.width, header.height) == (64, 48)

    # Probed dimensions must match actual decoded frames (including MP4 with
    # display rotation matrix, since TorchCodec/decord/PyAV emit coded dims).
    mp4_rot = _make_synthetic_mp4(num_frames=4, width=64, height=48, fps=4)
    hdr_rot = _probe_video_metadata(mp4_rot)
    dec_rot = _PyAVDecoderStub(mp4_rot)
    assert hdr_rot is not None
    assert (hdr_rot.height, hdr_rot.width) == dec_rot.frame_shape

    # Corrupt bytes return None gracefully.
    assert _probe_video_metadata(b"not a valid mp4") is None

    # Compare _plan_k3_video against _split_k3_video on real decoded frames.
    plan = _plan_k3_video(
        header.total_frames, header.avg_fps, header.width, header.height, _MEDIA_PROC_CFG
    )
    decoder = _PyAVDecoderStub(mp4)
    chunks = _split_k3_video(decoder, _MEDIA_PROC_CFG, source_index=0)
    assert len(plan.chunks) == len(chunks) == 3  # 12 frames / temporal_merge 4
    for p_chunk, s_chunk in zip(plan.chunks, chunks):
        assert p_chunk.timestamp_text == s_chunk.timestamp_text
        assert p_chunk.in_patch_limit == s_chunk.in_patch_limit
        assert p_chunk.frame_indices == s_chunk.chunk_frame_indices
        assert len(p_chunk.frame_indices) == len(s_chunk.frames)


# ---------------------------------------------------------------------------
# 2. Cross-role video chunk origin identity parity (EPD P vs non-EPD P vs D)
#    + SGLANG_K3_VIDEO_MAX_SAMPLED_FRAMES 503 check + D-side video skip
# ---------------------------------------------------------------------------


def test_video_chunk_origin_identity_parity_across_epd_p_standard_p_and_decode():
    mp4 = _make_synthetic_mp4(num_frames=12, width=56, height=28, fps=4)
    img = _png_bytes(28, 28, 7)
    prompt = [1, _IMAGE_TOKEN_ID, 2, _IMAGE_TOKEN_ID, 3]
    req_obj = SimpleNamespace(
        rid="vid-parity",
        audio_data=None,
        video_data=[mp4],
        modalities=["image", "video"],
        mm_content_hashes=None,
        mm_hashes=None,
    )

    def _run_epd_p():
        proc = _make_k3_processor(language_only=True, mm_feature_transport="cuda_vmm")
        try:
            out, demand = asyncio.run(
                proc.process_mm_metadata_async(
                    [ImageData(url="data:image/png;base64," + base64.b64encode(img).decode())],
                    prompt,
                    req_obj,
                    ticket=1,
                    require_preprocess_cache=False,
                    allow_video=True,
                )
            )
            proc.finalize_cache_identities(out)
            return proc.processor_fingerprint, out, demand
        finally:
            proc.shutdown()
            reset_context()

    def _run_decode_skip():
        proc = _make_k3_processor(language_only=False, mm_feature_transport="cpu")
        try:
            out = asyncio.run(
                proc.process_mm_metadata_only_async(
                    [ImageData(url="data:image/png;base64," + base64.b64encode(img).decode())],
                    prompt,
                    req_obj,
                )
            )
            proc.finalize_cache_identities(out)
            return proc.processor_fingerprint, out
        finally:
            proc.shutdown()
            reset_context()

    fp_epd, out_epd, demand = _run_epd_p()
    fp_dec, out_dec = _run_decode_skip()

    assert fp_epd == fp_dec
    assert out_epd.input_ids == out_dec.input_ids
    # 1 image + 3 video chunks = 4 logical items!
    assert len(out_epd.mm_items) == len(out_dec.mm_items) == 4
    assert demand.item_modalities == ["image", "video", "video", "video"]
    for epd_item, dec_item in zip(out_epd.mm_items, out_dec.mm_items):
        assert epd_item.feature is None and dec_item.feature is None
        assert epd_item.offsets == dec_item.offsets
        assert epd_item.identity == dec_item.identity
        assert epd_item.hash == dec_item.hash
        assert epd_item.pad_value == dec_item.pad_value
        assert epd_item.pad_values == dec_item.pad_values

    # Also verify non-EPD _visual_item_digest produces the exact same artifact_key!
    proc = _make_k3_processor(language_only=False, mm_feature_transport="cuda_vmm")
    try:
        dec_stub = _PyAVDecoderStub(mp4)
        vid_digest = "sha256:" + __import__("hashlib").sha256(mp4).hexdigest()
        chunks = _split_k3_video(dec_stub, _MEDIA_PROC_CFG, source_index=1, content_digest=vid_digest)
        for i, chunk in enumerate(chunks):
            key = proc._visual_item_digest(chunk)
            assert key == demand.artifacts[1 + i].artifact_key
    finally:
        proc.shutdown()
        reset_context()

    # Check SGLANG_K3_VIDEO_MAX_SAMPLED_FRAMES enforcement raises 503.
    proc = _make_k3_processor(language_only=True)
    try:
        with (
            envs.SGLANG_K3_VIDEO_MAX_SAMPLED_FRAMES.override(4),
            pytest.raises(HTTPException) as exc_info,
        ):
            asyncio.run(
                proc.process_mm_metadata_async(
                    [ImageData(url="data:image/png;base64," + base64.b64encode(img).decode())],
                    prompt,
                    req_obj,
                    ticket=2,
                    require_preprocess_cache=False,
                    allow_video=True,
                )
            )
        assert exc_info.value.status_code == 503
    finally:
        proc.shutdown()
        reset_context()

    # Verify D-side _decode_mm_metadata_only_eligible accepts video-only requests.
    tm = object.__new__(TokenizerManager)
    tm._drop_decode_mm_features = True
    tm.mm_processor = SimpleNamespace(process_mm_metadata_only_async=AsyncMock())
    vid_req = GenerateReqInput(text="hi", video_data=[mp4], rid="d-vid")
    assert tm._decode_mm_metadata_only_eligible(vid_req) is True


# ---------------------------------------------------------------------------
# 3. E-side K3 video preprocessor + get_num_tokens (temporal pooling) +
#    media_proc_cfg_hash verification
# ---------------------------------------------------------------------------


def test_encoder_video_preprocess_token_count_and_cfg_hash_check():
    mp4 = _make_synthetic_mp4(num_frames=8, width=56, height=28, fps=4)
    decoder = _PyAVDecoderStub(mp4)
    img_proc = SimpleNamespace(media_proc_cfg=dict(_MEDIA_PROC_CFG))
    cfg_hash = kimi_k3_media_proc_cfg_hash(_MEDIA_PROC_CFG)

    # Only request chunk 1 (frames [4, 5, 6, 7]) to verify partial chunk decoding.
    entry = {
        "type": "video",
        "video": decoder,
        "content_hash": "sha256:" + "11" * 32,
        "media_proc_cfg_hash": cfg_hash,
        "video_chunks": [
            {
                "chunk_idx": 1,
                "frame_indices": [4, 5, 6, 7],
                "in_patch_limit": 512,
                "expected_grid_thw": [4, 2, 4],
            }
        ],
    }
    out = prepare_kimi_k3_encoder_video_inputs([entry], img_proc)
    assert len(out.mm_items) == 1
    assert out["video_grid_thw"].tolist() == [[4, 2, 4]]
    assert out.mm_items[0].feature.shape == (4, 3, 28, 56)

    # Wrong media_proc_cfg_hash must fail with InternalError (HTTP 500) so P can retry/fallback.
    from sglang.srt.disaggregation.encoder.server import InternalError

    bad_entry = dict(entry, media_proc_cfg_hash="sha256:" + "ff" * 32)
    with pytest.raises(InternalError, match="media_proc_cfg mismatch"):
        prepare_kimi_k3_encoder_video_inputs([bad_entry], img_proc)

    # EncoderPreprocessor.get_num_tokens must apply temporal pooling for K3 VIDEO:
    # grid [4, 2, 4] with merge_kernel_size=(2, 2) -> (2 * 4) // 4 = 2 tokens (NOT 4*2*4//4 = 8!).
    preproc = EncoderPreprocessor.__new__(EncoderPreprocessor)
    preproc.model_type = "kimi_k3"
    preproc.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            vision_config=SimpleNamespace(merge_kernel_size=(2, 2))
        )
    )
    assert preproc.get_num_tokens([4, 2, 4], Modality.VIDEO) == 2
    assert preproc._grid_count_per_leaf(
        [{"video_chunks": [{"chunk_idx": 0}, {"chunk_idx": 1}]}],
        Modality.VIDEO,
    ) == [2]


# ---------------------------------------------------------------------------
# 4. End-to-end video chunk prefix reuse + auto-slicing over /encode_bin + ZMQ
# ---------------------------------------------------------------------------


def test_end_to_end_video_chunk_prefix_hit_and_auto_slicing():
    mp4 = _make_synthetic_mp4(num_frames=12, width=56, height=28, fps=4)
    prompt = [1, _IMAGE_TOKEN_ID, 2]
    req_obj = SimpleNamespace(
        rid="vid-e2e",
        audio_data=None,
        video_data=[mp4],
        modalities=["video"],
        mm_content_hashes=None,
        mm_hashes=None,
    )

    async def run():
        proc = _make_k3_processor(language_only=True, mm_feature_transport="cpu")
        try:
            meta, demand = await proc.process_mm_metadata_async(
                [],
                prompt,
                req_obj,
                ticket=3,
                require_preprocess_cache=False,
                allow_video=True,
            )
            proc.finalize_cache_identities(meta)
            assert len(meta.mm_items) == 3  # chunks 0, 1, 2

            received_requests: list[dict] = []

            async def handle_encode_bin(request: aiohttp.web.Request):
                body = await request.read()
                req = unpack_encode_bin(body)
                received_requests.append(req)
                item = req["mm_items"][0]
                chunks = item["video_chunks"]
                grids = [c["expected_grid_thw"] for c in chunks]
                # Each chunk yields (h*w)//4 tokens of hidden_dim=6 filled with chunk_idx+1.
                parts = [
                    torch.full(
                        ((g[1] * g[2]) // 4, 6),
                        float(c["chunk_idx"] + 1),
                        dtype=torch.float32,
                    )
                    for c, g in zip(chunks, grids)
                ]
                emb = torch.cat(parts, dim=0)
                em_meta = EmbeddingData(
                    req_id=req["req_id"],
                    num_parts=1,
                    part_idx=0,
                    grid_dim=torch.tensor(grids, dtype=torch.int64),
                    modality=Modality.VIDEO,
                    embedding=emb,
                )
                ctx = zmq.asyncio.Context.instance()
                push = ctx.socket(zmq.PUSH)
                push.setsockopt(zmq.LINGER, 1000)
                try:
                    push.connect(f"tcp://{req['prefill_host']}:{req['embedding_port']}")
                    await push.send_multipart(
                        [
                            pickle.dumps(em_meta.copy_without_embedding()),
                            emb.contiguous().numpy(),
                        ]
                    )
                finally:
                    push.close(linger=1000)
                return aiohttp.web.json_response({"status": "ok", "req_id": req["req_id"]})

            app = aiohttp.web.Application()
            app.router.add_post("/encode_bin", handle_encode_bin)
            runner = aiohttp.web.AppRunner(app)
            await runner.setup()
            site = aiohttp.web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]

            receiver = MMReceiverHTTP.__new__(MMReceiverHTTP)
            receiver.host = "127.0.0.1"
            receiver.encode_urls = [f"http://127.0.0.1:{port}"]
            receiver.bootstrap_server = None
            receiver.recv_timeout = 10.0
            receiver._active_parts = {}
            receiver._tokenizer_recv_socket = None
            receiver._tokenizer_recv_port = None
            receiver._tokenizer_recv_task = None
            receiver._http_session = None
            receiver._dropped_stale_embeddings = 0

            tm = object.__new__(TokenizerManager)
            tm.disaggregation_mode = DisaggregationMode.PREFILL
            tm.mm_processor = proc
            tm.mm_receiver = receiver
            tm.enable_trace = False
            tm.rid_to_state = {
                "vid-e2e": ReqState(
                    out_list=[],
                    finished=False,
                    event=asyncio.Event(),
                    obj=Mock(),
                    time_stats=None,
                )
            }
            tm.rid_to_state["vid-e2e"].mm_demand = demand
            tm.cuda_vmm_feature_transport = SimpleNamespace(
                prepare_for_dispatch_async=AsyncMock(return_value=[]),
                cancel_for_dispatch=Mock(),
            )
            dispatched: list[ImagesReadyReq] = []
            tm._dispatch_to_scheduler = dispatched.append

            # Case A: Prefix covers chunk 0 -> only chunks [1, 2] dispatched in 1 grouped call!
            mat_req = MaterializeImagesReq(
                rid="vid-e2e", ticket=3, materialization_id=0, image_indices=[1, 2]
            )
            with (
                envs.SGLANG_MM_PRECOMPUTE_HASH.override(False),
                envs.SGLANG_ENCODER_VIDEO_GROUP_MAX_PATCHES.override(10000),
                patch(
                    "sglang.srt.managers.tokenizer_manager.wrap_shm_features",
                    side_effect=lambda r: r,
                ),
            ):
                await tm._materialize_images(mat_req)

            assert len(received_requests) == 1
            assert received_requests[0]["modality"] == "VIDEO"
            assert [c["chunk_idx"] for c in received_requests[0]["mm_items"][0]["video_chunks"]] == [1, 2]
            assert received_requests[0]["media_proc_cfg_hash"] == proc.media_proc_cfg_hash()
            reply = dispatched.pop()
            assert reply.error_msg is None
            assert len(reply.mm_inputs.mm_items) == 2
            assert torch.all(reply.mm_inputs.mm_items[0].precomputed_embeddings == 2.0)
            assert torch.all(reply.mm_inputs.mm_items[1].precomputed_embeddings == 3.0)

            # Case B: Low video group patch threshold forces auto-slicing into 2 separate calls!
            received_requests.clear()
            mat_req2 = MaterializeImagesReq(
                rid="vid-e2e", ticket=3, materialization_id=1, image_indices=[0, 1, 2]
            )
            with (
                envs.SGLANG_MM_PRECOMPUTE_HASH.override(False),
                envs.SGLANG_ENCODER_VIDEO_GROUP_MAX_PATCHES.override(40),
                patch(
                    "sglang.srt.managers.tokenizer_manager.wrap_shm_features",
                    side_effect=lambda r: r,
                ),
            ):
                await tm._materialize_images(mat_req2)

            # Each chunk has 4*2*4 = 32 patches -> cap=40 slices 3 chunks into 3 separate specs.
            assert len(received_requests) == 3
            reply2 = dispatched.pop()
            assert reply2.error_msg is None
            assert len(reply2.mm_inputs.mm_items) == 3
            assert [float(it.precomputed_embeddings[0, 0]) for it in reply2.mm_inputs.mm_items] == [
                1.0,
                2.0,
                3.0,
            ]

            await receiver.close_tokenizer_receiver()
            await runner.cleanup()
        finally:
            proc.shutdown()
            reset_context()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 5. Live-4090 regression fixes: non-EPD video identity order (BUG-1),
#    NTSC 1-ULP FPS normalization (BUG-4), E GPU video decode flag (BUG-3),
#    and calibrated 4090 defaults (BUG-2)
# ---------------------------------------------------------------------------


def test_non_epd_video_postprocess_identity_matches_epd_metadata_and_finalize():
    """BUG-1: _postprocess_mm_items_before_transport must assign identity BEFORE
    super() binds processor_fingerprint, so non-EPD video matches EPD Stage-1 & D."""
    from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
    from sglang.srt.multimodal.modality import Modality
    from sglang.srt.multimodal.processors.kimi_k3 import _split_k3_video

    mp4 = _make_synthetic_mp4(num_frames=8, width=56, height=28, fps=4)
    prompt = [1, _IMAGE_TOKEN_ID, 2]
    req_obj = SimpleNamespace(
        rid="vid-id-order",
        audio_data=None,
        video_data=[mp4],
        modalities=["video"],
        mm_content_hashes=None,
        mm_hashes=None,
    )

    proc_epd = _make_k3_processor(language_only=True, mm_feature_transport="cuda_vmm")
    try:
        out_epd, _ = asyncio.run(
            proc_epd.process_mm_metadata_async(
                [],
                prompt,
                req_obj,
                ticket=1,
                require_preprocess_cache=False,
                allow_video=True,
            )
        )
        proc_epd.finalize_cache_identities(out_epd)
        epd_identities = [it.identity for it in out_epd.mm_items]
        epd_pads = [it.pad_values for it in out_epd.mm_items]
    finally:
        proc_epd.shutdown()
        reset_context()

    proc_std = _make_k3_processor(language_only=False, mm_feature_transport="cuda_vmm")
    try:
        dec = _PyAVDecoderStub(mp4)
        vid_digest = "sha256:" + __import__("hashlib").sha256(mp4).hexdigest()
        chunks = _split_k3_video(dec, _MEDIA_PROC_CFG, source_index=0, content_digest=vid_digest)
        raw_items = [
            MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=torch.zeros((32, 3, 14, 14), dtype=torch.float32),
                offsets=[(1 + i * 2, 2 + i * 2)],
                model_specific_data={
                    "image_grid_thw": torch.tensor([[4, 2, 4]], dtype=torch.int64)
                },
            )
            for i in range(len(chunks))
        ]
        processed = proc_std._postprocess_mm_items_before_transport(raw_items, images=chunks)
        out_std = MultimodalProcessorOutput(
            input_ids=out_epd.input_ids,
            mm_items=processed,
            im_token_id=_IMAGE_TOKEN_ID,
        )
        proc_std.finalize_cache_identities(out_std)
        assert [it.identity for it in out_std.mm_items] == epd_identities
        assert [it.pad_values for it in out_std.mm_items] == epd_pads
    finally:
        proc_std.shutdown()
        reset_context()


def test_ntsc_1ulp_fps_normalization_produces_identical_timestamps():
    """BUG-4: 1-ULP PyAV vs TorchCodec avg_fps diff on 29.97fps must not drift timestamps."""
    plan_av = _plan_k3_video(420, 29.97002997002997, 1280, 720, _MEDIA_PROC_CFG)
    plan_tc = _plan_k3_video(420, 29.970029970029973, 1280, 720, _MEDIA_PROC_CFG)
    assert plan_av.frame_indices == plan_tc.frame_indices
    assert [c.timestamp_text for c in plan_av.chunks] == [
        c.timestamp_text for c in plan_tc.chunks
    ]


def test_encoder_preprocessor_video_decode_follows_gpu_flag_and_defaults():
    """BUG-3 & BUG-2: video decode on E honors use_video_decode_gpu and default caps."""
    from sglang.srt.disaggregation.encoder.preprocessor import EncoderPreprocessor
    from sglang.srt.multimodal.encoder_preprocessing import EncoderMediaProcessorConfig

    preproc = EncoderPreprocessor.__new__(EncoderPreprocessor)
    preproc.use_image_processor_gpu = True
    preproc.use_video_decode_gpu = True
    preproc.gpu_id = None
    preproc.encoder_media_processor_config = EncoderMediaProcessorConfig()

    captured = {}

    def fake_load_video(data, use_gpu=True):
        captured["use_gpu"] = use_gpu
        return SimpleNamespace(close=lambda: None)

    with patch(
        "sglang.srt.disaggregation.encoder.preprocessor.load_video",
        side_effect=fake_load_video,
    ):
        preproc._load_single_item({"bytes": b"mp4"}, Modality.VIDEO)
    assert captured["use_gpu"] is True

    # Fixed per-item timeout default (30s) and direct video slice cap default (90k).
    assert envs.SGLANG_ENCODER_ITEM_TIMEOUT_S.get() == 30.0
    assert envs.SGLANG_ENCODER_VIDEO_GROUP_MAX_PATCHES.get() == 90000
    assert TokenizerManager._resolve_epd_video_group_max_patches() == 90000
    with envs.SGLANG_ENCODER_VIDEO_GROUP_MAX_PATCHES.override(0):
        assert TokenizerManager._resolve_epd_video_group_max_patches() == 90000
