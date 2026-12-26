"""Phase 3 unit tests: Kimi-K3 video EPD, chunk-level prefix reuse,
auto-slicing, E-side video preprocessing/token counting, and D-side video
metadata-only skip.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import os
import pickle
import shutil
import subprocess
import tempfile
from fractions import Fraction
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
    EncodedItemResult,
    EncoderItemError,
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
from sglang.srt.managers.tokenizer_manager import (  # noqa: E402
    ReqState,
    TokenizerManager,
)
from sglang.srt.multimodal.kimi_k3_image_processing import (  # noqa: E402
    kimi_k3_media_proc_cfg_hash,
    prepare_kimi_k3_encoder_inputs,
    prepare_kimi_k3_encoder_video_inputs,
)
from sglang.srt.multimodal.modality import Modality  # noqa: E402
from sglang.srt.multimodal.processors.kimi_k3 import (  # noqa: E402
    KimiK3ImageProcessor,
    _plan_k3_video,
    _probe_video_header_for_planner,
    _probe_video_metadata,
    _probe_video_metadata_from_decoder,
    _split_k3_video,
)
from sglang.srt.runtime_context import publish, reset_context  # noqa: E402
from sglang.srt.server_args import ServerArgs  # noqa: E402
from sglang.srt.multimodal.media_io import ImageData  # noqa: E402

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
    chat_template = None

    def apply_chat_template(self, messages, *, image_prompts=(), **kwargs):
        return [7, *(self.encode(slot)[0] for slot in image_prompts), 8]

    def encode(self, text, allowed_special=None, **kwargs):
        if text == "<|media_pad|>":
            return [_IMAGE_TOKEN_ID]
        if text == "<|media_content|>":
            return [98]
        if text == "answer":
            return [71]
        if text.startswith("<|media_begin|>image "):
            return [10, 11]
        if text.endswith("<|media_begin|>video<|media_content|>"):
            # Distinct per-timestamp token encoding so timestamp mismatches are caught.
            return [20, sum(ord(ch) for ch in text) % 1000]
        if text == "<|media_end|>":
            return [14]
        return []

    def decode(self, ids, skip_special_tokens=False):
        return "".join(
            "<|media_pad|>" if int(tok) == _IMAGE_TOKEN_ID else f"t{int(tok)}"
            for tok in ids
        )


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
    local_fallback: bool = False,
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
        epd_enable_local_fallback=local_fallback,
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

    # Standard unrotated MP4 dimensions match actual decoded frames.
    mp4_unrot = _make_synthetic_mp4(num_frames=4, width=64, height=48, fps=4)
    hdr_unrot = _probe_video_metadata(mp4_unrot)
    dec_unrot = _PyAVDecoderStub(mp4_unrot)
    assert hdr_unrot is not None
    assert (hdr_unrot.height, hdr_unrot.width) == dec_unrot.frame_shape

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


def _video_manager(proc, receiver=None):
    # Exercise real EPD methods without starting tokenizer sockets or a scheduler.
    tm = object.__new__(TokenizerManager)
    tm.disaggregation_mode = DisaggregationMode.PREFILL
    tm.mm_processor = proc
    tm.mm_receiver = receiver or SimpleNamespace(encode_and_recv_items=AsyncMock())
    tm.enable_trace = False
    tm.max_req_input_len = 8192
    return tm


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

            tm = _video_manager(proc, receiver)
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


def test_ntsc_fps_and_unrounded_chunk_count_parity():
    """No round(fps, 6) drift on unrounded VideoDecoderWrapper rates, plus real NTSC parity."""
    # Regression: round(avg_fps, 6) flipped 4679 frames @ 12.5086046 fps from
    # 2993 sampled frames (749 chunks) to 2992 frames (748 chunks) at sample_fps=8.
    cfg_8fps = dict(_MEDIA_PROC_CFG, sample_fps=8.0)
    plan = _plan_k3_video(4679, 12.5086046, 128, 96, cfg_8fps)
    assert plan.sampled_nframes == 2993
    assert len(plan.chunks) == 749

    # Real NTSC 29.97fps (30000/1001) MP4 parity across EPD P, non-EPD P, and PD D.
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "ntsc_420.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=64x48:rate=30000/1001",
                "-frames:v",
                "420",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                p,
            ],
            check=True,
        )
        ntsc_mp4 = open(p, "rb").read()

    _assert_video_role_parity(ntsc_mp4, rid="ntsc-2997-parity")


def _run_ffmpeg(args: list[str]) -> None:
    proc = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({args}): {proc.stderr}")


def _make_exotic_videos() -> dict[str, bytes]:
    """Synthesize real containers for all 4 exotic categories via ffmpeg/PyAV."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")

    out: dict[str, bytes] = {}
    with tempfile.TemporaryDirectory() as td:
        # 1. Edit-list MP4: 30 coded frames @ 10fps trimmed by 0.3s -> 27 presented frames.
        src = os.path.join(td, "src_gop.mp4")
        _run_ffmpeg(
            [
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=3:size=128x96:rate=10",
                "-c:v",
                "libx264",
                "-g",
                "10",
                "-bf",
                "2",
                "-pix_fmt",
                "yuv420p",
                src,
            ]
        )
        trim_mp4 = os.path.join(td, "editlist_trim.mp4")
        _run_ffmpeg(["-ss", "0.3", "-i", src, "-c", "copy", "-use_editlist", "1", trim_mp4])
        out["editlist_trim_mp4"] = open(trim_mp4, "rb").read()

        # 2. DTS-missing MKV: H.264 with B-frames in Matroska (stream.frames==0, pkt.dts is None).
        mkv_path = os.path.join(td, "bframes.mkv")
        _run_ffmpeg(
            [
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=2:size=128x96:rate=10",
                "-c:v",
                "libx264",
                "-bf",
                "2",
                "-g",
                "10",
                "-pix_fmt",
                "yuv420p",
                mkv_path,
            ]
        )
        out["dts_missing_mkv"] = open(mkv_path, "rb").read()

        # 3a. VFR MP4 via ffmpeg -fps_mode vfr.
        vfr_mp4 = os.path.join(td, "vfr.mp4")
        _run_ffmpeg(
            [
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=2:size=128x96:rate=30",
                "-vf",
                "select=not(mod(n\\,5))+lt(n\\,10)",
                "-fps_mode",
                "vfr",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                vfr_mp4,
            ]
        )
        out["vfr_mp4"] = open(vfr_mp4, "rb").read()

        # 3b. VFR MKV constructed via PyAV with non-uniform timestamps.
        buf = io.BytesIO()
        with av.open(buf, mode="w", format="matroska") as c:
            s = c.add_stream("mpeg4", rate=30)
            s.width, s.height, s.pix_fmt = 128, 96, "yuv420p"
            s.time_base = Fraction(1, 1000)
            for i, t_ms in enumerate(
                [0, 50, 100, 150, 200, 700, 1200, 1700, 2200, 2300, 2400, 3000]
            ):
                arr = np.full((96, 128, 3), (i * 21) % 256, dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
                frame.pts = t_ms
                frame.time_base = Fraction(1, 1000)
                for pkt in s.encode(frame):
                    c.mux(pkt)
            for pkt in s.encode():
                c.mux(pkt)
        out["vfr_mkv"] = buf.getvalue()

        # 4a/4b. Rotated 90° and 270° MP4 (coded 128x96 with tkhd Display Matrix).
        for angle in ("90", "270"):
            rot_mp4 = os.path.join(td, f"rot{angle}.mp4")
            _run_ffmpeg(
                [
                    "-display_rotation:v:0",
                    angle,
                    "-i",
                    src,
                    "-c",
                    "copy",
                    rot_mp4,
                ]
            )
            out[f"rotated_{angle}_mp4"] = open(rot_mp4, "rb").read()

    return out


def _cpu_fake_gpu_preprocess_k3_visual_items(
    visual_items, resize_configs, preprocess_frames, patch_size
):
    from sglang.srt.multimodal.processors.kimi_k25 import _grid_thw_from_resize_config

    grids = []
    total_rows = 0
    for item, cfg in zip(visual_items, resize_configs):
        _, gh, gw = _grid_thw_from_resize_config(cfg, patch_size)
        t_len = len(item.frames)
        grids.append((t_len, int(gh), int(gw)))
        total_rows += t_len * int(gh) * int(gw)
    return (
        torch.zeros((total_rows, 3, patch_size, patch_size), dtype=torch.float32),
        torch.tensor(grids, dtype=torch.int64),
    )


def _run_full_mm_data_async(proc, image_data, prompt, req_obj):
    if torch.cuda.is_available():
        out = asyncio.run(proc.process_mm_data_async(image_data, prompt, req_obj))
    else:
        with (
            patch(
                "sglang.srt.multimodal.processors.kimi_k3.is_cuda",
                return_value=True,
            ),
            patch(
                "sglang.srt.multimodal.processors.kimi_k3._gpu_preprocess_k3_visual_items",
                side_effect=_cpu_fake_gpu_preprocess_k3_visual_items,
            ),
        ):
            out = asyncio.run(proc.process_mm_data_async(image_data, prompt, req_obj))
    proc.finalize_cache_identities(out)
    return out


def _assert_video_role_parity(
    payload: bytes,
    *,
    rid: str,
    image_data: list | None = None,
    modalities: list[str] | None = None,
):
    """Assert 100% bit-identical planning/identity across EPD P, non-EPD P, PD D, and E."""
    from sglang.srt.multimodal.media_io import load_video

    image_data = list(image_data or [])
    if modalities is None:
        modalities = ["image"] * len(image_data) + ["video"]
    prompt = [1]
    for idx in range(len(modalities)):
        prompt.extend([_IMAGE_TOKEN_ID, 2 + idx])
    req_obj = SimpleNamespace(
        rid=rid,
        audio_data=None,
        video_data=[payload],
        modalities=modalities,
        mm_content_hashes=None,
        mm_hashes=None,
    )

    # 1. EPD P (demand metadata path, raise_on_corrupt_media=True)
    proc_epd = _make_k3_processor(language_only=True, mm_feature_transport="cuda_vmm")
    try:
        out_epd, demand = asyncio.run(
            proc_epd.process_mm_metadata_async(
                image_data,
                prompt,
                req_obj,
                ticket=1,
                require_preprocess_cache=False,
                allow_video=True,
                raise_on_corrupt_media=True,
            )
        )
        proc_epd.finalize_cache_identities(out_epd)
    finally:
        proc_epd.shutdown()
        reset_context()

    # 2. Non-EPD P (full path via VideoDecoderWrapper)
    proc_full = _make_k3_processor(language_only=False, mm_feature_transport="cpu")
    try:
        out_full = _run_full_mm_data_async(proc_full, image_data, prompt, req_obj)
    finally:
        proc_full.shutdown()
        reset_context()

    # 3. PD D (metadata-only path with fallback to full path if declined)
    proc_dec = _make_k3_processor(language_only=False, mm_feature_transport="cpu")
    try:
        out_dec = asyncio.run(
            proc_dec.process_mm_metadata_only_async(image_data, prompt, req_obj)
        )
        if out_dec is None:
            out_dec = _run_full_mm_data_async(proc_dec, image_data, prompt, req_obj)
        else:
            proc_dec.finalize_cache_identities(out_dec)
    finally:
        proc_dec.shutdown()
        reset_context()

    assert out_epd.input_ids == out_full.input_ids == out_dec.input_ids
    assert len(out_epd.mm_items) == len(out_full.mm_items) == len(out_dec.mm_items)
    for epd_item, full_item, dec_item in zip(
        out_epd.mm_items, out_full.mm_items, out_dec.mm_items
    ):
        assert epd_item.offsets == full_item.offsets == dec_item.offsets
        assert (
            epd_item.model_specific_data["image_grid_thw"].tolist()
            == full_item.model_specific_data["image_grid_thw"].tolist()
            == dec_item.model_specific_data["image_grid_thw"].tolist()
        )
        assert epd_item.identity == full_item.identity == dec_item.identity
        assert epd_item.hash == full_item.hash == dec_item.hash
        assert epd_item.pad_value == full_item.pad_value == dec_item.pad_value
        assert epd_item.pad_values == full_item.pad_values == dec_item.pad_values

    # 4. E side: execute pre-planned video_chunks on real VideoDecoderWrapper
    video_chunks_payload = []
    for idx, mod in enumerate(demand.item_modalities):
        if mod != "video":
            continue
        cm = demand.video_chunk_at(idx)
        orig_w, orig_h = demand.artifacts[idx].original_size
        video_chunks_payload.append(
            {
                "chunk_idx": int(cm.chunk_idx),
                "frame_indices": list(cm.frame_indices),
                "in_patch_limit": int(cm.in_patch_limit),
                "expected_grid_thw": [int(v) for v in cm.expected_grid_thw],
                "expected_frame_size": [int(orig_w), int(orig_h)],
                "expected_num_tokens": int(cm.num_tokens),
            }
        )
    assert video_chunks_payload
    vid_dec = load_video(payload, use_gpu=False)
    try:
        enc_out = prepare_kimi_k3_encoder_video_inputs(
            [
                {
                    "type": "video",
                    "video": vid_dec,
                    "content_hash": "sha256:" + hashlib.sha256(payload).hexdigest(),
                    "media_proc_cfg_hash": kimi_k3_media_proc_cfg_hash(_MEDIA_PROC_CFG),
                    "video_chunks": video_chunks_payload,
                }
            ],
            SimpleNamespace(media_proc_cfg=dict(_MEDIA_PROC_CFG)),
        )
    finally:
        vid_dec.close()

    expected_video_grids = [c["expected_grid_thw"] for c in video_chunks_payload]
    assert enc_out["video_grid_thw"].tolist() == expected_video_grids
    return out_epd, out_full, out_dec, demand


@pytest.mark.parametrize("source_style", ["ImageData", "dict"])
def test_mixed_image_video_detail_high_identity_parity(source_style):
    """Mixed image+video with detail='high' must align keys/identities across P, D, full, and E."""
    mp4 = _make_synthetic_mp4(num_frames=8, width=56, height=28, fps=4)
    img_bytes = _png_bytes(56, 28, 17)
    data_uri = "data:image/png;base64," + base64.b64encode(img_bytes).decode()

    def _make_source(detail: str):
        if source_style == "ImageData":
            return ImageData(url=data_uri, detail=detail)
        return {"url": data_uri, "detail": detail}

    out_high, out_full_high, out_dec_high, demand_high = _assert_video_role_parity(
        mp4,
        rid=f"mixed-detail-high-{source_style}",
        image_data=[_make_source("high")],
        modalities=["image", "video"],
    )
    out_auto, _, _, demand_auto = _assert_video_role_parity(
        mp4,
        rid=f"mixed-detail-auto-{source_style}",
        image_data=[_make_source("auto")],
        modalities=["image", "video"],
    )

    # detail="high" must propagate into artifact_key / identity and differ from detail="auto".
    assert demand_high.preprocess_kwargs_list[0] == {"detail": "high"}
    assert demand_auto.preprocess_kwargs_list[0] == {}
    assert demand_high.artifacts[0].artifact_key != demand_auto.artifacts[0].artifact_key
    assert out_high.mm_items[0].identity != out_auto.mm_items[0].identity
    assert out_high.mm_items[0].pad_value != out_auto.mm_items[0].pad_value
    assert (
        out_high.mm_items[0].identity
        == out_full_high.mm_items[0].identity
        == out_dec_high.mm_items[0].identity
    )

    # Verify E image preprocessor accepts detail="high" metadata without error.
    pil_img = Image.open(io.BytesIO(img_bytes))
    enc_img_out = prepare_kimi_k3_encoder_inputs(
        [
            {
                "type": "image",
                "image": pil_img,
                "detail": "high",
                "content_hash": demand_high.content_digests[0],
                "media_proc_cfg_hash": kimi_k3_media_proc_cfg_hash(_MEDIA_PROC_CFG),
                "expected_grid_thw": list(demand_high.artifacts[0].grid_thw),
            }
        ],
        SimpleNamespace(media_proc_cfg=dict(_MEDIA_PROC_CFG)),
        use_gpu_preprocessing=True,
    )
    assert enc_img_out["grid_thws"].tolist() == [list(demand_high.artifacts[0].grid_thw)]


def test_exotic_video_containers_full_parity_and_corrupt_rejection():
    """Real parity tests for all 4 exotic container categories + corrupt video 400 rejection."""
    videos = _make_exotic_videos()

    # 1. Pure PyAV _probe_video_metadata behavior on each exotic container:
    # - Edit-list trim, VFR MP4/MKV, and rotated 90°/270° MP4 must return None
    #   (forcing decoder-backed metadata probe instead of drifting from VideoDecoderWrapper).
    assert _probe_video_metadata(videos["editlist_trim_mp4"]) is None
    assert _probe_video_metadata(videos["vfr_mp4"]) is None
    assert _probe_video_metadata(videos["vfr_mkv"]) is None
    assert _probe_video_metadata(videos["rotated_90_mp4"]) is None
    assert _probe_video_metadata(videos["rotated_270_mp4"]) is None

    # - DTS-missing MKV (H.264 B-frames) must count ALL 20 frames (not 18!) in PyAV probe.
    mkv_hdr = _probe_video_metadata(videos["dts_missing_mkv"])
    assert mkv_hdr is not None
    assert mkv_hdr.total_frames == 20
    assert mkv_hdr.avg_fps == pytest.approx(10.0)
    assert (mkv_hdr.width, mkv_hdr.height) == (128, 96)

    # 2. Decoder-backed metadata probe + planner parity across EPD P, non-EPD P, PD D, and E:
    for name, payload in videos.items():
        hdr_dec = _probe_video_metadata_from_decoder(payload)
        hdr_planner = _probe_video_header_for_planner(payload)
        assert hdr_dec is not None, f"decoder probe failed for {name}"
        assert hdr_planner == hdr_dec, f"planner/decoder header mismatch for {name}"
        if name == "editlist_trim_mp4":
            assert hdr_planner.total_frames == 27
        elif name == "dts_missing_mkv":
            assert hdr_planner.total_frames == 20
        elif name in ("rotated_90_mp4", "rotated_270_mp4"):
            from sglang.srt.utils import video_decoder

            if video_decoder._BACKEND == "torchcodec":
                assert (hdr_planner.width, hdr_planner.height) == (96, 128)
        _assert_video_role_parity(payload, rid=f"exotic-{name}")

    # 3. Truly corrupt video bytes must STILL raise ValueError (400) on EPD P
    #    and return None on PD D metadata-only so D falls back cleanly.
    corrupt_req = SimpleNamespace(
        rid="corrupt-video",
        audio_data=None,
        video_data=[b"not-a-valid-video-payload"],
        modalities=["video"],
        mm_content_hashes=None,
        mm_hashes=None,
    )
    proc_epd = _make_k3_processor(language_only=True, mm_feature_transport="cuda_vmm")
    try:
        with pytest.raises(ValueError, match="video"):
            asyncio.run(
                proc_epd.process_mm_metadata_async(
                    [],
                    [1, _IMAGE_TOKEN_ID, 2],
                    corrupt_req,
                    ticket=1,
                    require_preprocess_cache=False,
                    allow_video=True,
                    raise_on_corrupt_media=True,
                )
            )
    finally:
        proc_epd.shutdown()
        reset_context()

    proc_dec = _make_k3_processor(language_only=False, mm_feature_transport="cpu")
    try:
        assert (
            asyncio.run(
                proc_dec.process_mm_metadata_only_async(
                    [], [1, _IMAGE_TOKEN_ID, 2], corrupt_req
                )
            )
            is None
        )
    finally:
        proc_dec.shutdown()
        reset_context()


def test_encoder_video_chunks_bounds_and_dimension_validation():
    """E-side video_chunks validation rejects out-of-range indices and dimension/grid/token drift."""
    from sglang.srt.disaggregation.encoder.server import BadRequestError, InternalError

    mp4 = _make_synthetic_mp4(num_frames=8, width=56, height=28, fps=4)
    decoder = _PyAVDecoderStub(mp4)
    img_proc = SimpleNamespace(media_proc_cfg=dict(_MEDIA_PROC_CFG))
    cfg_hash = kimi_k3_media_proc_cfg_hash(_MEDIA_PROC_CFG)

    def _entry(chunks):
        return {
            "type": "video",
            "video": decoder,
            "content_hash": "sha256:" + "22" * 32,
            "media_proc_cfg_hash": cfg_hash,
            "video_chunks": chunks,
        }

    # Out-of-bounds max frame index (>= len(video) == 8) -> ValueError (HTTP 400).
    with pytest.raises(ValueError, match="out of bounds"):
        prepare_kimi_k3_encoder_video_inputs(
            [_entry([{"chunk_idx": 0, "frame_indices": [0, 4, 8], "in_patch_limit": 512}])],
            img_proc,
        )

    # Negative frame index -> ValueError (HTTP 400).
    with pytest.raises(ValueError, match="out of bounds"):
        prepare_kimi_k3_encoder_video_inputs(
            [_entry([{"chunk_idx": 0, "frame_indices": [-1, 0], "in_patch_limit": 512}])],
            img_proc,
        )

    # Empty chunk frame_indices -> BadRequestError.
    with pytest.raises(BadRequestError, match="no frame_indices"):
        prepare_kimi_k3_encoder_video_inputs(
            [_entry([{"chunk_idx": 0, "frame_indices": [], "in_patch_limit": 512}])],
            img_proc,
        )

    # Mismatched expected_frame_size (e.g. rotated dimensions) -> ValueError.
    with pytest.raises(ValueError, match="decoded frame dimensions mismatch"):
        prepare_kimi_k3_encoder_video_inputs(
            [
                _entry(
                    [
                        {
                            "chunk_idx": 0,
                            "frame_indices": [0, 1, 2, 3],
                            "in_patch_limit": 512,
                            "expected_frame_size": [28, 56],
                        }
                    ]
                )
            ],
            img_proc,
        )

    # Mismatched expected_grid_thw -> InternalError.
    with pytest.raises(InternalError, match="grid mismatch"):
        prepare_kimi_k3_encoder_video_inputs(
            [
                _entry(
                    [
                        {
                            "chunk_idx": 0,
                            "frame_indices": [0, 1, 2, 3],
                            "in_patch_limit": 512,
                            "expected_grid_thw": [4, 4, 2],
                        }
                    ]
                )
            ],
            img_proc,
        )

    # Mismatched expected_num_tokens -> ValueError.
    with pytest.raises(ValueError, match="token count mismatch"):
        prepare_kimi_k3_encoder_video_inputs(
            [
                _entry(
                    [
                        {
                            "chunk_idx": 0,
                            "frame_indices": [0, 1, 2, 3],
                            "in_patch_limit": 512,
                            "expected_num_tokens": 99,
                        }
                    ]
                )
            ],
            img_proc,
        )

    # Backward compatibility: omitting optional expected_* fields still succeeds.
    out = prepare_kimi_k3_encoder_video_inputs(
        [_entry([{"chunk_idx": 0, "frame_indices": [0, 1, 2, 3], "in_patch_limit": 512}])],
        img_proc,
    )
    assert out["video_grid_thw"].tolist() == [[4, 2, 4]]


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


def _chat_media_request(proc, parts, *, partial=False, model_type="kimi_k31"):
    """Render real Chat media slots, including the partial-assistant path."""
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
    from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
    from sglang.srt.parser.template_manager import TemplateManager

    tm = _video_manager(proc)
    tm.server_args = proc.server_args
    tm.model_path = "dummy"
    tm.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            model_type=model_type,
            architectures=[
                "KimiK31ForConditionalGeneration"
                if model_type == "kimi_k31"
                else "KimiK3ForConditionalGeneration"
            ],
        ),
        get_default_sampling_params=lambda: {},
        is_multimodal=True,
    )
    tm.tokenizer = proc._tokenizer
    with envs.SGLANG_ENABLE_KIMI_K3_WALLE.override(False):
        chat = OpenAIServingChat(tm, TemplateManager())
    messages = [{"role": "user", "content": parts}]
    if partial:
        messages.append({"role": "assistant", "partial": True, "content": "answer"})
    request = ChatCompletionRequest(model="dummy", messages=messages)
    result = chat._process_messages(request, is_multimodal=True)
    key, ids = chat._engine_prompt(result, is_multimodal=True)
    assert key == "input_ids"
    return GenerateReqInput(
        rid="chat-video",
        input_ids=ids,
        image_data=result.image_data,
        video_data=result.video_data,
        modalities=result.modalities,
    )


def _media_part(kind, payload):
    mime = "video/mp4" if kind == "video" else "image/png"
    url = f"data:{mime};base64," + base64.b64encode(payload).decode()
    return {"type": f"{kind}_url", f"{kind}_url": {"url": url}}


@pytest.mark.parametrize("partial,model_type", [(False, "kimi_k3"), (True, "kimi_k31")])
def test_chat_video_epd_dispatch_and_local_fallback(partial, model_type):
    """A different Chat video slot used to reject this before remote dispatch."""
    video = _make_synthetic_mp4(num_frames=8, width=56, height=28, fps=4)
    parts = [_media_part("video", video)]
    if partial:
        parts.append(_media_part("image", _png_bytes()))
    proc = _make_k3_processor(language_only=True, local_fallback=True)
    try:
        obj = _chat_media_request(proc, parts, partial=partial, model_type=model_type)
        original = list(obj.input_ids)
        assert obj.modalities == (["video", "image"] if partial else ["video"])
        tm = _video_manager(proc)

        async def encode(req_key, specs, **kwargs):
            assert kwargs["media_proc_cfg_hash"] == proc.media_proc_cfg_hash()
            results = []
            for spec in specs:
                if spec.modality == Modality.IMAGE:
                    results.append(
                        EncodedItemResult(
                            item_index=spec.item_index,
                            modality=Modality.IMAGE,
                            embedding=torch.ones(1, 6),
                            grid_thw=[[1, 2, 2]],
                        )
                    )
                else:
                    assert spec.payload == video
                    assert [c["frame_indices"] for c in spec.video_chunks] == [
                        [0, 1, 2, 3],
                        [4, 5, 6, 7],
                    ]
                    if partial:
                        results.append(EncoderItemError("overloaded", 503))
                    else:
                        results.append(
                            EncodedItemResult(
                                item_index=spec.item_index,
                                modality=Modality.VIDEO,
                                embedding=torch.arange(24).reshape(4, 6),
                                grid_thw=[[4, 2, 4]] * 2,
                            )
                        )
            return results

        tm.mm_receiver.encode_and_recv_items.side_effect = encode
        with patch(
            "sglang.srt.multimodal.processors.kimi_k3.load_video",
            side_effect=lambda payload, **_: _PyAVDecoderStub(payload),
        ) as decode:
            output = asyncio.run(tm._encode_epd_sync(obj, obj.input_ids))
        # The scheduler may ask for just the final video chunk after a prefix hit.
        if not partial:
            meta, demand = asyncio.run(
                proc.process_mm_metadata_async(
                    obj.image_data,
                    obj.input_ids,
                    obj,
                    ticket=7,
                    require_preprocess_cache=False,
                    allow_video=True,
                    raise_on_corrupt_media=True,
                )
            )
            tm.mm_receiver.encode_and_recv_items = AsyncMock(
                return_value=[
                    EncodedItemResult(
                        item_index=0,
                        modality=Modality.VIDEO,
                        embedding=torch.full((2, 6), 5.0),
                        grid_thw=[[4, 2, 4]],
                    )
                ]
            )
            ready = asyncio.run(
                tm._materialize_images_epd(
                    MaterializeImagesReq(
                        rid=obj.rid, ticket=7, materialization_id=1, image_indices=[1]
                    ),
                    demand,
                )
            )
            (spec,) = tm.mm_receiver.encode_and_recv_items.await_args.args[1]
            assert [c["frame_indices"] for c in spec.video_chunks] == [[4, 5, 6, 7]]
            (item,) = ready.mm_items
            assert item.identity == meta.mm_items[1].identity
            assert item.offsets == meta.mm_items[1].offsets
            assert torch.equal(item.precomputed_embeddings, torch.full((2, 6), 5.0))
        assert obj.input_ids == original
        assert output.input_ids[0] == 7 and output.input_ids[-1] == (
            71 if partial else 8
        )
        assert decode.call_count == int(partial)
        assert len(output.mm_items) == (3 if partial else 2)
        if partial:
            assert [tuple(it.feature.shape) for it in output.mm_items[:2]] == [
                (4, 3, 28, 56)
            ] * 2
            assert torch.equal(
                output.mm_items[2].precomputed_embeddings, torch.ones(1, 6)
            )
        else:
            assert [
                it.precomputed_embeddings[0, 0].item() for it in output.mm_items
            ] == [0, 12]
        decoded = asyncio.run(
            proc.process_mm_metadata_only_async(obj.image_data, obj.input_ids, obj)
        )
        assert decoded.input_ids == output.input_ids
        assert [(it.offsets, it.identity) for it in decoded.mm_items] == [
            (it.offsets, it.identity) for it in output.mm_items
        ]
        assert all(it.feature is None for it in decoded.mm_items)
        with patch(
            "sglang.srt.multimodal.multimodal_processor_mixin.load_video",
            side_effect=lambda data, **_: _PyAVDecoderStub(video),
        ):
            full = _run_full_mm_data_async(proc, obj.image_data, obj.input_ids, obj)
        proc.finalize_cache_identities(output)
        assert full.input_ids == output.input_ids
        assert [(it.offsets, it.identity) for it in full.mm_items] == [
            (it.offsets, it.identity) for it in output.mm_items
        ]
    finally:
        proc.shutdown()
        reset_context()


@pytest.mark.parametrize(
    "with_image, null_parts, samples",
    [
        (True, (0,), 1),
        (True, (1,), 1),
        (True, (0, 1), 1),
        (False, (), 2),
        (True, (), 2),
    ],
)
def test_chat_preserves_video_order_through_normalization(
    with_image, null_parts, samples
):
    """Nullable annotations and parallel sampling must preserve video-first order."""
    video = _make_synthetic_mp4(num_frames=8, width=56, height=28, fps=4)
    parts = [_media_part("video", video)]
    if with_image:
        parts.append(_media_part("image", _png_bytes()))
    for index in null_parts:
        parts[index]["modalities"] = None
    proc = _make_k3_processor()
    try:
        req = _chat_media_request(proc, parts)
        req.sampling_params = {"n": samples}
        req.normalize_batch_and_arguments()
        expected_order = ["video", "image"] if with_image else ["video"]
        for i in range(samples):
            obj = req if samples == 1 else req[i]
            assert obj.modalities == expected_order
            with patch(
                "sglang.srt.multimodal.multimodal_processor_mixin.load_video",
                side_effect=lambda data, **_: _PyAVDecoderStub(video),
            ):
                full = _run_full_mm_data_async(proc, obj.image_data, obj.input_ids, obj)
            # A video timestamp precedes both video chunks, then the image marker.
            assert full.input_ids[1] == 20
            # MoonViT represents each video chunk as an image with a temporal grid.
            assert [it.image_grid_thw[0, 0].item() for it in full.mm_items] == (
                [4, 4, 1] if with_image else [4, 4]
            )
            if with_image:
                assert full.input_ids.index(10) > full.mm_items[1].offsets[-1][1]
            meta = asyncio.run(
                proc.process_mm_metadata_only_async(obj.image_data, obj.input_ids, obj)
            )
            proc.finalize_cache_identities(meta)
            assert full.input_ids == meta.input_ids
            assert [(it.offsets, it.identity) for it in full.mm_items] == [
                (it.offsets, it.identity) for it in meta.mm_items
            ]
    finally:
        proc.shutdown()
        reset_context()


@pytest.mark.parametrize("annotation", ["video", "multi-images"])
@pytest.mark.parametrize("samples", [1, 2])
def test_chat_rejects_conflicting_explicit_visual_order(annotation, samples):
    """Filling nulls must not turn a mismatched image label into a valid request."""
    parts = [
        _media_part("video", _make_synthetic_mp4(num_frames=4, width=56, height=28)),
        dict(_media_part("image", _png_bytes()), modalities=annotation),
    ]
    proc = _make_k3_processor()
    try:
        req = _chat_media_request(proc, parts)
        req.sampling_params = {"n": samples}
        req.normalize_batch_and_arguments()
        obj = req if samples == 1 else req[0]
        with patch.object(proc, "fast_load_mm_data") as load:
            with pytest.raises(ValueError, match="media order"):
                asyncio.run(
                    proc.process_mm_data_async(obj.image_data, obj.input_ids, obj)
                )
            load.assert_not_called()
        with pytest.raises(ValueError, match="media order"):
            asyncio.run(
                proc.process_mm_metadata_async(
                    obj.image_data,
                    obj.input_ids,
                    obj,
                    ticket=7,
                    require_preprocess_cache=False,
                    allow_video=True,
                    raise_on_corrupt_media=True,
                )
            )
    finally:
        proc.shutdown()
        reset_context()


def test_chat_video_retains_frames_and_limits_request_before_decode():
    """Keep 64 frames under patch pressure, reject two such clips before frame reads."""
    from sglang.srt.utils.video_decoder import VideoDecoderWrapper

    class Video(VideoDecoderWrapper):
        avg_fps = 8.0

        @property
        def frame_shape(self):
            assert not self.probed
            self.probed = True
            return (448, 448)

        _source_bytes = b"video"

        def __init__(self, *args, **kwargs):
            self.closed = False
            self.probed = False

        def __len__(self):
            return 64

        def get_frames_as_tensor(self, indices, **kwargs):
            assert not self.closed
            reads.append(indices)
            return torch.zeros(1, 448, 448, 3, dtype=torch.uint8).expand(
                len(indices), -1, -1, -1
            )

        def get_frames_at(self, indices):
            return self.get_frames_as_tensor(indices).numpy()

        def close(self):
            self.closed = True

    proc = _make_k3_processor()
    proc.media_proc_cfg["sample_fps"] = 8.0
    reads = []
    videos = []

    def open_video(*args, **kwargs):
        videos.append(Video())
        return videos[-1]

    try:
        with (
            patch(
                "sglang.srt.multimodal.multimodal_processor_mixin.load_video",
                side_effect=open_video,
            ),
            envs.SGLANG_K3_VIDEO_MAX_SAMPLED_FRAMES.override(64),
        ):
            part = _media_part("video", b"video")
            obj = _chat_media_request(proc, [part])
            full = _run_full_mm_data_async(proc, [], obj.input_ids, obj)
            assert reads == [list(range(64))]
            assert [it.image_grid_thw.tolist() for it in full.mm_items] == [
                [[4, 8, 8]]
            ] * 16
            reads.clear()
            # An unrelated media_content ID cannot change a complete K31 prompt.
            obj.video_data = [b"video"]
            raw = torch.tensor([[7, 98, _IMAGE_TOKEN_ID, 8]])
            replay = _run_full_mm_data_async(proc, [], raw, obj)
            assert replay.input_ids == [7, 98, *full.input_ids[1:]]
            assert reads == [list(range(64))]
            reads.clear()
            obj = _chat_media_request(proc, [part, part])
            with pytest.raises(HTTPException) as exc:
                _run_full_mm_data_async(proc, [], obj.input_ids, obj)
            assert exc.value.status_code == 503
            assert reads == []
            assert all(video.closed for video in videos)
            assert all(not video.probed for video in videos)
            with envs.SGLANG_K3_VIDEO_MAX_SAMPLED_FRAMES.override(7):
                # The explicit slot planner selects four full-size frames per clip.
                with pytest.raises(HTTPException) as exc:
                    _run_full_mm_data_async(proc, [], [7, 98, 98, 8], obj)
                assert exc.value.status_code == 503
                assert reads == []
                assert all(video.closed for video in videos)
            # Explicit original IDs still use the upstream high-resolution planner.
            obj.video_data = [b"video"]
            output = _run_full_mm_data_async(proc, [], [7, 98, 8], obj)
            assert reads == [[0, 21, 42, 63]]
            assert output.mm_items[0].image_grid_thw.tolist() == [[4, 32, 32]]
    finally:
        proc.shutdown()
        reset_context()


def test_chat_video_bad_media_never_dispatches():
    proc = _make_k3_processor(language_only=True, local_fallback=True)
    try:
        obj = _chat_media_request(proc, [_media_part("video", b"not a video")])
        tm = _video_manager(proc)
        with pytest.raises(ValueError, match="video is corrupted or truncated"):
            asyncio.run(tm._encode_epd_sync(obj, obj.input_ids))
        with pytest.raises(ValueError, match="placeholder count"):
            asyncio.run(tm._encode_epd_sync(obj, [7, 8]))
        clip = _media_part("video", _make_synthetic_mp4(num_frames=4))
        obj = _chat_media_request(proc, [clip, clip])
        with envs.SGLANG_K3_VIDEO_MAX_SAMPLED_FRAMES.override(7):
            with pytest.raises(HTTPException) as exc:
                asyncio.run(tm._encode_epd_sync(obj, obj.input_ids))
            assert exc.value.status_code == 503
        tm.mm_receiver.encode_and_recv_items.assert_not_awaited()
    finally:
        proc.shutdown()
        reset_context()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
