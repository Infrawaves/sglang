"""Phase 1 unit tests for Kimi-K3 EPD demand encoding and prefix cache reuse.

Covers:
1. Cross-role identity parity (EPD P ``language_only=True, cuda_vmm`` vs
   standard P ``cuda_vmm`` vs PD D ``cpu`` metadata-only) so prefix/HiCache/L3
   cache keys stay bit-for-bit identical.
2. Binary ``/encode_bin`` wire framing + malformed/truncated 400 validation +
   ``EncoderPreprocessor`` raw-bytes loading with ``discard_alpha_channel=False``.
3. Prefix hit skipping (full hit -> 0 calls to E; partial hit + boundary-cut
   image -> only uncovered/cut images dispatched to E; mixed batch embedding
   without ``NotImplementedError``).
4. End-to-end mock HTTP ``/encode_bin`` + real ZMQ PUSH/PULL roundtrip through
   ``MMReceiverHTTP.encode_and_recv_items`` -> ``TokenizerManager._materialize_images``
   -> ``Scheduler.handle_images_ready``, plus grid/token mismatch rejection,
   400 vs 503/504 error propagation, and stale-reply proxy release.
"""

from __future__ import annotations

import asyncio
import base64
import io
import pickle
import weakref
from array import array
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import aiohttp
import aiohttp.web
import numpy as np
import pytest
import torch
import zmq
import zmq.asyncio
from PIL import Image

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.encoder import http_server  # noqa: E402
from sglang.srt.disaggregation.encoder.preprocessor import (  # noqa: E402
    EncoderPreprocessor,
)
from sglang.srt.disaggregation.encoder.receiver import (  # noqa: E402
    EmbeddingData,
    EncodeItemSpec,
    EncoderItemError,
    MMReceiverHTTP,
)
from sglang.srt.disaggregation.encoder.runtime import (  # noqa: E402
    _push_embedding_to_prefill,
    validate_encode_request,
)
from sglang.srt.disaggregation.encoder.server import MMError  # noqa: E402
from sglang.srt.disaggregation.encoder.wire import (  # noqa: E402
    ENCODE_BIN_CONTENT_TYPE,
    pack_encode_bin,
    unpack_encode_bin,
)
from sglang.srt.disaggregation.mode import DisaggregationMode  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers.io_struct import (  # noqa: E402
    GenerateReqInput,
    ImagesReadyReq,
    MaterializeImagesReq,
)
from sglang.srt.managers.mm_schedule import _get_precomputed_embedding  # noqa: E402
from sglang.srt.managers.mm_utils import (  # noqa: E402
    MultiModalityDataPaddingPatternMultimodalTokens,
    embed_mm_inputs,
)
from sglang.srt.managers.req_types import (  # noqa: E402
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.managers.tokenizer_manager import (  # noqa: E402
    ReqState,
    TokenizerManager,
)
from sglang.srt.models.kimi_k3 import KimiK3ForConditionalGeneration  # noqa: E402
from sglang.srt.multimodal.encoder_preprocessing import (  # noqa: E402
    EncoderMediaProcessorConfig,
)
from sglang.srt.multimodal.modality import Modality  # noqa: E402
from sglang.srt.multimodal.processors.kimi_k3 import KimiK3ImageProcessor  # noqa: E402
from sglang.srt.runtime_context import publish, reset_context  # noqa: E402
from sglang.srt.server_args import ServerArgs  # noqa: E402
from sglang.srt.multimodal.media_io import ImageData  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_IMAGE_TOKEN_ID = 42


class _Tokenizer:
    def encode(self, text, allowed_special=None):
        if text.startswith("<|media_begin|>image "):
            return [10, 11]
        if text == "<|media_end|>":
            return [14]
        return []


class _HFProcessor:
    def __init__(self):
        self.tokenizer = _Tokenizer()
        self.image_processor = SimpleNamespace()
        self.media_processor = SimpleNamespace(
            media_proc_cfg={
                "patch_size": 14,
                "merge_kernel_size": 2,
                "in_patch_limit": 16384,
                "patch_limit_on_one_side": 256,
                "fixed_output_tokens": None,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "transparent_bg_config": None,
            }
        )


def _png_bytes(width: int, height: int, seed: int, *, rgba: bool = False) -> bytes:
    rng = np.random.default_rng(seed)
    channels = 4 if rgba else 3
    pixels = rng.integers(0, 256, (height, width, channels), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(pixels, mode="RGBA" if rgba else "RGB").save(buf, format="PNG")
    return buf.getvalue()


def _image_data(payload: bytes) -> ImageData:
    return ImageData(url="data:image/png;base64," + base64.b64encode(payload).decode())


def _request():
    return SimpleNamespace(
        audio_data=None, video_data=None, mm_content_hashes=None, mm_hashes=None
    )


def _make_k3_processor(
    *,
    language_only: bool = False,
    mm_feature_transport: str = "cpu",
    mm_preprocess_cache_size_mb: int = 16,
    skip_vision_modules: bool = False,
) -> KimiK3ImageProcessor:
    hf_dict = {
        "model_type": "kimi_k3",
        "architectures": ["KimiK3ForConditionalGeneration"],
        "language_only": language_only,
        "skip_vision_modules": skip_vision_modules,
    }
    hf_config = SimpleNamespace(
        media_placeholder_token_id=_IMAGE_TOKEN_ID,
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


# ---------------------------------------------------------------------------
# 1. Cross-role identity parity (EPD P vs non-EPD P vs D)
# ---------------------------------------------------------------------------


def test_cross_role_identity_parity_epd_p_vs_standard_p_vs_decode():
    """EPD P (language_only, cuda_vmm, cache=0), standard P (cuda_vmm), and
    PD D (cpu, metadata-only) must produce identical identities and pad values."""
    payloads = [_png_bytes(28, 28, 1), _png_bytes(84, 56, 2)]
    prompt = [1, _IMAGE_TOKEN_ID, 2, _IMAGE_TOKEN_ID, 3]

    def _run_role(role_kwargs, mode: str):
        proc = _make_k3_processor(**role_kwargs)
        try:
            with patch(
                "sglang.srt.multimodal.processors.kimi_k3.is_cuda", return_value=True
            ):
                if mode == "epd_p":
                    out, demand = asyncio.run(
                        proc.process_mm_metadata_async(
                            [_image_data(p) for p in payloads],
                            prompt,
                            _request(),
                            ticket=1,
                            require_preprocess_cache=False,
                        )
                    )
                    proc.finalize_cache_identities(out)
                    # Stage-2 precomputed output must also preserve identical identities.
                    embeddings = [
                        torch.randn(art.resize_config.num_tokens, 8)
                        for art in demand.artifacts
                    ]
                    grids = [art.grid_thw for art in demand.artifacts]
                    stage2 = proc.build_precomputed_demand_output(
                        demand, [0, 1], embeddings, grids
                    )
                    proc.finalize_cache_identities(stage2)
                    return proc.processor_fingerprint, out, stage2
                elif mode == "standard_p":
                    out, _ = asyncio.run(
                        proc.process_mm_metadata_async(
                            [_image_data(p) for p in payloads],
                            prompt,
                            _request(),
                            ticket=2,
                        )
                    )
                    proc.finalize_cache_identities(out)
                    return proc.processor_fingerprint, out, None
                else:
                    out = asyncio.run(
                        proc.process_mm_metadata_only_async(
                            [_image_data(p) for p in payloads],
                            prompt,
                            _request(),
                        )
                    )
                    proc.finalize_cache_identities(out)
                    return proc.processor_fingerprint, out, None
        finally:
            proc.shutdown()
            reset_context()

    fp_epd, out_epd, stage2_epd = _run_role(
        dict(
            language_only=True,
            mm_feature_transport="cuda_vmm",
            mm_preprocess_cache_size_mb=0,
            skip_vision_modules=True,
        ),
        "epd_p",
    )
    fp_std, out_std, _ = _run_role(
        dict(
            language_only=False,
            mm_feature_transport="cuda_vmm",
            mm_preprocess_cache_size_mb=16,
            skip_vision_modules=False,
        ),
        "standard_p",
    )
    fp_dec, out_dec, _ = _run_role(
        dict(
            language_only=False,
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
            skip_vision_modules=False,
        ),
        "decode",
    )

    assert fp_epd == fp_std == fp_dec
    assert out_epd.input_ids == out_std.input_ids == out_dec.input_ids
    for i in range(len(payloads)):
        epd_item = out_epd.mm_items[i]
        s2_item = stage2_epd.mm_items[i]
        std_item = out_std.mm_items[i]
        dec_item = out_dec.mm_items[i]
        assert epd_item.identity == s2_item.identity == std_item.identity == dec_item.identity
        assert epd_item.hash == s2_item.hash == std_item.hash == dec_item.hash
        assert epd_item.pad_value == s2_item.pad_value == std_item.pad_value == dec_item.pad_value
        assert epd_item.pad_values == s2_item.pad_values == std_item.pad_values == dec_item.pad_values
        assert (
            epd_item.model_specific_data["cache_accounting_artifact_key"]
            == s2_item.model_specific_data["cache_accounting_artifact_key"]
            == std_item.model_specific_data["cache_accounting_artifact_key"]
            == dec_item.model_specific_data["cache_accounting_artifact_key"]
        )


# ---------------------------------------------------------------------------
# 2. Binary /encode_bin wire framing + RGBA preservation + validation
# ---------------------------------------------------------------------------


def test_encode_bin_pack_unpack_roundtrip_and_malformed_400():
    blob0 = _png_bytes(28, 28, 10, rgba=True)
    blob1 = _png_bytes(56, 28, 11)
    header = {
        "req_id": "rid:1:0:0#a0",
        "modality": "IMAGE",
        "num_parts": 1,
        "part_idx": 0,
        "prefill_host": "127.0.0.1",
        "embedding_port": 12345,
        "patch_count": 12,
        "items": [
            {"expected_grid_thw": [1, 2, 2], "original_size": [28, 28]},
            {"expected_grid_thw": [1, 2, 4], "original_size": [56, 28]},
        ],
    }
    packed = pack_encode_bin(header, [blob0, blob1])
    unpacked = unpack_encode_bin(packed)

    assert unpacked["req_id"] == "rid:1:0:0#a0"
    assert unpacked["modality"] == "IMAGE"
    assert unpacked["patch_count"] == 12
    assert len(unpacked["mm_items"]) == 2
    assert unpacked["mm_items"][0]["bytes"] == blob0
    assert unpacked["mm_items"][1]["bytes"] == blob1
    assert unpacked["mm_items"][0]["expected_grid_thw"] == [1, 2, 2]
    assert validate_encode_request(unpacked) is None

    # Truncated body / trailing garbage / empty mm_items must be rejected.
    with pytest.raises(ValueError, match="truncated"):
        unpack_encode_bin(packed[:-1])
    with pytest.raises(ValueError, match="trailing"):
        unpack_encode_bin(packed + b"\x00")
    with pytest.raises(ValueError, match="shorter than"):
        unpack_encode_bin(b"\x00\x01")

    # Upstream #54265: nested empty lists / empty bytes / empty dicts have no leaf media item.
    base_req = {"req_id": "r1", "modality": "IMAGE", "num_parts": 1, "part_idx": 0}
    assert validate_encode_request({**base_req, "mm_items": [[]]}) is not None
    assert validate_encode_request({**base_req, "mm_items": [{"bytes": b""}]}) is not None
    assert validate_encode_request({**base_req, "mm_items": [{}]}) is not None
    assert validate_encode_request({**base_req, "mm_items": [None]}) is not None
    assert validate_encode_request({**base_req, "mm_items": [b""]}) is not None
    # Non-finite / non-positive patch_count / expected_grid_thw must be rejected with 400.
    assert (
        validate_encode_request(
            {**base_req, "mm_items": [{"bytes": b"x"}], "patch_count": float("nan")}
        )
        is not None
    )
    assert (
        validate_encode_request(
            {**base_req, "mm_items": [{"bytes": b"x"}], "patch_count": 0}
        )
        is not None
    )
    assert (
        validate_encode_request(
            {
                **base_req,
                "mm_items": [{"bytes": b"x", "expected_grid_thw": [1, 0, 2]}],
            }
        )
        is not None
    )
    assert (
        validate_encode_request(
            {
                **base_req,
                "mm_items": [{"bytes": b"x", "expected_grid_thw": [1, "bad", 2]}],
            }
        )
        is not None
    )


def test_encoder_preprocessor_preserves_rgba_for_kimi_k3_raw_bytes():
    rgba_bytes = _png_bytes(28, 28, 12, rgba=True)
    assert KimiK3ForConditionalGeneration.encoder_media_processor_config.discard_alpha_channel is False

    preproc = EncoderPreprocessor.__new__(EncoderPreprocessor)
    preproc.use_image_processor_gpu = False
    preproc.encoder_media_processor_config = (
        KimiK3ForConditionalGeneration.encoder_media_processor_config
    )
    loaded = preproc._load_single_item(
        {"bytes": rgba_bytes, "content_hash": "sha256:" + "aa" * 32},
        Modality.IMAGE,
    )
    assert isinstance(loaded, dict) and loaded["type"] == "image"
    assert isinstance(loaded["image"], Image.Image)
    assert loaded["image"].mode == "RGBA"

    # Default config still discards alpha channel for other models.
    preproc.encoder_media_processor_config = EncoderMediaProcessorConfig()
    loaded_rgb = preproc._load_single_item({"bytes": rgba_bytes}, Modality.IMAGE)
    assert isinstance(loaded_rgb, Image.Image)
    assert loaded_rgb.mode == "RGB"


def test_push_embedding_to_prefill_checks_send_return_value():
    """Upstream #53982: False return from enc.send() must raise MMError(500)."""
    enc = SimpleNamespace(
        transfer_backend="zmq_to_tokenizer",
        send=AsyncMock(return_value=False),
        release_request=AsyncMock(),
    )
    with pytest.raises(MMError) as exc_info:
        asyncio.run(
            _push_embedding_to_prefill(
                enc,
                {"req_id": "req-1", "prefill_host": "127.0.0.1", "embedding_port": 5555},
            )
        )
    assert exc_info.value.code == 500
    enc.release_request.assert_awaited_once_with("req-1")


# ---------------------------------------------------------------------------
# 3. Prefix slicing & mixed batch with prefix-covered None items
# ---------------------------------------------------------------------------


def test_get_precomputed_embedding_ignores_prefix_covered_none_items_and_slices_boundary():
    """Req 0 has 2 images; image 0 is fully in prefix (precomputed=None),
    image 1 is cut at the prefix boundary (precomputed=[6, 4]).
    Req 1 is fully prefix-covered (no active items).
    Mixed batch must succeed and scatter only the post-boundary rows."""
    hidden = 4
    img0 = MultimodalDataItem(
        modality=Modality.IMAGE,
        feature=None,
        precomputed_embeddings=None,
        offsets=[(1, 4)],
        hash=11,
    )
    img0.set_pad_value()
    emb1 = torch.arange(6 * hidden, dtype=torch.float32).reshape(6, hidden) + 100.0
    img1 = MultimodalDataItem(
        modality=Modality.IMAGE,
        feature=None,
        precomputed_embeddings=emb1,
        offsets=[(6, 11)],
        hash=22,
    )
    img1.set_pad_value()
    mm_req0 = MultimodalInputs(mm_items=[img0, img1], im_token_id=9)

    img_cached = MultimodalDataItem(
        modality=Modality.IMAGE,
        feature=None,
        precomputed_embeddings=None,
        offsets=[(1, 4)],
        hash=33,
    )
    img_cached.set_pad_value()
    mm_req1 = MultimodalInputs(mm_items=[img_cached], im_token_id=9)

    # Direct _get_precomputed_embedding check:
    # Req 0: prefix=8, extend=5 -> covers tokens [8..12], overlapping img1[2:6] (4 rows).
    # Req 1: prefix=5, extend=2 -> covers tokens [5..6], no overlap with img_cached (1..4).
    precomp = _get_precomputed_embedding(
        items=[img0, img1, img_cached],
        items_size=[0, 2, 3],
        prefix_length=[8, 5],
        extend_length=[5, 2],
        items_offset_list=[[(1, 4), (6, 11)], [(1, 4)]],
    )
    assert precomp is not None
    assert torch.equal(precomp, emb1[2:6])

    # Full embed_mm_inputs check on the mixed batch.
    padder = MultiModalityDataPaddingPatternMultimodalTokens()
    ids0 = padder.pad_input_tokens(
        array("q", [1, 9, 9, 9, 9, 2, 9, 9, 9, 9, 9, 9, 3]), mm_req0
    )
    ids1 = padder.pad_input_tokens(array("q", [1, 9, 9, 9, 9, 2, 3]), mm_req1)
    extend_ids = torch.tensor(list(ids0[8:13]) + list(ids1[5:7]), dtype=torch.long)
    vocab_emb = torch.nn.Embedding(16, hidden)
    actual, _ = embed_mm_inputs(
        [mm_req0, mm_req1],
        extend_prefix_lens=[8, 5],
        extend_seq_lens=[5, 2],
        input_ids=extend_ids,
        input_embedding=vocab_emb,
        data_embedding_func_mapping={Modality.IMAGE: lambda _: (_ for _ in ()).throw(AssertionError("should not run local ViT"))},
    )
    assert torch.equal(actual[:4], emb1[2:6])


# ---------------------------------------------------------------------------
# 4. End-to-end /encode_bin + real ZMQ PUSH/PULL -> Tokenizer -> Scheduler
# ---------------------------------------------------------------------------


def _make_fake_encoder_app(
    *,
    expected_embeddings: dict[str, torch.Tensor],
    received_calls: list[dict],
    override_grid: list[int] | None = None,
    return_status: int | None = None,
):
    """Build an aiohttp web app mimicking E's /encode_bin + ZMQ PUSH."""

    async def handle_encode_bin(request: aiohttp.web.Request):
        body = await request.read()
        try:
            req = unpack_encode_bin(body)
        except ValueError as exc:
            return aiohttp.web.json_response(
                {"status": "error", "message": str(exc)}, status=400
            )
        received_calls.append(req)
        if return_status is not None:
            return aiohttp.web.json_response(
                {"status": "error", "message": f"forced {return_status}"},
                status=return_status,
            )

        item = req["mm_items"][0]
        content_hash = item["content_hash"]
        emb = expected_embeddings[content_hash]
        grid = override_grid or item["expected_grid_thw"]
        meta = EmbeddingData(
            req_id=req["req_id"],
            num_parts=req["num_parts"],
            part_idx=req["part_idx"],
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
                [
                    pickle.dumps(meta.copy_without_embedding()),
                    emb.contiguous().numpy(),
                ]
            )
        finally:
            push.close(linger=1000)
        return aiohttp.web.json_response({"status": "ok", "req_id": req["req_id"]})

    app = aiohttp.web.Application()
    app.router.add_post("/encode_bin", handle_encode_bin)
    return app


def test_end_to_end_epd_demand_prefix_partial_hit_and_full_hit():
    """Full pipeline: Stage 1 metadata -> Scheduler prefix match ->
    MaterializeImagesReq only for uncovered images -> /encode_bin + real ZMQ
    PUSH/PULL -> build_precomputed_demand_output -> Scheduler.handle_images_ready."""
    payloads = [_png_bytes(28, 28, 20), _png_bytes(56, 28, 21), _png_bytes(28, 56, 22)]
    prompt = [1, _IMAGE_TOKEN_ID, 2, _IMAGE_TOKEN_ID, 3, _IMAGE_TOKEN_ID, 4]

    async def run():
        proc = _make_k3_processor(
            language_only=True,
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
        )
        try:
            with patch(
                "sglang.srt.multimodal.processors.kimi_k3.is_cuda", return_value=True
            ):
                meta, demand = await proc.process_mm_metadata_async(
                    [_image_data(p) for p in payloads],
                    prompt,
                    _request(),
                    ticket=1,
                    require_preprocess_cache=False,
                )
                proc.finalize_cache_identities(meta)

            expected_embeddings = {
                demand.content_digests[i]: torch.full(
                    (demand.artifacts[i].resize_config.num_tokens, 8),
                    float(i + 1),
                    dtype=torch.float32,
                )
                for i in range(3)
            }
            received_calls: list[dict] = []
            app = _make_fake_encoder_app(
                expected_embeddings=expected_embeddings,
                received_calls=received_calls,
            )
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

            # Build a minimal TokenizerManager wired to our processor + receiver.
            tm = object.__new__(TokenizerManager)
            tm.disaggregation_mode = DisaggregationMode.PREFILL
            tm.mm_processor = proc
            tm.mm_receiver = receiver
            tm.enable_trace = False
            tm.rid_to_state = {
                "req-epd": ReqState(
                    out_list=[],
                    finished=False,
                    event=asyncio.Event(),
                    obj=Mock(),
                    time_stats=None,
                )
            }
            tm.rid_to_state["req-epd"].mm_demand = demand
            tm.cuda_vmm_feature_transport = SimpleNamespace(
                prepare_for_dispatch_async=AsyncMock(return_value=[]),
                cancel_for_dispatch=Mock(),
            )
            dispatched: list[ImagesReadyReq] = []
            tm._dispatch_to_scheduler = dispatched.append

            # Build Scheduler holding the Stage-1 request metadata.
            scheduler = object.__new__(Scheduler)
            scheduler._image_demand_reqs = weakref.WeakValueDictionary()
            scheduler.ipc_channels = SimpleNamespace(send_to_tokenizer=Mock())
            class _Req:
                def __init__(self, rid, origin_input_ids, multimodal_inputs):
                    self.rid = rid
                    self.mm_demand = None
                    self.origin_input_ids = origin_input_ids
                    self.multimodal_inputs = multimodal_inputs

                def finished(self):
                    return False

            req = _Req(
                rid="req-epd",
                origin_input_ids=list(meta.input_ids),
                multimodal_inputs=MultimodalInputs.from_processor_output(meta),
            )
            scheduler._register_image_demand(req, demand.ticket)

            # Case A: Full prefix hit (prefix covers all 3 images) -> 0 E calls.
            full_prefix = meta.mm_items[2].offsets[0][1] + 1
            assert not req.mm_demand.blocks(full_prefix)
            assert len(received_calls) == 0

            # Case B: Partial prefix hit covering image 0 completely and cutting
            # image 1 in the middle -> only images [1, 2] must be sent to E.
            img1_start, img1_end = meta.mm_items[1].offsets[0]
            partial_prefix = img1_start + 1
            assert req.mm_demand.blocks(partial_prefix)
            failures = []
            scheduler._await_demand_images(req, failures)
            assert failures == []
            mat_req = scheduler.ipc_channels.send_to_tokenizer.send_output.call_args.args[0]
            assert isinstance(mat_req, MaterializeImagesReq)
            assert mat_req.image_indices == [1, 2]

            with (
                envs.SGLANG_MM_PRECOMPUTE_HASH.override(False),
                patch(
                    "sglang.srt.managers.tokenizer_manager.wrap_shm_features",
                    side_effect=lambda r: r,
                ),
            ):
                await tm._materialize_images(mat_req)

            assert len(received_calls) == 2
            assert len(dispatched) == 1
            reply = dispatched[0]
            assert reply.error_msg is None
            assert reply.mm_inputs is not None

            # Attach reply in Scheduler and verify identities + tensors.
            reply.mm_inputs = MultimodalInputs.from_processor_output(reply.mm_inputs)
            scheduler.handle_images_ready(reply)
            assert not req.mm_demand.blocks(partial_prefix)
            targets = req.multimodal_inputs.mm_items
            assert targets[0].precomputed_embeddings is None
            assert targets[0].feature is None
            assert torch.equal(
                targets[1].precomputed_embeddings,
                expected_embeddings[demand.content_digests[1]],
            )
            assert torch.equal(
                targets[2].precomputed_embeddings,
                expected_embeddings[demand.content_digests[2]],
            )
            assert targets[1].identity == meta.mm_items[1].identity
            assert targets[2].identity == meta.mm_items[2].identity

            await receiver.close_tokenizer_receiver()
            await runner.cleanup()
        finally:
            proc.shutdown()
            reset_context()

    asyncio.run(run())


@pytest.mark.parametrize(
    "scenario, expected_status",
    [
        ("bad_request_400", 400),
        ("overloaded_429_maps_to_503", 503),
        ("overloaded_503", 503),
        ("grid_mismatch", 500),
    ],
)
def test_epd_materialize_maps_error_status_and_rejects_grid_mismatch(
    scenario, expected_status
):
    payload = _png_bytes(28, 28, 30)
    prompt = [1, _IMAGE_TOKEN_ID, 2]

    async def run():
        proc = _make_k3_processor(
            language_only=True,
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
        )
        try:
            with patch(
                "sglang.srt.multimodal.processors.kimi_k3.is_cuda", return_value=True
            ):
                meta, demand = await proc.process_mm_metadata_async(
                    [_image_data(payload)],
                    prompt,
                    _request(),
                    ticket=5,
                    require_preprocess_cache=False,
                )
                proc.finalize_cache_identities(meta)

            expected_embeddings = {
                demand.content_digests[0]: torch.ones(
                    demand.artifacts[0].resize_config.num_tokens, 8
                )
            }
            app = _make_fake_encoder_app(
                expected_embeddings=expected_embeddings,
                received_calls=[],
                override_grid=[1, 8, 8] if scenario == "grid_mismatch" else None,
                return_status=(
                    400
                    if scenario == "bad_request_400"
                    else 429
                    if scenario == "overloaded_429_maps_to_503"
                    else 503 if scenario == "overloaded_503" else None
                ),
            )
            runner = aiohttp.web.AppRunner(app)
            await runner.setup()
            site = aiohttp.web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]

            receiver = MMReceiverHTTP.__new__(MMReceiverHTTP)
            receiver.host = "127.0.0.1"
            receiver.encode_urls = [f"http://127.0.0.1:{port}"]
            receiver.bootstrap_server = None
            receiver.recv_timeout = 5.0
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
                "req-err": ReqState(
                    out_list=[],
                    finished=False,
                    event=asyncio.Event(),
                    obj=Mock(),
                    time_stats=None,
                )
            }
            tm.rid_to_state["req-err"].mm_demand = demand
            tm.cuda_vmm_feature_transport = SimpleNamespace(
                prepare_for_dispatch_async=AsyncMock(return_value=["lease"]),
                cancel_for_dispatch=Mock(),
            )
            dispatched: list[ImagesReadyReq] = []
            tm._dispatch_to_scheduler = dispatched.append

            mat_req = MaterializeImagesReq(
                rid="req-err", ticket=5, materialization_id=0, image_indices=[0]
            )
            with (
                envs.SGLANG_MM_PRECOMPUTE_HASH.override(False),
                envs.SGLANG_ENCODER_MAX_RETRIES.override(0),
                patch(
                    "sglang.srt.managers.tokenizer_manager.wrap_shm_features",
                    side_effect=lambda r: r,
                ),
            ):
                await tm._materialize_images(mat_req)

            assert len(dispatched) == 1
            reply = dispatched[0]
            assert reply.mm_inputs is None
            assert reply.status_code == expected_status
            assert reply.status_code != int(HTTPStatus.TOO_MANY_REQUESTS)
            assert reply.error_msg is not None

            await receiver.close_tokenizer_receiver()
            await runner.cleanup()
        finally:
            proc.shutdown()
            reset_context()

    asyncio.run(run())


def test_encode_epd_sync_never_exposes_http_429_externally():
    """Even when an opt-in encoder cap returns HTTP 429 and retries exhaust,
    TokenizerManager._encode_epd_sync() must surface HTTP 503 (never 429)."""
    import fastapi

    payload = _png_bytes(28, 28, 35)
    prompt = [1, _IMAGE_TOKEN_ID, 2]

    async def run():
        proc = _make_k3_processor(
            language_only=True,
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
        )
        try:
            tm = object.__new__(TokenizerManager)
            tm.disaggregation_mode = DisaggregationMode.NULL
            tm.mm_processor = proc
            tm.mm_receiver = SimpleNamespace(
                encode_and_recv_items=AsyncMock(
                    side_effect=EncoderItemError(
                        "Encoder overloaded", int(HTTPStatus.TOO_MANY_REQUESTS)
                    )
                )
            )
            tm.enable_trace = False
            tm.max_req_input_len = 4096
            tm.rid_to_state = {}

            obj = GenerateReqInput(
                input_ids=prompt,
                image_data=[_image_data(payload)],
                rid="req-sync-429",
            )
            with (
                patch(
                    "sglang.srt.multimodal.processors.kimi_k3.is_cuda",
                    return_value=True,
                ),
                pytest.raises(fastapi.HTTPException) as exc_info,
            ):
                await tm._encode_epd_sync(obj, prompt)
            assert exc_info.value.status_code == int(HTTPStatus.SERVICE_UNAVAILABLE)

            # Client bad media (400 / 422) and server 504 are preserved intact.
            for preserved in (400, 422, 502, 503, 504):
                tm.mm_receiver.encode_and_recv_items = AsyncMock(
                    side_effect=EncoderItemError(f"err {preserved}", preserved)
                )
                with (
                    patch(
                        "sglang.srt.multimodal.processors.kimi_k3.is_cuda",
                        return_value=True,
                    ),
                    pytest.raises(fastapi.HTTPException) as exc_keep,
                ):
                    await tm._encode_epd_sync(obj, prompt)
                assert exc_keep.value.status_code == preserved
        finally:
            proc.shutdown()
            reset_context()

    asyncio.run(run())


def test_stale_reply_releases_precomputed_embeddings_proxies():
    scheduler = object.__new__(Scheduler)
    scheduler._image_demand_reqs = weakref.WeakValueDictionary()
    scheduler.ipc_channels = SimpleNamespace(send_to_tokenizer=Mock())

    stale_item = SimpleNamespace(
        offsets=[(1, 4)],
        hash=7,
        pad_value=107,
        feature=None,
        precomputed_embeddings=torch.ones(4, 8),
        model_specific_data={},
        release_transport_proxies=Mock(),
    )
    reply = ImagesReadyReq(
        rid="missing-req",
        ticket=9,
        materialization_id=0,
        image_indices=[0],
        mm_inputs=SimpleNamespace(mm_items=[stale_item]),
    )
    scheduler.handle_images_ready(reply)
    stale_item.release_transport_proxies.assert_called_once_with()
    assert stale_item.precomputed_embeddings is None


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
