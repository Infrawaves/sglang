"""Phase 4 unit tests: Kimi-K3/K3.1 EPD vision module omission & canary local fallback.

Covers:
1. Default ``--language-only`` omits ``vision_tower`` / ``mm_projector`` on
   ``KimiK3ForConditionalGeneration`` and ``KimiK31ForConditionalGeneration``
   (``hf_config.skip_vision_modules=True``), makes
   ``precompile_kernels_after_loading()`` a no-op, skips vision weights in
   ``load_weights()``, and raises a clear ``RuntimeError`` if local
   ``get_image_feature()`` / ``get_video_feature()`` is ever called.
2. Linked opt-in switch ``--epd-enable-local-fallback`` (and env
   ``SGLANG_EPD_ENABLE_LOCAL_FALLBACK=1``) keeps ``skip_vision_modules=False``
   under ``--language-only``, constructs vision modules, loads vision weights,
   leaves ``build_processor_fingerprint()`` invariant, and makes
   ``dp_attention.multimodal_encoder_runs_here()`` return ``True``.
3. Startup validation in ``handle_encoder_disaggregation`` rejects
   Kimi-K3/K3.1 ``--language-only --enable-adaptive-dispatch-to-encoder``
   without ``--epd-enable-local-fallback``, and allows it when enabled.
4. Runtime canary fallback in ``TokenizerManager._materialize_images`` +
   ``mm_schedule`` / ``embed_mm_inputs``:
   - Partial E failure (item 0 succeeds via E, item 1 fails 503): retains item
     0's ``precomputed_embeddings``, locally materializes only item 1's
     ``feature``, increments ``sglang:epd_local_fallback_total``, and executes
     the mixed request through ``embed_mm_inputs`` invoking local ViT ONLY for
     item 1.
   - Video chunk fallback: when all E fail 503/429 for a video chunk group,
     falls back via ``materialize_video_chunks_async`` with deferred GPU
     ``is_video_chunk=True``.
   - Client 400 error: NEVER falls back locally even with
     ``--epd-enable-local-fallback``; surfaces 400 immediately.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import shutil
import tempfile
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import av
import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image
from prometheus_client import REGISTRY

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.model_config import ModelConfig  # noqa: E402
from sglang.srt.disaggregation.encoder.receiver import (  # noqa: E402
    EncodedItemResult,
    EncoderItemError,
    EncoderOverloadedError,
)
from sglang.srt.disaggregation.mode import DisaggregationMode  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.layers.dp_attention import (  # noqa: E402
    multimodal_encoder_runs_here,
)
from sglang.srt.managers import mm_schedule  # noqa: E402
from sglang.srt.managers.io_struct import (  # noqa: E402
    ImagesReadyReq,
    MaterializeImagesReq,
)
from sglang.srt.managers.mm_utils import embed_mm_inputs  # noqa: E402
from sglang.srt.managers.req_types import (  # noqa: E402
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.managers.tokenizer_manager import (  # noqa: E402
    ReqState,
    TokenizerManager,
)
from sglang.srt.models.kimi_k3 import (  # noqa: E402
    KimiK3ForConditionalGeneration,
    KimiK31ForConditionalGeneration,
)
from sglang.srt.multimodal.cache.identity import (  # noqa: E402
    build_processor_fingerprint,
)
from sglang.srt.multimodal.media_io import ImageData  # noqa: E402
from sglang.srt.multimodal.modality import Modality  # noqa: E402
from sglang.srt.multimodal.processors.kimi_k3 import (  # noqa: E402
    DEFERRED_PREPROCESSING_KEY,
    KimiK3ImageProcessor,
)
from sglang.srt.runtime_context import publish, reset_context  # noqa: E402
from sglang.srt.server_args import ServerArgs  # noqa: E402
from sglang.test.encoder_fixtures import make_tokenizer_manager  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_IMAGE_TOKEN_ID = 42


def _write_k3_config_dir(arch: str = "KimiK3ForConditionalGeneration") -> str:
    config_dir = tempfile.mkdtemp(prefix="k3_epd_fallback_")
    payload = {
        "architectures": [arch],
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
    with open(os.path.join(config_dir, "config.json"), "w") as f:
        json.dump(payload, f)
    return config_dir


def _png_bytes(width: int = 28, height: int = 28, seed: int = 1) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _make_synthetic_mp4(
    num_frames: int = 8, width: int = 56, height: int = 56, fps: int = 4
) -> bytes:
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for i in range(num_frames):
            arr = np.full((height, width, 3), (i * 23) % 256, dtype=np.uint8)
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
        self.media_processor = SimpleNamespace(
            media_proc_cfg=dict(_MEDIA_PROC_CFG),
            media_tokens_calculator=self._calc_tokens,
            preprocess=self._preprocess,
        )

    @staticmethod
    def _calc_tokens(media):
        img = media["image"]
        w, h = img.size
        gw = max(2, (w // 14) // 2 * 2)
        gh = max(2, (h // 14) // 2 * 2)
        return (gw // 2) * (gh // 2)

    def __call__(self, text, medias=None, **kwargs):
        return self._preprocess(medias, **kwargs)

    @staticmethod
    def _preprocess(medias, **_kwargs):
        grids = []
        patches = []
        for media in medias or []:
            img = media["image"]
            w, h = img.size
            gw = max(2, (w // 14) // 2 * 2)
            gh = max(2, (h // 14) // 2 * 2)
            grids.append([1, gh, gw])
            patches.append(torch.ones((gh * gw, 3, 14, 14), dtype=torch.float32))
        return {
            "pixel_values": torch.cat(patches, dim=0) if patches else torch.empty(0),
            "grid_thws": torch.tensor(grids, dtype=torch.int64),
        }


def _make_k3_processor(*, language_only: bool = True) -> KimiK3ImageProcessor:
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
        epd_enable_local_fallback=True,
        mm_feature_transport="cpu",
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


def _make_dummy_vision_tower():
    class _DummyVision(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(4, 4))
            self.precompile_calls = 0

        def precompile_fused_rope(self):
            self.precompile_calls += 1
            return False

        def precompile_attention_backend(self):
            self.precompile_calls += 1
            return False

    return _DummyVision()


def _make_dummy_projector():
    class _DummyProj(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Parameter(torch.zeros(4, 4))

    return _DummyProj()


class _DummyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.seen_lm_weights: list[str] = []

    def load_weights(self, weights):
        for name, _tensor in weights:
            self.seen_lm_weights.append(name)


def _build_k3_model(
    cls,
    *,
    skip_vision_modules: bool = False,
    language_only: bool = True,
    language_model_only: bool = False,
):
    cfg = SimpleNamespace(
        vision_config=SimpleNamespace(),
        text_config=SimpleNamespace(num_hidden_layers=2),
        encoder_only=False,
        language_only=language_only,
        language_model_only=language_model_only,
        skip_vision_modules=skip_vision_modules,
    )
    with (
        patch(
            "sglang.srt.models.kimi_k3.KimiK3VisionTower",
            side_effect=lambda _vc: _make_dummy_vision_tower(),
        ) as vt_mock,
        patch(
            "sglang.srt.models.kimi_k3.KimiK3MultiModalProjector",
            side_effect=lambda _vc: _make_dummy_projector(),
        ) as proj_mock,
        patch(
            "sglang.srt.models.kimi_k3.KimiK3LinearForCausalLM",
            side_effect=lambda *_a, **_kw: _DummyLM(),
        ),
    ):
        model = cls(cfg)
    return model, vt_mock, proj_mock


# ---------------------------------------------------------------------------
# 1. ModelConfig skip_vision_modules derivation & fingerprint invariance
# ---------------------------------------------------------------------------


def test_model_config_skip_vision_modules_and_fingerprint_invariance(monkeypatch):
    config_dir = _write_k3_config_dir()
    try:
        monkeypatch.delenv("SGLANG_EPD_ENABLE_LOCAL_FALLBACK", raising=False)
        mc_std = ModelConfig(model_path=config_dir, language_only=False)
        mc_epd_default = ModelConfig(model_path=config_dir, language_only=True)
        mc_epd_cli = ModelConfig(
            model_path=config_dir,
            language_only=True,
            epd_enable_local_fallback=True,
        )
        monkeypatch.setenv("SGLANG_EPD_ENABLE_LOCAL_FALLBACK", "1")
        mc_epd_env = ModelConfig(model_path=config_dir, language_only=True)

        assert mc_std.hf_config.skip_vision_modules is False
        assert mc_epd_default.hf_config.skip_vision_modules is True
        assert mc_epd_cli.hf_config.skip_vision_modules is False
        assert mc_epd_env.hf_config.skip_vision_modules is False

        # Processor fingerprint MUST stay identical across all 4 modes so prefix
        # cache keys are unaffected by the fallback toggle.
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        try:
            dummy_proc = _HFProcessor()
            fps = [
                build_processor_fingerprint(dummy_proc, mc.hf_config)
                for mc in (mc_std, mc_epd_default, mc_epd_cli, mc_epd_env)
            ]
            assert len(set(fps)) == 1
        finally:
            reset_context()
    finally:
        shutil.rmtree(config_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 2. KimiK3 / KimiK31 vision omission vs canary fallback weight loading
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_cls",
    [KimiK3ForConditionalGeneration, KimiK31ForConditionalGeneration],
)
def test_kimi_k3_omits_vision_by_default_and_loads_with_fallback(model_cls):
    # Default EPD (--language-only, skip_vision_modules=True): omit modules.
    model_omit, vt_omit, proj_omit = _build_k3_model(
        model_cls, skip_vision_modules=True, language_only=True
    )
    assert model_omit.vision_tower is None
    assert model_omit.mm_projector is None
    vt_omit.assert_not_called()
    proj_omit.assert_not_called()
    # precompile_kernels_after_loading must be a safe no-op.
    model_omit.precompile_kernels_after_loading()
    # load_weights skips vision weights and streams LM weights cleanly.
    weights = [
        ("vision_tower.weight", torch.ones(4, 4)),
        ("mm_projector.proj", torch.full((4, 4), 2.0)),
        ("language_model.embed_tokens.weight", torch.zeros(2, 2)),
    ]
    model_omit.load_weights(weights)
    assert model_omit.language_model.seen_lm_weights == ["embed_tokens.weight"]
    # Calling get_image_feature / get_video_feature raises a clear RuntimeError.
    with pytest.raises(RuntimeError, match="epd-enable-local-fallback"):
        model_omit.get_image_feature([])
    with pytest.raises(RuntimeError, match="epd-enable-local-fallback"):
        model_omit.get_video_feature([])

    # Canary fallback (--language-only --epd-enable-local-fallback -> skip_vision_modules=False):
    model_fb, vt_fb, proj_fb = _build_k3_model(
        model_cls, skip_vision_modules=False, language_only=True
    )
    assert model_fb.vision_tower is not None
    assert model_fb.mm_projector is not None
    vt_fb.assert_called_once()
    proj_fb.assert_called_once()
    model_fb.precompile_kernels_after_loading()
    assert model_fb.vision_tower.precompile_calls == 2
    model_fb.load_weights(weights)
    assert torch.equal(model_fb.vision_tower.weight.data, torch.ones(4, 4))
    assert torch.equal(model_fb.mm_projector.proj.data, torch.full((4, 4), 2.0))
    assert model_fb.language_model.seen_lm_weights == ["embed_tokens.weight"]


# ---------------------------------------------------------------------------
# 3. Startup validation & dp_attention.multimodal_encoder_runs_here()
# ---------------------------------------------------------------------------


def _resolve_k3_args(config_dir: str, **kwargs) -> ServerArgs:
    from sglang.srt.environ import EnvField

    flags_before = {
        name: field._set_to_none
        for klass in reversed(type(envs).__mro__)
        for name, field in vars(klass).items()
        if isinstance(field, EnvField)
    }
    environ_before = dict(os.environ)
    try:
        args = ServerArgs(
            model_path=config_dir,
            device="cuda",
            random_seed=42,
            tp_size=2,
            mamba_radix_cache_strategy="no_buffer",
            disable_overlap_schedule=True,
            **kwargs,
        )
        args.resolve_once()
        return args
    finally:
        os.environ.clear()
        os.environ.update(environ_before)
        for name, was_none in flags_before.items():
            getattr(type(envs), name)._set_to_none = was_none


def test_startup_validation_adaptive_dispatch_requires_local_fallback(monkeypatch):
    config_dir = _write_k3_config_dir("KimiK31ForConditionalGeneration")
    try:
        monkeypatch.delenv("SGLANG_EPD_ENABLE_LOCAL_FALLBACK", raising=False)
        with pytest.raises(ValueError, match="epd-enable-local-fallback"):
            _resolve_k3_args(
                config_dir,
                language_only=True,
                enable_adaptive_dispatch_to_encoder=True,
                epd_enable_local_fallback=False,
            )

        # Explicitly enabling --epd-enable-local-fallback makes startup succeed.
        resolved = _resolve_k3_args(
            config_dir,
            language_only=True,
            enable_adaptive_dispatch_to_encoder=True,
            epd_enable_local_fallback=True,
        )
        assert resolved.epd_enable_local_fallback is True
    finally:
        shutil.rmtree(config_dir, ignore_errors=True)


def test_multimodal_encoder_runs_here_tracks_local_fallback(monkeypatch):
    monkeypatch.delenv("SGLANG_EPD_ENABLE_LOCAL_FALLBACK", raising=False)
    try:
        publish(
            ServerArgs(
                model_path="dummy",
                language_only=True,
                epd_enable_local_fallback=False,
            ),
            role="scheduler",
        )
        assert multimodal_encoder_runs_here() is False
        reset_context()

        publish(
            ServerArgs(
                model_path="dummy",
                language_only=True,
                epd_enable_local_fallback=True,
            ),
            role="scheduler",
        )
        assert multimodal_encoder_runs_here() is True
    finally:
        reset_context()


# ---------------------------------------------------------------------------
# 4. Runtime fallback: partial image fallback + mixed embed_mm_inputs,
#    video chunk fallback, and 400 fast-fail (never falls back)
# ---------------------------------------------------------------------------


def _build_tm(
    resources, proc: KimiK3ImageProcessor, *, local_fallback: bool
) -> tuple[TokenizerManager, list[ImagesReadyReq]]:
    tm = make_tokenizer_manager(resources)
    tm.disaggregation_mode = DisaggregationMode.PREFILL
    tm.mm_processor = proc
    tm.mm_receiver = Mock()
    tm.mm_receiver.encode_and_recv_items = AsyncMock()
    tm.enable_metrics = True
    tm._epd_local_fallback_counter = None
    tm.cuda_vmm_feature_transport = SimpleNamespace(
        prepare_for_dispatch_async=AsyncMock(return_value=[]),
        cancel_for_dispatch=Mock(),
    )
    sent: list[ImagesReadyReq] = []
    tm._dispatch_to_scheduler = sent.append
    return tm, sent


def _register_demand_state(tm: TokenizerManager, rid: str, demand) -> None:
    state = ReqState(
        out_list=[],
        finished=False,
        event=asyncio.Event(),
        obj=SimpleNamespace(rid=rid),
        time_stats=None,
    )
    state.mm_demand = demand
    tm.rid_to_state[rid] = state


def _counter_value(reason: str) -> float:
    collector = REGISTRY._names_to_collectors.get("sglang:epd_local_fallback_total")
    if collector is None:
        return 0.0
    return float(collector.labels(reason=reason)._value.get())


def test_partial_image_local_fallback_and_mixed_embed_mm_inputs(request, monkeypatch):
    """Item 0 succeeds on remote E; item 1 fails 503 -> only item 1 falls back locally.

    Then ``embed_mm_inputs`` runs the mixed request (item 0 precomputed, item 1
    local feature) and invokes local ViT ONLY for item 1.
    """
    monkeypatch.delenv("SGLANG_EPD_ENABLE_LOCAL_FALLBACK", raising=False)
    png0 = _png_bytes(28, 28, seed=11)
    png1 = _png_bytes(28, 28, seed=22)
    req_input = SimpleNamespace(
        audio_data=None, video_data=None, mm_content_hashes=None, mm_hashes=None
    )

    async def _run():
        proc = _make_k3_processor(language_only=True)
        try:
            prompt_ids = [1, _IMAGE_TOKEN_ID, 2, _IMAGE_TOKEN_ID, 3]
            meta, demand = await proc.process_mm_metadata_async(
                [
                    ImageData(url="data:image/png;base64," + base64.b64encode(png0).decode()),
                    ImageData(url="data:image/png;base64," + base64.b64encode(png1).decode()),
                ],
                prompt_ids,
                req_input,
                max_req_input_len=4096,
                ticket=1,
            )
            n_tok0 = demand.artifacts[0].resize_config.num_tokens
            grid0 = tuple(demand.artifacts[0].grid_thw)
            remote_emb0 = torch.full((n_tok0, 8), 7.0, dtype=torch.float32)

            tm, sent = _build_tm(request, proc, local_fallback=True)
            _register_demand_state(tm, "rid-mix", demand)

            async def _fake_encode(req_key, specs, **kwargs):
                assert kwargs.get("return_exceptions") is True
                assert len(specs) == 2
                return [
                    EncodedItemResult(
                        item_index=0,
                        embedding=remote_emb0,
                        grid_thw=torch.tensor([list(grid0)], dtype=torch.int64),
                        modality=Modality.IMAGE,
                    ),
                    EncoderItemError(
                        "All encoders overloaded", int(HTTPStatus.SERVICE_UNAVAILABLE)
                    ),
                ]

            tm.mm_receiver.encode_and_recv_items = AsyncMock(side_effect=_fake_encode)
            before_503 = _counter_value("http_503")

            with patch(
                "sglang.srt.managers.tokenizer_manager.wrap_shm_features",
                lambda _reply: None,
            ):
                await tm._materialize_images(
                    MaterializeImagesReq(
                        rid="rid-mix",
                        ticket=1,
                        materialization_id=1,
                        image_indices=[0, 1],
                    )
                )

            assert _counter_value("http_503") == before_503 + 1.0
            assert len(sent) == 1
            reply = sent[0]
            assert reply.error_msg is None
            assert reply.mm_inputs is not None
            assert len(reply.mm_inputs.mm_items) == 2
            item0, item1 = reply.mm_inputs.mm_items

            # Item 0 retains remote precomputed embedding; item 1 is local feature.
            assert item0.precomputed_embeddings is not None
            assert item0.feature is None
            assert item1.precomputed_embeddings is None
            assert item1.feature is not None

            # Now run the mixed request through embed_mm_inputs and assert local
            # ViT is called ONLY for item 1, while item 0's remote embedding is
            # scattered directly into the sequence.
            mm_schedule.init_mm_embedding_cache(0)
            vit_calls: list[list[MultimodalDataItem]] = []
            n_tok1 = demand.artifacts[1].resize_config.num_tokens
            local_emb1 = torch.full((n_tok1, 8), 3.0, dtype=torch.float32)

            def _fake_local_vit(items: list[MultimodalDataItem]) -> torch.Tensor:
                vit_calls.append(list(items))
                return local_emb1

            mm_inputs = MultimodalInputs(
                mm_items=[item0, item1],
                image_pad_len=None,
                im_token_id=_IMAGE_TOKEN_ID,
            )
            from array import array

            from sglang.srt.managers.mm_utils import (
                MultiModalityDataPaddingPatternMultimodalTokens,
            )

            padded = MultiModalityDataPaddingPatternMultimodalTokens().pad_input_tokens(
                array("q", meta.input_ids), mm_inputs
            )
            expanded_ids = torch.tensor(list(padded), dtype=torch.long)
            embed_tokens = nn.Embedding(256, 8)
            nn.init.zeros_(embed_tokens.weight)

            out_embeds, _ = embed_mm_inputs(
                mm_inputs_list=[mm_inputs],
                extend_prefix_lens=[0],
                extend_seq_lens=[len(expanded_ids)],
                input_ids=expanded_ids,
                input_embedding=embed_tokens,
                data_embedding_func_mapping={Modality.IMAGE: _fake_local_vit},
            )

            assert len(vit_calls) == 1
            assert len(vit_calls[0]) == 1
            assert vit_calls[0][0] is item1

            s0, e0 = item0.offsets[0]
            s1, e1 = item1.offsets[0]
            assert torch.allclose(out_embeds[s0 : e0 + 1], remote_emb0)
            assert torch.allclose(out_embeds[s1 : e1 + 1], local_emb1)
        finally:
            reset_context()

    asyncio.run(_run())


def test_video_chunk_local_fallback_decodes_and_marks_video_chunk(request, monkeypatch):
    """When remote E returns 429/503 for a video group, local fallback decodes
    only the failed chunks with deferred GPU ``is_video_chunk=True``."""
    monkeypatch.delenv("SGLANG_EPD_ENABLE_LOCAL_FALLBACK", raising=False)
    mp4 = _make_synthetic_mp4(num_frames=8, width=56, height=56, fps=4)
    req_input = SimpleNamespace(
        rid="rid-vid",
        audio_data=None,
        video_data=[mp4],
        modalities=["video"],
        mm_content_hashes=None,
        mm_hashes=None,
    )

    class _PyAVDecoder:
        def __init__(self, payload: bytes):
            frames = []
            with av.open(io.BytesIO(payload), mode="r") as c:
                for f in c.decode(c.streams.video[0]):
                    frames.append(f.to_ndarray(format="rgb24"))
            self._frames = frames

        def get_frames_at(self, indices):
            return [self._frames[i] for i in indices]

        def close(self):
            pass

    async def _run():
        proc = _make_k3_processor(language_only=True)
        try:
            with patch(
                "sglang.srt.multimodal.processors.kimi_k3.load_video",
                side_effect=lambda payload, **_kw: _PyAVDecoder(payload),
            ):
                meta, demand = await proc.process_mm_metadata_async(
                    [],
                    [1, _IMAGE_TOKEN_ID, 2],
                    req_input,
                    max_req_input_len=8192,
                    ticket=1,
                    require_preprocess_cache=False,
                    allow_video=True,
                )
                assert len(demand.artifacts) == 2
                assert demand.item_modality_at(0) == "video"
                assert demand.item_modality_at(1) == "video"

                tm, sent = _build_tm(request, proc, local_fallback=True)
                _register_demand_state(tm, "rid-vid", demand)
                tm.mm_receiver.encode_and_recv_items = AsyncMock(
                    return_value=[
                        EncoderItemError(
                            "Encoder overloaded", int(HTTPStatus.TOO_MANY_REQUESTS)
                        )
                    ]
                )
                before_429 = _counter_value("http_429")

                with patch(
                    "sglang.srt.managers.tokenizer_manager.wrap_shm_features",
                    lambda _reply: None,
                ):
                    await tm._materialize_images(
                        MaterializeImagesReq(
                            rid="rid-vid",
                            ticket=1,
                            materialization_id=1,
                            image_indices=[0, 1],
                        )
                    )

                assert _counter_value("http_429") == before_429 + 2.0
                assert len(sent) == 1
                reply = sent[0]
                reply.unwrap_pickle_fields()
                assert reply.error_msg is None
                assert reply.mm_inputs is not None
                assert len(reply.mm_inputs.mm_items) == 2
                for idx, item in enumerate(reply.mm_inputs.mm_items):
                    assert item.precomputed_embeddings is None
                    assert isinstance(item.feature, torch.Tensor)
                    # [T, C, H, W] raw uint8 frames stacked for deferred GPU K3 video chunk
                    assert item.feature.ndim == 4
                    assert item.feature.shape[0] == demand.artifacts[idx].grid_thw[0]
                    deferred = item.model_specific_data[DEFERRED_PREPROCESSING_KEY]
                    assert deferred.backend == "gpu"
                    assert deferred.is_video_chunk is True
        finally:
            reset_context()

    asyncio.run(_run())


def test_400_client_error_never_falls_back_locally(request, monkeypatch):
    """400 Bad Request from E must fail immediately even when local fallback is on."""
    monkeypatch.delenv("SGLANG_EPD_ENABLE_LOCAL_FALLBACK", raising=False)
    png = _png_bytes(28, 28, seed=9)
    req_input = SimpleNamespace(
        audio_data=None, video_data=None, mm_content_hashes=None, mm_hashes=None
    )

    async def _run():
        proc = _make_k3_processor(language_only=True)
        try:
            _meta, demand = await proc.process_mm_metadata_async(
                [ImageData(url="data:image/png;base64," + base64.b64encode(png).decode())],
                [1, _IMAGE_TOKEN_ID, 2],
                req_input,
                max_req_input_len=4096,
                ticket=1,
            )
            tm, sent = _build_tm(request, proc, local_fallback=True)
            _register_demand_state(tm, "rid-400", demand)
            tm.mm_receiver.encode_and_recv_items = AsyncMock(
                return_value=[
                    EncoderItemError(
                        "Corrupt image payload", int(HTTPStatus.BAD_REQUEST)
                    )
                ]
            )
            proc.materialize_images_async = AsyncMock()

            await tm._materialize_images(
                MaterializeImagesReq(
                    rid="rid-400",
                    ticket=1,
                    materialization_id=1,
                    image_indices=[0],
                )
            )

            proc.materialize_images_async.assert_not_called()
            assert len(sent) == 1
            assert sent[0].error_msg is not None
            assert sent[0].status_code == int(HTTPStatus.BAD_REQUEST)
        finally:
            reset_context()

    asyncio.run(_run())


def test_router_overloaded_item_overlaps_local_fallback_with_remote_item(
    request, monkeypatch
):
    """When router sheds item 1 with EncoderOverloadedError via on_item_error,
    local materialization starts immediately while item 0 is still running on E."""
    monkeypatch.delenv("SGLANG_EPD_ENABLE_LOCAL_FALLBACK", raising=False)
    png0 = _png_bytes(28, 28, seed=31)
    png1 = _png_bytes(28, 28, seed=32)
    req_input = SimpleNamespace(
        audio_data=None, video_data=None, mm_content_hashes=None, mm_hashes=None
    )

    async def _run():
        proc = _make_k3_processor(language_only=True)
        try:
            _meta, demand = await proc.process_mm_metadata_async(
                [
                    ImageData(
                        url="data:image/png;base64," + base64.b64encode(png0).decode()
                    ),
                    ImageData(
                        url="data:image/png;base64," + base64.b64encode(png1).decode()
                    ),
                ],
                [1, _IMAGE_TOKEN_ID, 2, _IMAGE_TOKEN_ID, 3],
                req_input,
                max_req_input_len=4096,
                ticket=1,
            )
            n_tok0 = demand.artifacts[0].resize_config.num_tokens
            grid0 = tuple(demand.artifacts[0].grid_thw)
            remote_emb0 = torch.full((n_tok0, 8), 5.0, dtype=torch.float32)

            tm, sent = _build_tm(request, proc, local_fallback=True)
            _register_demand_state(tm, "rid-overlap", demand)

            local_started = asyncio.Event()
            orig_materialize = proc.materialize_images_async

            async def _spy_materialize(dem, idxs):
                local_started.set()
                return await orig_materialize(dem, idxs)

            proc.materialize_images_async = _spy_materialize

            async def _fake_encode(req_key, specs, **kwargs):
                assert kwargs.get("allow_overflow_reject") is True
                on_err = kwargs.get("on_item_error")
                assert callable(on_err)
                shed_err = EncoderOverloadedError(
                    "router overloaded",
                    min_load_patches=1000000,
                    max_inflight_patches=1000000,
                )
                # Item 1 is shed immediately by router -> triggers early local fallback.
                on_err(specs[1], shed_err)
                # Item 0 only finishes AFTER item 1's local materialization has started.
                # If local fallback waited for encode_and_recv_items to return, this would time out.
                await asyncio.wait_for(local_started.wait(), timeout=2.0)
                return [
                    EncodedItemResult(
                        item_index=0,
                        embedding=remote_emb0,
                        grid_thw=torch.tensor([list(grid0)], dtype=torch.int64),
                        modality=Modality.IMAGE,
                    ),
                    shed_err,
                ]

            tm.mm_receiver.encode_and_recv_items = AsyncMock(side_effect=_fake_encode)
            before_ov = _counter_value("router_overloaded")

            with patch(
                "sglang.srt.managers.tokenizer_manager.wrap_shm_features",
                lambda _reply: None,
            ):
                await tm._materialize_images(
                    MaterializeImagesReq(
                        rid="rid-overlap",
                        ticket=1,
                        materialization_id=1,
                        image_indices=[0, 1],
                    )
                )

            assert _counter_value("router_overloaded") == before_ov + 1.0
            assert len(sent) == 1
            reply = sent[0]
            assert reply.error_msg is None
            assert len(reply.mm_inputs.mm_items) == 2
            assert reply.mm_inputs.mm_items[0].precomputed_embeddings is not None
            assert reply.mm_inputs.mm_items[1].feature is not None
        finally:
            reset_context()

    asyncio.run(_run())


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
