"""K3 preprocess: shared batched pipeline hook contract and backend selection.

The pipeline tests cover the CPU-computable parts of the GPU path (the resize
kernel's agreement with PIL, the transparent-background composite). The
backend-selection tests cover ``SGLANG_K3_IMAGE_PREPROCESS_MODE``, which
chooses between that GPU path and the checkpoint's own CPU processor.
"""

import asyncio
import io
import sys
import threading
from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image

from sglang.srt.environ import envs
from sglang.srt.multimodal.kimi_k3_image_processing import (
    composite_transparent_bg,
)
from sglang.srt.multimodal.kimi_k3_image_processing import (
    fill_transparent_bg as _fill_transparent_bg,
)
from sglang.srt.multimodal.kimi_k3_image_processing import to_chw_uint8
from sglang.srt.multimodal.media_artifacts import MediaArtifactInput
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors import kimi_k3
from sglang.srt.multimodal.processors.kimi_k3 import (
    KimiK3GPUProcessorWrapper,
    KimiK3ImageProcessor,
    _admit_k3_videos,
    _estimate_gpu_preprocess_bytes,
    _host_preprocess_frames,
    _K3EncodedImage,
    _KimiK3VisualItem,
    _preprocess_k3_video,
    _probe_encoded_image,
    _release_preprocess_cache,
    _resolve_image_preprocess_mode,
)
from sglang.srt.multimodal.processors.kimi_k25 import (
    _resize_bicubic_if_needed,
    navit_resize_config,
    normalization_lut,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.encoder_fixtures import auto_image_preprocessing
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=14, suite="base-a-test-cpu")


# Kimi-K3's preprocessor_config.json transparent_bg_config.
_K3_BACKGROUND = {
    "pattern": "chessboard",
    "chessboard_square_size": 8,
    "chessboard_square_on_top_left": True,
    "chessboard_white_value": 255,
    "chessboard_gray_value": 180,
}


def _checkpoint_normalize(x, mean, std):
    # media_utils.normalize, called with float64 mean and 1 / std arrays.
    x = (x / 255.0).astype(np.float32)
    x -= np.array(mean)
    x *= 1.0 / np.array(std)
    return x


def _checkpoint_fill(rgba, config):
    # media_utils.fill_transparent_bg_with on np.array(image.convert("RGBA")).
    height, width = rgba.shape[:2]
    if config["pattern"] == "chessboard":
        square = config["chessboard_square_size"]
        bg = (
            np.ones((height, width, 3), dtype=np.uint8)
            * config["chessboard_white_value"]
        )
        for y in range(0, height, square):
            for x in range(0, width, square):
                if (y // square + x // square) % 2 == (
                    1 if config["chessboard_square_on_top_left"] else 0
                ):
                    bg[y : y + square, x : x + square] = config["chessboard_gray_value"]
    else:
        value = {"white": 255, "black": 0, "gray": 128}[config["pattern"]]
        bg = np.full((height, width, 3), value, dtype=np.uint8)
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    alpha_3d = np.stack([alpha] * 3, axis=2)
    return (alpha_3d * rgba[:, :, :3] + (1 - alpha_3d) * bg).astype(np.uint8)


def _checkpoint_resize(image, size):
    # image_to_np with transparent_bg_fill_stage="after_resize", up to the
    # conversion that precedes compositing.
    image = image.resize(size, resample=Image.Resampling.BICUBIC)
    if image.mode == "RGB":
        return np.asarray(image)
    has_alpha = "A" in image.getbands() or "transparency" in image.info
    return np.asarray(image.convert("RGBA" if has_alpha else "RGB"))


def _source(mode):
    rng = np.random.default_rng(len(mode))
    rgb = rng.integers(0, 256, (61, 47, 3), dtype=np.uint8)
    alpha = rng.integers(0, 256, (61, 47), dtype=np.uint8)
    alpha[:20, :20] = 0
    if mode in ("RGB", "RGB+trns", "CMYK"):
        image = Image.fromarray(rgb, "RGB")
        if mode == "CMYK":
            image = image.convert("CMYK")
    elif mode in ("RGBA", "LA"):
        image = Image.fromarray(np.dstack([rgb, alpha]), "RGBA").convert(mode)
    elif mode in ("L", "L+trns", "1"):
        image = Image.fromarray(rgb[..., 0], "L").convert(mode[0])
    else:
        image = Image.fromarray(rgb, "RGB").quantize(32)
    if mode.endswith("+trns"):
        image.info["transparency"] = (
            tuple(int(v) for v in rgb[0, 0]) if image.mode == "RGB" else 3
        )
    return image


def test_normalization_lut_matches_checkpoint_normalize():
    """The checkpoint rounds to float32 after each float64 step; scale and bias do not."""
    levels = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    for mean, std in (
        ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ):
        expected = _checkpoint_normalize(levels, mean, std).T
        assert np.array_equal(normalization_lut(mean, std).numpy(), expected)


def test_composite_matches_checkpoint_fill():
    """Same float32 operations as the checkpoint's numpy fill, so uint8 is bit-exact."""
    rng = np.random.default_rng(0)
    rgba = rng.integers(0, 256, (37, 45, 4), dtype=np.uint8)
    rgba[0, :, 3] = np.arange(45) * 5  # spread over alpha's whole range
    rgba[1, :, 3] = 255 - np.arange(45) * 5
    for config in (
        _K3_BACKGROUND,
        {**_K3_BACKGROUND, "chessboard_square_on_top_left": False},
        {"pattern": "white"},
        {"pattern": "gray"},
    ):
        ours = composite_transparent_bg(torch.from_numpy(rgba), config)
        assert np.array_equal(ours.numpy(), _checkpoint_fill(rgba, config)), config
    dropped = composite_transparent_bg(torch.from_numpy(rgba), None)
    assert np.array_equal(dropped.numpy(), rgba[..., :3])


@pytest.mark.parametrize(
    "mode",
    ["RGB", "RGBA", "L", "LA", "P", "P+trns", "1", "L+trns", "RGB+trns", "CMYK"],
)
def test_staged_pixels_resize_like_the_checkpoint(mode):
    """K3 resizes in the source mode and converts afterwards: staging may convert
    first only where that commutes (P and 1 resize nearest-neighbor)."""
    image = _source(mode)
    config = {"new_width": 29, "new_height": 23}
    size = (config["new_width"], config["new_height"])
    staged = to_chw_uint8(image, config).permute(1, 2, 0).numpy()
    # resize_rgb reproduces Image.resize on the staged RGB or RGBA pixels.
    resized = np.asarray(Image.fromarray(staged).resize(size, Image.Resampling.BICUBIC))
    assert np.array_equal(resized, _checkpoint_resize(image, size))


@pytest.mark.parametrize("patch_limit", [16, 16384])
def test_video_frames_match_checkpoint_image_preprocessing(patch_limit):
    """Each video frame goes through the checkpoint's image path, resized or not."""
    rng = np.random.default_rng(patch_limit)
    frames = rng.integers(0, 256, (4, 61, 47, 3), dtype=np.uint8)
    config = navit_resize_config(47, 61, 14, 2, patch_limit, 512, None)
    mean, std = (
        (0.48145466, 0.4578275, 0.40821073),
        (0.26862954, 0.26130258, 0.27577711),
    )
    size = (config["new_width"], config["new_height"])
    expected = []
    for frame in frames:
        pixels = np.asarray(
            Image.fromarray(frame).resize(size, Image.Resampling.BICUBIC)
        )
        pixels = np.pad(
            pixels, ((0, config["pad_height"]), (0, config["pad_width"]), (0, 0))
        )
        x = _checkpoint_normalize(pixels, mean, std)
        h, w = x.shape[:2]
        patches = x.reshape(h // 14, 14, w // 14, 14, 3).transpose(0, 2, 4, 1, 3)
        expected.append(patches.reshape(-1, 3, 14, 14))
    ours = _host_preprocess_frames(
        frames, config, lut=normalization_lut(mean, std), patch_size=14
    )
    assert np.array_equal(ours.numpy(), np.concatenate(expected))


class _Video:
    avg_fps = 2.0

    def __init__(self, frames):
        self._frames = frames
        self.frame_shape = frames.shape[1:3]

    def __len__(self):
        return len(self._frames)

    def get_frames_at(self, indices):
        return [self._frames[i] for i in indices]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_video_chunks_gather_in_the_transport_dtype(dtype):
    """Each chunk gathers from a normalization table cast once to the transport
    dtype, and holds the bits of the fp32 chunk cast afterwards."""
    video = _Video(
        np.random.default_rng(0).integers(0, 256, (6, 61, 47, 3), dtype=np.uint8)
    )
    media_proc_cfg = {
        "timestamp_mode": "hh:mm:ss.fff",
        "in_patch_limit_each_frame": 16384,
        "in_patch_limit_video": 1 << 20,
        "max_num_frames_each_video": None,
        "sample_fps": 2.0,
        "temporal_merge_kernel_size": 4,
    }
    config = SimpleNamespace(
        patch_size=14,
        merge_kernel_size=2,
        patch_limit_on_one_side=512,
        fixed_output_tokens=None,
        image_mean=(0.48145466, 0.4578275, 0.40821073),
        image_std=(0.26862954, 0.26130258, 0.27577711),
    )
    (plan,) = _admit_k3_videos([video], media_proc_cfg, slot_config=config)
    *_, expected = _preprocess_k3_video(video, media_proc_cfg, config, None, plan)

    lut_dtypes = []

    def recording_preprocess(frames, resize_config, *, lut, patch_size):
        lut_dtypes.append(lut.dtype)
        return _host_preprocess_frames(
            frames, resize_config, lut=lut, patch_size=patch_size
        )

    with patch.object(kimi_k3, "_host_preprocess_frames", recording_preprocess):
        *_, chunks = _preprocess_k3_video(video, media_proc_cfg, config, dtype, plan)

    assert len(chunks) == len(expected) == 2
    assert lut_dtypes == [dtype] * len(chunks)
    for (pixels, grid), (fp32_pixels, fp32_grid) in zip(chunks, expected):
        assert grid == fp32_grid and pixels.dtype == dtype
        assert torch.equal(
            pixels.view(torch.int16), fp32_pixels.to(dtype).view(torch.int16)
        )


def _natural_image(height: int, width: int) -> np.ndarray:
    """Deterministic natural-image-like content: gradients, hard edges,
    and high-frequency texture (the aliasing-sensitive case)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    base = (
        127
        + 60 * np.sin(2 * np.pi * xx / (width / 7.3))
        + 50 * np.cos(2 * np.pi * yy / (height / 5.1))
    )
    edges = 255.0 * ((xx // 9 + yy // 7) % 2)
    tex = 30.0 * np.sin(xx * 12.9898 + yy * 78.233)
    img = np.clip(0.55 * base + 0.30 * edges + 0.15 * (127 + tex), 0, 255)
    return np.stack(
        [img, np.roll(img, 13, axis=0), np.roll(img, 29, axis=1)], axis=-1
    ).astype(np.uint8)


def test_resize_matches_pil_bicubic_golden():
    """The GPU resize must reproduce the checkpoint processor's
    PIL.Image.resize(..., BICUBIC) downscale: PIL antialiases (kernel support
    scales with the ratio) and returns uint8. Without antialias=True the
    difference on textured content reaches tens of pixel levels."""
    arr = _natural_image(1200, 1600)
    for target_w, target_h in ((800, 600), (1120, 840)):
        golden = np.asarray(
            Image.fromarray(arr).resize((target_w, target_h), Image.Resampling.BICUBIC)
        ).astype(np.float32)

        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        ours = (
            _resize_bicubic_if_needed(x, target_h, target_w)
            .squeeze(0)
            .permute(1, 2, 0)
            .numpy()
        )

        diff = np.abs(ours - golden)
        # Integer pixel domain: everything within 1 level, most pixels exact.
        assert diff.max() <= 1.0, f"max |diff|={diff.max()} at {target_w}x{target_h}"
        assert (diff == 0).mean() > 0.7, f"bitwise ratio={(diff == 0).mean():.3f}"


def test_fill_transparent_bg_matches_checkpoint_composite():
    """Composite + truncation must match the checkpoint's numpy reference:
    alpha * rgb + (1 - alpha) * chessboard, then astype(np.uint8)."""
    cfg = {
        "pattern": "chessboard",
        "chessboard_square_size": 8,
        "chessboard_square_on_top_left": True,
        "chessboard_white_value": 255,
        "chessboard_gray_value": 180,
    }
    rgba = _natural_image(32, 40)
    alpha = ((np.mgrid[0:32, 0:40][0] * 6) % 256).astype(np.uint8)
    img = np.concatenate([rgba, alpha[..., None]], axis=-1)

    # Checkpoint reference (media_utils.fill_transparent_bg_with).
    bg = np.ones((32, 40, 3), dtype=np.uint8) * 255
    for y in range(0, 32, 8):
        for x0 in range(0, 40, 8):
            if (y // 8 + x0 // 8) % 2 == 1:
                bg[y : y + 8, x0 : x0 + 8] = 180
    a3 = np.stack([alpha.astype(np.float32) / 255.0] * 3, axis=2)
    golden = (a3 * img[:, :, :3] + (1 - a3) * bg).astype(np.uint8)

    x = torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0)
    ours = _fill_transparent_bg(x, cfg).squeeze(0).permute(1, 2, 0).numpy()
    assert np.array_equal(ours, golden.astype(np.float32))


def test_fill_transparent_bg_batch_matches_per_image():
    """Compositing a batch must be bitwise identical to per-image calls
    (the batched pipeline applies it to whole resize groups)."""
    torch.manual_seed(0)
    batch = torch.rand(3, 4, 8, 6) * 255.0
    cfg = {"pattern": "chessboard", "chessboard_square_size": 2}

    batched = _fill_transparent_bg(batch, cfg)
    per_image = torch.cat(
        [_fill_transparent_bg(batch[i : i + 1], cfg) for i in range(batch.shape[0])]
    )
    assert torch.equal(batched, per_image)


def test_fill_transparent_bg_rgb_passthrough_batch():
    batch = torch.rand(2, 3, 4, 4) * 255.0
    assert _fill_transparent_bg(batch, {"pattern": "white"}) is batch


def test_fill_transparent_bg_no_config_drops_alpha():
    batch = torch.rand(2, 4, 4, 4) * 255.0
    out = _fill_transparent_bg(batch, None)
    assert out.shape == (2, 3, 4, 4)
    assert torch.equal(out, batch[:, :3])


def _defer_gate(mode: str):
    """Bare object carrying only what _should_defer_gpu_preprocessing reads."""
    gate = type("_Gate", (), {})()
    gate._image_preprocess_mode = mode
    gate._feature_transport = SimpleNamespace(mm_feature_transport="cpu")
    gate._processor = SimpleNamespace(
        preprocess_config=SimpleNamespace(
            patch_size=14,
            merge_kernel_size=2,
            in_patch_limit=4096,
            patch_limit_on_one_side=64,
            fixed_output_tokens=None,
        )
    )
    gate._should_defer_gpu_preprocessing = (
        KimiK3ImageProcessor._should_defer_gpu_preprocessing.__get__(gate)
    )
    return gate


def test_explicit_modes_opt_out_of_deferral_that_auto_would_take():
    """mode != auto must short-circuit the deferral gate.

    The gate's own precondition is ``mm_feature_transport == "cpu"`` -- the
    exact transport a CPU run uses -- so under mode="cpu" it would otherwise
    win first and hand preprocessing to the vision-DP owner rank's GPU. The
    request would still preprocess on a GPU, just in the model process, and
    the mode would look like it had no effect.
    """
    images = [Image.fromarray(_natural_image(512, 512))]
    with mock.patch(
        "sglang.srt.multimodal.processors.kimi_k3.is_cuda", return_value=True
    ):
        # Same inputs, only the mode differs.
        assert _defer_gate("auto")._should_defer_gpu_preprocessing(images) is True
        assert _defer_gate("cpu")._should_defer_gpu_preprocessing(images) is False
        assert _defer_gate("gpu")._should_defer_gpu_preprocessing(images) is False


def test_unknown_mode_is_rejected():
    """A typo must fail loudly, not silently fall back to an arm."""
    with envs.SGLANG_K3_IMAGE_PREPROCESS_MODE.override("CPU "):
        assert _resolve_image_preprocess_mode() == "cpu"
    with envs.SGLANG_K3_IMAGE_PREPROCESS_MODE.override("cpu_only"):
        with pytest.raises(ValueError, match="must be one of"):
            _resolve_image_preprocess_mode()


def _use_gpu_probe(mode: str):
    probe = type("_Probe", (), {})()
    probe._image_preprocess_mode = mode
    probe._log_preprocess_backend = False
    probe._has_video = KimiK3GPUProcessorWrapper._has_video
    probe._use_gpu = KimiK3GPUProcessorWrapper._use_gpu.__get__(probe)
    return probe


def test_video_keeps_the_gpu_under_cpu_mode():
    """Video has no CPU preprocessing path.

    ``_cpu_call`` routes through the checkpoint's *image* processor, so
    sending a video item there would turn every video request into an error
    rather than a slower request. mode="cpu" must govern images only.
    """
    video = _KimiK3VisualItem(
        media_type="video",
        frames=(Image.fromarray(_natural_image(64, 64)),),
        source_index=0,
        in_patch_limit=1024,
    )
    image = Image.fromarray(_natural_image(64, 64))
    with mock.patch.object(kimi_k3, "is_cuda", return_value=True):
        assert _use_gpu_probe("cpu")._use_gpu([image]) is False
        assert _use_gpu_probe("cpu")._use_gpu([video]) is True
        # A mixed request still carries the video item.
        assert _use_gpu_probe("cpu")._use_gpu([image, video]) is True


_PREPROCESS_CONFIG = SimpleNamespace(
    patch_size=14,
    merge_kernel_size=2,
    in_patch_limit=16384,
    patch_limit_on_one_side=512,
    fixed_output_tokens=None,
)


def _budget_gate(budget_bytes):
    gate = type("_Gate", (), {})()
    gate._gpu_preprocess_budget_bytes = budget_bytes
    gate._gpu_preprocess_inflight_bytes = 0
    gate._gpu_preprocess_lock = threading.Lock()
    gate._log_preprocess_backend = False
    gate._processor = SimpleNamespace(preprocess_config=_PREPROCESS_CONFIG)
    gate._reserve = KimiK3ImageProcessor._reserve_gpu_preprocess.__get__(gate)
    gate._release = KimiK3ImageProcessor._release_gpu_preprocess.__get__(gate)
    return gate


def test_auto_budget_counts_concurrent_requests_and_never_waits():
    """The budget is shared by in-flight requests, not checked per request.

    Thirty-two processor workers can each hold a request that fits on its
    own; a per-request check would let all of them onto the GPU at once.
    A request that does not fit goes to the CPU immediately -- and so does
    one too big for the whole budget, which must not be let through alone.
    """
    big = _K3EncodedImage(b"", 8192, 8192, 3)
    one = _estimate_gpu_preprocess_bytes([big], _PREPROCESS_CONFIG)
    gate = _budget_gate(int(one * 1.5))

    first, held = gate._reserve([big])
    assert first is True and held == one
    second, held_second = gate._reserve([big])
    assert second is False and held_second == 0
    gate._release(held)
    third, held_third = gate._reserve([big])
    assert third is True
    gate._release(held_third)
    assert gate._gpu_preprocess_inflight_bytes == 0

    assert gate._reserve([big, big])[0] is False
    assert _budget_gate(None)._reserve([big]) == (None, 0)


def test_cpu_choice_never_defers_to_the_model_process_gpu():
    """use_gpu=False must bypass deferral even when the gate would defer.

    Deferral hands the image to the vision-DP owner rank's GPU, so a request
    the budget sent to the CPU would still preprocess on a GPU.
    """
    seen = {}

    def prepare_image_features(images, use_gpu=None):
        seen["images"], seen["use_gpu"] = images, use_gpu
        resize = dict(
            num_tokens=1, new_width=28, new_height=28, pad_width=0, pad_height=0
        )
        return [torch.zeros(4, 3)], [(8, 8)], [resize], [(1, 2, 2)]

    hf = SimpleNamespace(
        tokenizer=SimpleNamespace(encode=lambda text, **kwargs: []),
        image_processor=SimpleNamespace(),
        media_processor=SimpleNamespace(
            media_proc_cfg={
                **vars(_PREPROCESS_CONFIG),
                "image_mean": [0.5] * 3,
                "image_std": [0.5] * 3,
                "transparent_bg_config": None,
            }
        ),
    )
    config = SimpleNamespace(
        media_placeholder_token_id=42, to_dict=lambda: {"model_type": "kimi_k3"}
    )
    image = Image.new("RGB", (8, 8))
    entry = MediaArtifactInput(
        "sha256:" + "ab" * 32, "sha256:" + "cd" * 32, Modality.IMAGE, image
    )
    with (
        published_topology(
            role="tokenizer",
            mm_feature_transport="cpu",
            mm_process_config={},
            mm_processor_worker_num=0,
            mm_io_worker_num=1,
        ) as args,
        auto_image_preprocessing(),
    ):
        processor = KimiK3ImageProcessor(config, args, hf, transport_mode=None)
        try:
            with patch.object(kimi_k3, "is_cuda", return_value=True):
                [automatic] = processor.prepare_artifact_batch([entry])
                assert automatic.deferred is not None
                [artifact] = processor.prepare_artifact_batch(
                    [entry],
                    use_gpu=False,
                    processor=SimpleNamespace(
                        prepare_image_features=prepare_image_features
                    ),
                )
        finally:
            processor.shutdown()
    assert seen == {"images": [image], "use_gpu": False}
    assert artifact.deferred is None


def _oom_wrapper(oom_fallback: bool):
    calls = []

    def gpu_call(*_args):
        raise torch.OutOfMemoryError("CUDA out of memory")

    def cpu_call(text, images, original_input_ids=None, **kwargs):
        calls.append(images)
        return {"backend": "cpu"}

    w = type("_W", (), {})()
    w._image_preprocess_mode = "gpu"
    w._log_preprocess_backend = False
    w._oom_fallback = oom_fallback
    w._gpu_call, w._cpu_call = gpu_call, cpu_call
    w._has_video = KimiK3GPUProcessorWrapper._has_video
    for name in ("_use_gpu", "_can_retry_on_cpu", "_after_gpu_oom"):
        setattr(w, name, getattr(KimiK3GPUProcessorWrapper, name).__get__(w))
    w.__call__ = KimiK3GPUProcessorWrapper.__call__.__get__(w)
    return w, calls


def test_gpu_oom_is_redone_on_the_cpu_instead_of_failing():
    """A wrong budget must cost latency, not a 500.

    Decoded tensors (nvJPEG output) are handed to the CPU processor as PIL,
    the only image type it takes. Video has no CPU path, so it re-raises
    instead of failing later in a CPU-side error; so does a disabled switch.
    """
    chw = torch.zeros(3, 6, 4, dtype=torch.uint8)
    with (
        mock.patch.object(kimi_k3, "is_cuda", return_value=True),
        mock.patch("torch.cuda.empty_cache"),
    ):
        wrapper, calls = _oom_wrapper(oom_fallback=True)
        assert wrapper.__call__(text="t", images=[chw]) == {"backend": "cpu"}
        [[retried]] = calls
        assert isinstance(retried, Image.Image) and retried.size == (4, 6)

        off, _ = _oom_wrapper(oom_fallback=False)
        with pytest.raises(torch.OutOfMemoryError):
            off.__call__(text="t", images=[chw])

        video = _KimiK3VisualItem(
            media_type="video", frames=(chw,), source_index=0, in_patch_limit=1024
        )
        with pytest.raises(torch.OutOfMemoryError):
            _oom_wrapper(oom_fallback=True)[0].__call__(text="t", images=[video])


def test_header_probe_reads_geometry_and_rejects_garbage():
    buf = io.BytesIO()
    Image.new("RGBA", (37, 23)).save(buf, format="PNG")
    assert _probe_encoded_image(buf.getvalue()) == _K3EncodedImage(
        buf.getvalue(), 37, 23, 4
    )
    # Undecodable input must fall back to the regular decode path, which owns
    # the client-facing error, rather than fail here.
    assert _probe_encoded_image(b"not an image") is None


_GIB = 1 << 30


def _allocator_stats(*, reserved: int, allocated: int, inactive_split: int) -> dict:
    return {
        "reserved_bytes.all.current": reserved,
        "allocated_bytes.all.current": allocated,
        "inactive_split_bytes.all.current": inactive_split,
    }


@pytest.mark.parametrize(
    "stats, released",
    [
        # An idle tokenizer still holding an earlier request's preprocessing peak.
        (_allocator_stats(reserved=27 * _GIB, allocated=0, inactive_split=0), True),
        # Above the threshold.
        (_allocator_stats(reserved=3 * _GIB // 4, allocated=0, inactive_split=0), True),
        # A small leftover is kept for the next request.
        (_allocator_stats(reserved=_GIB // 4, allocated=0, inactive_split=0), False),
        # The free bytes share segments with a feature still waiting for
        # dispatch, so empty_cache could not return them anyway.
        (
            _allocator_stats(
                reserved=4 * _GIB, allocated=_GIB // 4, inactive_split=7 * _GIB // 2
            ),
            False,
        ),
    ],
)
def test_preprocess_cache_release_counts_only_returnable_memory(stats, released):
    """Release only when more than the threshold could go back to the driver.

    Counting free bytes inside segments that a live tensor still pins would
    call empty_cache on every request without returning anything.
    """
    with (
        mock.patch("torch.cuda.is_initialized", return_value=True),
        mock.patch("torch.cuda.memory_stats", return_value=stats),
        mock.patch("torch.cuda.memory_reserved", return_value=0),
        mock.patch("torch.cuda.empty_cache") as empty_cache,
    ):
        _release_preprocess_cache(threshold_bytes=_GIB // 2)
    assert empty_cache.called is released


def test_preprocess_cache_release_skips_a_process_without_cuda():
    """Every Kimi-K3 multimodal request runs the release, also in a tokenizer
    that never initialized CUDA (CPU preprocessing, CPU-only hosts)."""
    if torch.cuda.is_initialized():
        pytest.skip("needs a process that has not initialized CUDA")
    _release_preprocess_cache(threshold_bytes=0)
    assert not torch.cuda.is_initialized()


_PROBE_RELEASE_THRESHOLD_BYTES = 123


def _release_order_probe(events: list, *, cache_enabled: bool):
    """Bare object carrying only what process_mm_data_async reads."""
    probe = type("_Probe", (), {})()
    probe._preprocess_release_threshold_bytes = _PROBE_RELEASE_THRESHOLD_BYTES
    probe.mm_tokens = SimpleNamespace(image_token="<|media_pad|>", image_token_id=7)
    probe.mm_preprocess_cache = SimpleNamespace(enabled=cache_enabled)
    probe.reject_caller_image_identity = lambda image_data, request_obj: None
    probe.count_image_placeholders = lambda text, token_id: 1
    probe._is_preprocessed_input = lambda item: False

    async def preprocess(*args, **kwargs):
        events.append("preprocess")
        return []

    probe.prepare_media_artifacts = preprocess
    probe._process_mm_data_uncached = preprocess
    probe.compose_request = lambda input_text, artifacts: artifacts
    return KimiK3ImageProcessor.process_mm_data_async.__get__(probe)


@pytest.mark.parametrize("cache_enabled", [True, False])
def test_request_releases_preprocess_cache_around_its_preprocessing(cache_enabled):
    """The tokenizer must not keep a request's preprocessing peak on the GPU.

    The release after preprocessing returns the request's own scratch; the one
    before returns features of earlier requests that stayed on the GPU until
    dispatch, which this request's allocations would otherwise reuse and pin.
    Both pass the threshold the processor read at construction.
    """
    events = []
    process = _release_order_probe(events, cache_enabled=cache_enabled)
    request = SimpleNamespace(audio_data=None, video_data=None, mm_content_hashes=None)
    with mock.patch(
        "sglang.srt.multimodal.processors.kimi_k3._release_preprocess_cache",
        side_effect=lambda *, threshold_bytes: events.append(
            ("release", threshold_bytes)
        ),
    ):
        asyncio.run(process(["image"], "<|media_pad|>", request))
    release = ("release", _PROBE_RELEASE_THRESHOLD_BYTES)
    assert events == [release, "preprocess", release]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
