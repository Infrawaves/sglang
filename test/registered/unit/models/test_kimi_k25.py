"""CPU coverage for Kimi-K2.5/K2.7 encoder-DP wiring."""

import asyncio
import base64
import contextlib
import functools
import io
import math
import pickle
import tempfile
import threading
import time
import weakref
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sglang.srt.configs.kimi_k3 import KimiK3Config, KimiK31Config
from sglang.srt.disaggregation.encoder.preprocessor import EncoderPreprocessor
from sglang.srt.disaggregation.encoder.receiver import (
    EmbeddingData,
    _aggregate_embedding_part,
)
from sglang.srt.disaggregation.encoder.server import _build_mm_aux_data
from sglang.srt.managers.mm_utils import pad_mm_tokens
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.models.kimi_k3 import (
    KimiK3ForConditionalGeneration,
    KimiK31ForConditionalGeneration,
)
from sglang.srt.models.kimi_k3_vl import Learnable2DInterpPosEmbDividedFixed
from sglang.srt.models.kimi_k25 import (
    KimiK25ForConditionalGeneration,
    mm_projection_auto,
)
from sglang.srt.models.kimi_vl_moonvit import tpool_patch_merger
from sglang.srt.multimodal.cache import (
    MultimodalPreprocessCache,
    build_processor_fingerprint,
    resolve_multimodal_item_hash,
    snapshot_media,
)
from sglang.srt.multimodal.encoder_preprocessing import LOCAL_PREPROCESSED_KEY
from sglang.srt.multimodal.kimi_k3_image_processing import (
    DEFERRED_PREPROCESSING_KEY,
    DEFERRED_PREPROCESSING_VERSION,
    FLOAT_PREPROCESSING_VERSION,
    KimiK3DeferredPreprocessing,
    prepare_kimi_k3_encoder_inputs,
    to_chw_uint8,
)
from sglang.srt.multimodal.media_artifacts.kimi_k3 import (
    KimiK3ImagePreprocessArtifact,
    KimiK3PreprocessConfig,
    KimiK3ResizeConfig,
)
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.mm_utils import (
    get_dp_encoder_lb_assignment,
    run_dp_sharded_mrope_vision_model,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    MultimodalSpecialTokens,
)
from sglang.srt.multimodal.processors.hash_executor import MultimodalHashExecutor
from sglang.srt.multimodal.processors.kimi_common import (
    KimiGridMMDataMixin,
    kimi_image_identity,
    unwrap_kimi_images,
)
from sglang.srt.multimodal.processors.kimi_k3 import (
    KimiK3GPUProcessorWrapper,
    KimiK3ImageProcessor,
    _expand_k3_image_prompt_text,
    _expand_k3_image_prompt_token_ids,
    _expand_k3_visual_prompt_token_ids,
    _gpu_preprocess_k3_visual_items,
    _KimiK3VisualItem,
    _plan_k3_slot_video,
    _split_k3_video,
)
from sglang.srt.multimodal.processors.kimi_k25 import (
    KimiGPUProcessorWrapper,
    KimiK2_5VLImageProcessor,
    _ensure_chw_rgb,
    _expand_image_token_ids,
    _get_image_dimensions,
    _gpu_preprocess_images,
    _grid_thw_from_resize_config,
    _process_single_image,
    _resize_bicubic_if_needed,
    _resize_images_by_source_shape,
    navit_resize_config,
    normalize_and_patchify,
)
from sglang.srt.multimodal.transport.cuda_ipc import (
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
    CudaIpcTensorTransportProxy,
)
from sglang.srt.multimodal.transport.feature_transport import (
    MultimodalFeatureTransport,
)
from sglang.srt.runtime_context import get_context, get_parallel, publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.serialization import safe_pickle_loads
from sglang.srt.utils.video_decoder import VideoDecoderWrapper
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _MoonViT3dTower:
    device = torch.device("cpu")
    merge_kernel_size = (2, 2)

    def __init__(self):
        self.config = SimpleNamespace(hidden_size=2)
        self.patch_embed = SimpleNamespace(
            proj=SimpleNamespace(weight=torch.empty(1, dtype=torch.float32))
        )
        self.grid_thws = None

    def __call__(self, pixel_values, grid_thws):
        self.grid_thws = grid_thws
        # MoonViT3d returns a list of [tokens, merge_area, hidden] tensors.
        return [pixel_values.reshape(-1, 4, pixel_values.shape[-1])]


class _Projector:
    def __call__(self, image_embeds):
        return image_embeds


def _image_item(feature, grid_thw):
    return MultimodalDataItem(
        modality=Modality.IMAGE,
        offsets=[(0, 1)],
        feature=feature,
        model_specific_data={"image_grid_thw": torch.tensor(grid_thw)},
    )


def test_kimi_gpu_preprocess_batches_only_source_compatible_images():
    torch.manual_seed(0)
    indexed_images = [
        (0, torch.randint(0, 256, (3, 32, 24), dtype=torch.uint8)),
        (1, torch.randint(0, 256, (3, 32, 24), dtype=torch.uint8)),
        (2, torch.randint(0, 256, (3, 28, 20), dtype=torch.uint8)),
    ]
    expected = [
        _resize_bicubic_if_needed(image.unsqueeze(0), 16, 12)
        for _, image in indexed_images
    ]
    real_interpolate = F.interpolate
    input_shapes = []

    def record_interpolate(image, *args, **kwargs):
        input_shapes.append(tuple(image.shape))
        return real_interpolate(image, *args, **kwargs)

    with patch(
        "sglang.srt.multimodal.processors.kimi_k25.F.interpolate",
        side_effect=record_interpolate,
    ):
        actual = _resize_images_by_source_shape(indexed_images, 16, 12)

    assert input_shapes == [(2, 3, 32, 24), (1, 3, 28, 20)]
    assert len(actual) == len(expected)
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference)


def test_kimi_gpu_preprocess_group_batching_matches_the_single_image_path():
    # The batched branch frees its intermediate resize list before patchify, so
    # nothing may read that list afterwards and every image must still land on
    # its own original index. Mixed target sizes make the indices inside one
    # group non-contiguous, which a same-size-only batch cannot expose.
    torch.manual_seed(0)
    patch_size = 4
    wide = {"new_height": 16, "new_width": 12, "pad_height": 0, "pad_width": 0}
    tall = {"new_height": 8, "new_width": 8, "pad_height": 0, "pad_width": 0}
    # Alternating configs put indices {0, 2} in one group and {1, 3} in the other.
    resize_configs = [wide, tall, wide, tall]
    images = [
        torch.randint(0, 256, (3, 32, 24), dtype=torch.uint8) for _ in resize_configs
    ]
    image_scale = torch.full((1, 3, 1, 1), 1.0 / 255.0)
    image_bias = torch.zeros(1, 3, 1, 1)
    identity_to_chw = lambda image: image  # noqa: E731 - CPU test, no .cuda()

    pixel_values, grid_thws = _gpu_preprocess_images(
        images,
        resize_configs,
        image_scale,
        image_bias,
        patch_size,
        to_chw=identity_to_chw,
    )

    expected_grids = [
        (1, config["new_height"] // patch_size, config["new_width"] // patch_size)
        for config in resize_configs
    ]
    assert [tuple(row.tolist()) for row in grid_thws] == expected_grids
    patch_counts = [grid[1] * grid[2] for grid in expected_grids]
    assert pixel_values.shape[0] == sum(patch_counts)

    # Each image's slice must equal what the one-image-per-group branch produces
    # for that same image. A lost or shifted index silently returns another
    # image's features instead of raising.
    offset = 0
    for image, config, count in zip(images, resize_configs, patch_counts):
        reference = _process_single_image(
            image,
            config,
            image_scale,
            image_bias,
            patch_size,
            to_chw=identity_to_chw,
        )
        torch.testing.assert_close(pixel_values[offset : offset + count], reference)
        offset += count


def test_kimi_gpu_preprocess_frees_the_uint8_sources_before_patchify():
    # to_chw makes a device copy of each source. For a large source that copy
    # outweighs the resized image, so both branches must drop it once the
    # resize is done instead of holding it across patchify. post_resize runs
    # after the resize and before patchify, so every source copied so far must
    # already be gone there. One image per group exercises the single-image
    # branch; two share a group and exercise the batched one.
    patch_size = 4
    small = {"new_height": 8, "new_width": 8, "pad_height": 0, "pad_width": 0}
    large = {"new_height": 16, "new_width": 12, "pad_height": 0, "pad_width": 0}
    resize_configs = [small, large, large]
    images = [
        torch.randint(0, 256, (3, 32, 24), dtype=torch.uint8) for _ in resize_configs
    ]
    sources = []

    def copying_to_chw(image):
        source = image.clone()
        sources.append(weakref.ref(source))
        return source

    live_at_post_resize = []

    def probe(x):
        live_at_post_resize.append(sum(ref() is not None for ref in sources))
        return x

    _gpu_preprocess_images(
        images,
        resize_configs,
        torch.full((1, 3, 1, 1), 1.0 / 255.0),
        torch.zeros(1, 3, 1, 1),
        patch_size,
        to_chw=copying_to_chw,
        post_resize=probe,
    )

    assert len(sources) == len(images)
    assert live_at_post_resize and all(n == 0 for n in live_at_post_resize)


@pytest.mark.parametrize("chunk", [1, 2, None])
def test_kimi_gpu_preprocess_streamed_group_matches_the_single_image_path(chunk):
    # The batched branch now resizes and patchifies a group in chunks written
    # into one preallocated output. Every chunk size must give exactly what the
    # one-image path gives, with each image on its own index. Two source sizes
    # share one target group, and RGBA sources only become RGB in post_resize,
    # so the output's channel count is unknown until the first chunk ran.
    torch.manual_seed(0)
    patch_size = 4
    config = {"new_height": 16, "new_width": 12, "pad_height": 4, "pad_width": 4}
    images = [
        torch.randint(0, 256, (4, 32, 24), dtype=torch.uint8),
        torch.randint(0, 256, (4, 28, 20), dtype=torch.uint8),
        torch.randint(0, 256, (4, 32, 24), dtype=torch.uint8),
        torch.randint(0, 256, (4, 16, 12), dtype=torch.uint8),
        torch.randint(0, 256, (4, 32, 24), dtype=torch.uint8),
        torch.randint(0, 256, (4, 28, 20), dtype=torch.uint8),
        torch.randint(0, 256, (4, 32, 24), dtype=torch.uint8),
    ]
    resize_configs = [config] * len(images)
    image_scale = torch.full((1, 3, 1, 1), 1.0 / 255.0)
    image_bias = torch.full((1, 3, 1, 1), -0.5)
    identity_to_chw = lambda image: image  # noqa: E731 - CPU test, no .cuda()
    drop_alpha = lambda x: x[:, :3]  # noqa: E731 - RGBA -> RGB like K3

    batch_sizes = []
    real_patchify = normalize_and_patchify

    def record_patchify(x, *args, **kwargs):
        batch_sizes.append(x.shape[0])
        return real_patchify(x, *args, **kwargs)

    # None leaves the CPU default: the whole group in one chunk.
    chunk_patch = (
        patch(
            "sglang.srt.multimodal.processors.kimi_k25._group_chunk_size",
            return_value=chunk,
        )
        if chunk is not None
        else contextlib.nullcontext()
    )
    with (
        chunk_patch,
        patch(
            "sglang.srt.multimodal.processors.kimi_k25.normalize_and_patchify",
            side_effect=record_patchify,
        ),
    ):
        pixel_values, grid_thws = _gpu_preprocess_images(
            images,
            resize_configs,
            image_scale,
            image_bias,
            patch_size,
            to_chw=identity_to_chw,
            post_resize=drop_alpha,
        )

    if chunk is not None:
        assert max(batch_sizes) <= chunk
    assert sum(batch_sizes) == len(images)
    count = (20 // patch_size) * (16 // patch_size)
    assert pixel_values.shape[0] == count * len(images)
    offset = 0
    for image in images:
        reference = _process_single_image(
            image,
            config,
            image_scale,
            image_bias,
            patch_size,
            to_chw=identity_to_chw,
            post_resize=drop_alpha,
        )
        assert torch.equal(pixel_values[offset : offset + count], reference)
        offset += count


def test_kimi_gpu_preprocess_per_image_matches_the_packed_block_without_copying():
    # per_image must be a pure repackaging of the same features: equal values in
    # the same order, and no extra copy. The packed path keeps every group's
    # patchify output alive while torch.cat builds a full duplicate; the
    # per-image path hands back tensors that still index into their own group's
    # output, so same-group images keep sharing one storage.
    torch.manual_seed(0)
    patch_size = 4
    wide = {"new_height": 16, "new_width": 12, "pad_height": 0, "pad_width": 0}
    tall = {"new_height": 8, "new_width": 8, "pad_height": 0, "pad_width": 0}
    resize_configs = [wide, tall, wide, tall]
    images = [
        torch.randint(0, 256, (3, 32, 24), dtype=torch.uint8) for _ in resize_configs
    ]
    image_scale = torch.full((1, 3, 1, 1), 1.0 / 255.0)
    image_bias = torch.zeros(1, 3, 1, 1)
    identity_to_chw = lambda image: image  # noqa: E731 - CPU test, no .cuda()
    call = functools.partial(
        _gpu_preprocess_images,
        images,
        resize_configs,
        image_scale,
        image_bias,
        patch_size,
        to_chw=identity_to_chw,
    )

    packed, packed_grids = call()
    per_image, per_image_grids = call(per_image=True)

    torch.testing.assert_close(packed_grids, per_image_grids)
    patch_counts = [row[1] * row[2] for row in per_image_grids.tolist()]
    assert [feature.shape[0] for feature in per_image] == patch_counts
    offset = 0
    for feature, count in zip(per_image, patch_counts):
        torch.testing.assert_close(feature, packed[offset : offset + count])
        offset += count

    # Indices 0/2 share the `wide` group and 1/3 share `tall`. Same group means
    # one patchify output, so a reintroduced clone() or cat would break this.
    storage_of = lambda t: t.untyped_storage().data_ptr()  # noqa: E731
    assert storage_of(per_image[0]) == storage_of(per_image[2])
    assert storage_of(per_image[1]) == storage_of(per_image[3])
    assert storage_of(per_image[0]) != storage_of(per_image[1])


def test_kimi_gpu_preprocess_output_dtype_applies_to_both_group_branches():
    # _gpu_preprocess_images has two branches: one image in a target group goes
    # through _process_single_image, several go through the batched path. A cast
    # added to only one leaves the other at the wider dtype, and then the packed
    # torch.cat promotes everything back -- the saving disappears with no error.
    # `tall` has one member and `wide` has three, so both branches run here.
    torch.manual_seed(0)
    patch_size = 4
    wide = {"new_height": 16, "new_width": 12, "pad_height": 0, "pad_width": 0}
    tall = {"new_height": 8, "new_width": 8, "pad_height": 0, "pad_width": 0}
    resize_configs = [wide, tall, wide, wide]
    images = [
        torch.randint(0, 256, (3, 32, 24), dtype=torch.uint8) for _ in resize_configs
    ]
    image_scale = torch.full((1, 3, 1, 1), 1.0 / 255.0)
    image_bias = torch.zeros(1, 3, 1, 1)
    identity_to_chw = lambda image: image  # noqa: E731 - CPU test, no .cuda()
    call = functools.partial(
        _gpu_preprocess_images,
        images,
        resize_configs,
        image_scale,
        image_bias,
        patch_size,
        to_chw=identity_to_chw,
    )

    reference, _ = call(per_image=True)
    narrow, _ = call(per_image=True, output_dtype=torch.bfloat16)
    packed, _ = call(output_dtype=torch.bfloat16)

    assert [feature.dtype for feature in reference] == [torch.float32] * 4
    assert [feature.dtype for feature in narrow] == [torch.bfloat16] * 4
    # The packed path must not promote, which it would if either branch skipped
    # the cast.
    assert packed.dtype == torch.bfloat16

    # Cast after patchify, not before: the normalize affine still runs in the
    # resize dtype, so the result is bit-identical to casting the fp32 output.
    # Casting the patchify *input* instead would move the low bits.
    for feature, expected in zip(narrow, reference):
        assert torch.equal(feature, expected.to(torch.bfloat16))


def test_kimi_gpu_preprocess_per_image_is_empty_for_no_images():
    # The packed path returns a zero-row tensor here; the list contract has to
    # return an empty list instead of that tensor.
    image_scale = torch.full((1, 3, 1, 1), 1.0 / 255.0)
    image_bias = torch.zeros(1, 3, 1, 1)

    features, grid_thws = _gpu_preprocess_images(
        [], [], image_scale, image_bias, 4, per_image=True
    )

    assert features == []
    assert grid_thws.shape == (0, 3)


def test_kimi_resize_tracks_the_checkpoint_processors_pil_bicubic():
    # Plain F.interpolate skips PIL's implicit antialiasing on downscale and
    # drifts far outside 8-bit rounding; photo-like content, not pure noise.
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
    plane = np.clip(
        128
        + 90 * np.sin(xx / 40) * np.cos(yy / 55)
        + 40 * ((xx // 37 + yy // 41) % 2)
        + rng.normal(0, 6, (512, 512)),
        0,
        255,
    )
    array = np.stack([plane, np.roll(plane, 7, 0), np.roll(plane, 13, 1)], -1).astype(
        np.uint8
    )
    pil = torch.from_numpy(
        np.asarray(Image.fromarray(array).resize((252, 252), Image.BICUBIC)).astype(
            np.float32
        )
    ).permute(2, 0, 1)
    source = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)

    resized = _resize_bicubic_if_needed(source, 252, 252)

    assert resized.shape == (1, 3, 252, 252)
    torch.testing.assert_close(resized, resized.round())
    assert resized.min() >= 0.0 and resized.max() <= 255.0
    # Within a couple of 8-bit levels of PIL; the non-antialiased resize is off
    # by an order of magnitude more, which is the regression this guards.
    assert (resized[0] - pil).abs().max() <= 4.0
    naive = F.interpolate(
        source.float(), size=(252, 252), mode="bicubic", align_corners=False
    )
    assert (naive[0] - pil).abs().max() > 20.0


def test_kimi_resize_is_a_dtype_only_cast_when_already_at_target():
    image = torch.randint(0, 256, (1, 3, 16, 12), dtype=torch.uint8)

    resized = _resize_bicubic_if_needed(image, 16, 12)

    assert resized.dtype == torch.float32
    torch.testing.assert_close(resized, image.float())


def test_kimi_expands_one_placeholder_per_image_from_existing_ids():
    # 7 is the placeholder; the two images claim 3 and 2 tokens.
    input_ids = [1, 7, 2, 7, 3]

    expanded = _expand_image_token_ids(
        input_ids, image_token_id=7, image_token_counts=[3, 2]
    )

    assert expanded.tolist() == [[1, 7, 7, 7, 2, 7, 7, 3]]


def test_kimi_expansion_rejects_a_placeholder_count_mismatch():
    with pytest.raises(ValueError, match="placeholder"):
        _expand_image_token_ids([1, 7, 2], image_token_id=7, image_token_counts=[3, 2])


def test_kimi_expansion_matches_the_base_retokenize_avoidance_rebuild():
    # preserve_processor_input_ids skips the base rebuild, which is only safe
    # while both produce the same sequence. Reference is the original loop.
    def reference(original_ids, counts, placeholder):
        rebuilt, next_image = [], 0
        for token_id in original_ids:
            if token_id == placeholder:
                rebuilt.extend([placeholder] * counts[next_image])
                next_image += 1
            else:
                rebuilt.append(token_id)
        return rebuilt

    rng = np.random.default_rng(0)
    for n_images in (1, 3, 8):
        # Placeholder 7 is below the random range, so only the inserted
        # positions count as placeholders.
        ids = rng.integers(100, 5000, 400).tolist()
        for slot in range(n_images):
            ids.insert(slot * 37 + 5, 7)
        counts = rng.integers(1, 400, n_images).tolist()
        expected = reference(ids, counts, 7)

        assert BaseMultimodalProcessor._expand_input_ids(ids, counts, 7) == expected
        wrapper = _expand_image_token_ids(
            ids, image_token_id=7, image_token_counts=counts
        )
        assert wrapper.flatten().tolist() == expected


def test_kimi_cpu_fallback_keeps_the_request_tokens():
    # preserve_processor_input_ids disables the base rebuild on every path.
    hf_processor = Mock()
    hf_processor.media_processor.media_tokens_calculator = Mock(return_value=3)
    hf_processor.return_value = {"input_ids": torch.tensor([[99, 99, 99]])}

    wrapper = KimiGPUProcessorWrapper.__new__(KimiGPUProcessorWrapper)
    wrapper._hf_processor = hf_processor
    wrapper._image_token = "<|media_pad|>"
    wrapper._image_token_id = 7

    out = wrapper._cpu_call(
        "a<|media_pad|>b", ["img"], original_input_ids=[1, 7, 2], medias=None
    )

    # Not the [99, 99, 99] the HF processor returned.
    assert out["input_ids"].flatten().tolist() == [1, 7, 7, 7, 2]


def test_kimi_cpu_device_runs_the_checkpoint_processor_on_a_gpu_host():
    """A retry with device="cpu" takes the checkpoint processor, with GPU-decoded pixels as PIL."""
    hf_processor = Mock()
    hf_processor.media_processor.media_tokens_calculator = Mock(return_value=3)
    hf_processor.return_value = {"input_ids": torch.tensor([[99, 99, 99]])}
    wrapper = KimiGPUProcessorWrapper.__new__(KimiGPUProcessorWrapper)
    wrapper._hf_processor = hf_processor
    wrapper._image_token = "<|media_pad|>"
    wrapper._image_token_id = 7
    image = torch.arange(3 * 4 * 2, dtype=torch.uint8).reshape(3, 4, 2)

    with (
        patch("sglang.srt.multimodal.processors.kimi_k25.is_cuda", return_value=True),
        patch.object(wrapper, "_gpu_call", side_effect=AssertionError("GPU path")),
    ):
        out = wrapper(
            text=["a<|media_pad|>b"],
            images=[image],
            sglang_original_input_ids=[1, 7, 2],
            device="cpu",
        )

    (media,) = hf_processor.call_args.kwargs["medias"]
    assert isinstance(media["image"], Image.Image)
    assert np.array_equal(np.array(media["image"]), image.permute(1, 2, 0).numpy())
    assert out["input_ids"].flatten().tolist() == [1, 7, 7, 7, 2]


def test_kimi_cpu_fallback_falls_back_to_the_hf_tokens_without_request_ids():
    hf_processor = Mock()
    hf_processor.media_processor.media_tokens_calculator = Mock(return_value=3)
    hf_processor.return_value = {"input_ids": torch.tensor([[99, 99, 99]])}

    wrapper = KimiGPUProcessorWrapper.__new__(KimiGPUProcessorWrapper)
    wrapper._hf_processor = hf_processor
    wrapper._image_token = "<|media_pad|>"
    wrapper._image_token_id = 7

    out = wrapper._cpu_call("a<|media_pad|>b", ["img"], medias=None)

    assert out["input_ids"].flatten().tolist() == [99, 99, 99]


def test_kimi_refuses_already_normalized_float_pixels():
    with pytest.raises(ValueError, match="uint8"):
        _ensure_chw_rgb(torch.rand(3, 8, 8))


def test_kimi_placeholder_count_only_reads_real_token_ids():
    count = KimiGridMMDataMixin.count_image_placeholders

    assert count([1, 7, 2, 7], 7) == 2
    assert count(torch.tensor([[1, 7, 2]]), 7) == 1
    assert count([1, 2, 3], 7) == 0
    # A prompt string carries no token IDs, so the caller must not take the
    # tokenized fast path.
    assert count("<|media_pad|>", 7) is None


def test_kimi_single_frame_pool_matches_the_temporal_mean():
    torch.manual_seed(0)
    x = torch.randn(1 * 4 * 4, 8)
    grid_thws = torch.tensor([[1, 4, 4]])

    (merged,) = tpool_patch_merger(x, grid_thws)

    # t == 1 skips the mean; it must stay bit-identical to averaging one frame.
    reference = (
        x.view(1, 2, 2, 2, 2, 8).permute(0, 1, 3, 2, 4, 5).contiguous().mean(dim=0)
    )
    assert torch.equal(merged, reference.view(4, 4, 8))


def test_kimi_multi_frame_pool_still_averages_across_frames():
    torch.manual_seed(0)
    x = torch.randn(3 * 4 * 4, 8)
    grid_thws = torch.tensor([[3, 4, 4]])

    (merged,) = tpool_patch_merger(x, grid_thws)

    reference = (
        x.view(3, 2, 2, 2, 2, 8).permute(0, 1, 3, 2, 4, 5).contiguous().mean(dim=0)
    )
    assert merged.shape == (4, 4, 8)
    torch.testing.assert_close(merged, reference.view(4, 4, 8))


class _IdentityProjector(nn.Module):
    """Stands in for K2VLMultiModalProjector, which is never None in production."""

    def __init__(self):
        super().__init__()
        self.seen = None

    def forward(self, x):
        self.seen = x
        return x


def test_kimi_projection_returns_one_flattened_feature_tensor():
    torch.manual_seed(0)
    per_image = [torch.randn(4, 2, 8), torch.randn(6, 2, 8)]

    packed = mm_projection_auto(_IdentityProjector(), per_image)

    assert packed.shape == (20, 8)
    torch.testing.assert_close(packed, torch.cat(per_image, dim=0).reshape(-1, 8))


def test_kimi_projection_does_not_copy_a_single_image():
    single = torch.randn(4, 2, 8)
    projector = _IdentityProjector()

    packed = mm_projection_auto(projector, [single])

    # The projector must receive the tensor itself, not a one-element cat of it.
    assert projector.seen.data_ptr() == single.data_ptr()
    assert packed.data_ptr() == single.data_ptr()


def test_dp_helper_supports_moonvit3d_packed_embeddings_on_tp1():
    tower = _MoonViT3dTower()
    pixel_values = torch.randn(4, 2)

    # The IPC consumer count asks for the *configured* TP size (matching
    # MmItemMemoryPool.try_to_recycle), so the double publishes one too.
    with (
        get_context().override_server_args(tp_size=1),
        get_parallel().override(tp_size=1, tp_rank=0, attn_tp_size=1, attn_tp_rank=0),
    ):
        output = run_dp_sharded_mrope_vision_model(
            tower, pixel_values, [[1, 2, 2]], rope_type="rope_2d_packed"
        )

    assert torch.equal(output, pixel_values.reshape(1, 4, 2))
    assert torch.equal(tower.grid_thws, torch.tensor([[1, 2, 2]]))


def test_dp_helper_can_lazily_load_kimi_features_on_tp1():
    tower = _MoonViT3dTower()
    pixel_values = torch.randn(4, 2)
    loader = Mock(return_value=pixel_values)

    # The IPC consumer count asks for the *configured* TP size (matching
    # MmItemMemoryPool.try_to_recycle), so the double publishes one too.
    with (
        get_context().override_server_args(tp_size=1),
        get_parallel().override(tp_size=1, tp_rank=0, attn_tp_size=1, attn_tp_rank=0),
    ):
        output = run_dp_sharded_mrope_vision_model(
            tower,
            None,
            [[1, 2, 2]],
            rope_type="rope_2d_packed",
            load_local_pixel_values=loader,
            pixel_values_device=pixel_values.device,
            pixel_values_dtype=pixel_values.dtype,
        )

    assert torch.equal(output, pixel_values.reshape(1, 4, 2))
    loader.assert_called_once_with([0])


def test_dp_helper_uses_config_hidden_size_for_empty_moonvit3d_rank():
    # Single image, so this empty rank takes the broadcast fast path: the
    # buffer it allocates is shaped from config.hidden_size, then filled by
    # the owner rank.
    owner_embedding = torch.arange(8, dtype=torch.float32).reshape(1, 4, 2)
    broadcast_src = []

    class _GatherGroup:
        def all_gather(self, tensor, dim):
            return torch.cat([torch.ones_like(tensor), tensor], dim=dim)

        def broadcast(self, tensor, src):
            broadcast_src.append(src)
            tensor.copy_(owner_embedding)
            return tensor

    tower = _MoonViT3dTower()
    parallel = SimpleNamespace(
        attn_tp_size=2,
        attn_tp_rank=1,
        attn_tp_group=_GatherGroup(),
    )

    with patch("sglang.srt.multimodal.mm_utils.get_parallel", return_value=parallel):
        output = run_dp_sharded_mrope_vision_model(
            tower,
            torch.randn(4, 2),
            [[1, 2, 2]],
            rope_type="rope_2d_packed",
        )

    assert output.shape == (1, 4, 2)
    assert torch.equal(output, owner_embedding)
    assert broadcast_src == [0]
    assert tower.grid_thws is None


def test_dp_helper_broadcasts_a_single_image_from_its_owner_rank():
    broadcast_src = []

    class _GatherGroup:
        def all_gather(self, tensor, dim):
            raise AssertionError("a single image must not reach the all-gather")

        def broadcast(self, tensor, src):
            broadcast_src.append(src)
            return tensor

    tower = _MoonViT3dTower()
    pixel_values = torch.randn(4, 2)
    parallel = SimpleNamespace(
        attn_tp_size=2,
        attn_tp_rank=0,
        attn_tp_group=_GatherGroup(),
    )

    with patch("sglang.srt.multimodal.mm_utils.get_parallel", return_value=parallel):
        output = run_dp_sharded_mrope_vision_model(
            tower,
            pixel_values,
            [[1, 2, 2]],
            rope_type="rope_2d_packed",
        )

    assert torch.equal(output, pixel_values.reshape(1, 4, 2))
    assert broadcast_src == [0]


def test_dp_helper_lazily_loads_only_its_local_image_shard():
    class _GatherGroup:
        def all_gather(self, tensor, dim):
            # Rank one's embedding is irrelevant to this rank's loader call;
            # retain the expected gathered shape for output reconstruction.
            return torch.cat([tensor, torch.zeros_like(tensor)], dim=dim)

    tower = _MoonViT3dTower()
    features = [torch.full((4, 2), 1.0), torch.full((4, 2), 2.0)]
    loader = Mock(side_effect=lambda indices: torch.cat([features[i] for i in indices]))
    parallel = SimpleNamespace(
        attn_tp_size=2,
        attn_tp_rank=0,
        attn_tp_group=_GatherGroup(),
    )

    with patch("sglang.srt.multimodal.mm_utils.get_parallel", return_value=parallel):
        output = run_dp_sharded_mrope_vision_model(
            tower,
            None,
            [[1, 2, 2], [1, 2, 2]],
            rope_type="rope_2d_packed",
            load_local_pixel_values=loader,
            pixel_values_device=torch.device("cpu"),
            pixel_values_dtype=torch.float32,
        )

    loader.assert_called_once_with([0])
    assert output.shape == (2, 4, 2)


def test_kimi_k25_encoder_dp_selects_packed_moonvit_contract():
    model = KimiK25ForConditionalGeneration.__new__(KimiK25ForConditionalGeneration)
    nn.Module.__init__(model)
    model.use_data_parallel = True
    model.vision_tower = _MoonViT3dTower()
    model.mm_projector = _Projector()
    items = [_image_item(torch.randn(4, 2), [[1, 2, 2]])]
    sharded_embeddings = torch.randn(1, 2)

    with patch(
        "sglang.srt.models.kimi_k25.run_dp_sharded_vision_model_on_items",
        return_value=sharded_embeddings,
    ) as run_dp:
        output = model.get_image_feature(items)

    assert output is sharded_embeddings
    received_items, tower, grid_thws = run_dp.call_args.args
    assert tower is model.vision_tower
    assert received_items is items
    assert grid_thws == [[1, 2, 2]]
    assert run_dp.call_args.kwargs["rope_type"] == "rope_2d_packed"
    assert callable(run_dp.call_args.kwargs["load_local_pixel_values"])


def test_kimi_non_dp_keeps_grid_thws_on_the_host():
    model = KimiK25ForConditionalGeneration.__new__(KimiK25ForConditionalGeneration)
    nn.Module.__init__(model)
    model.use_data_parallel = False
    model.vision_tower = _MoonViT3dTower()
    # Not the host, so a stray .to(tower.device) shows up without a GPU.
    model.vision_tower.device = torch.device("meta")
    model.mm_projector = _IdentityProjector()
    items = [_image_item(torch.randn(4, 2), [[1, 2, 2]])]

    # The IPC consumer count asks for the *configured* TP size (matching
    # MmItemMemoryPool.try_to_recycle), so the double publishes one too.
    with (
        get_context().override_server_args(tp_size=1),
        get_parallel().override(tp_size=1, tp_rank=0, attn_tp_size=1, attn_tp_rank=0),
    ):
        model.get_image_feature(items)

    # A device copy would cost one sync per .tolist() inside MoonViT3d.
    assert model.vision_tower.grid_thws.device.type == "cpu"


def test_kimi_lazy_ipc_feature_skips_scheduler_reconstruction():
    proxy = CudaIpcTensorTransportProxy.__new__(CudaIpcTensorTransportProxy)
    proxy.reconstruct_on_target_device = Mock()
    item = MultimodalDataItem(
        modality=Modality.IMAGE,
        hash=123,
        pad_value=456,
        offsets=[(0, 1)],
        feature=torch.zeros(1, 2),
        model_specific_data={DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY: True},
    )

    item.set_pad_value()
    item.feature = proxy

    with patch(
        "sglang.srt.managers.req_types.torch.cuda.current_device", return_value=0
    ):
        mm_inputs = MultimodalInputs.from_processor_output(
            MultimodalProcessorOutput(mm_items=[item])
        )

    assert mm_inputs.mm_items[0].feature is proxy
    proxy.reconstruct_on_target_device.assert_not_called()


def test_kimi_lazy_ipc_feature_acknowledges_all_tp_consumers():
    proxy = CudaIpcTensorTransportProxy.__new__(CudaIpcTensorTransportProxy)
    proxy.reconstruct_on_target_device = Mock(return_value=torch.randn(1, 2))
    item = MultimodalDataItem(modality=Modality.IMAGE, feature=proxy)

    item.reconstruct(0, ipc_consumer_count=8)

    proxy.reconstruct_on_target_device.assert_called_once_with(0, consumer_count=8)


def test_kimi_lazy_vmm_feature_uses_proxy_consumer_count():
    proxy = CudaIpcTensorTransportProxy.__new__(CudaIpcTensorTransportProxy)
    proxy.consumer_count = 2
    proxy.reconstruct_on_target_device = Mock(return_value=torch.randn(1, 2))
    item = MultimodalDataItem(modality=Modality.IMAGE, feature=proxy)

    item.reconstruct(0, ipc_consumer_count=8)

    proxy.reconstruct_on_target_device.assert_called_once_with(0, consumer_count=2)


def test_kimi_lazy_vmm_cache_hit_uses_proxy_consumer_count():
    proxy = CudaIpcTensorTransportProxy.__new__(CudaIpcTensorTransportProxy)
    proxy.consumer_count = 2
    proxy.acknowledge_consumption = Mock()
    item = MultimodalDataItem(modality=Modality.IMAGE, feature=proxy)

    item.release_transport_proxies(consumer_count=8)

    proxy.acknowledge_consumption.assert_called_once_with(2)


def test_kimi_k3_temporal_position_embedding_follows_weight_device():
    position_embedding = Learnable2DInterpPosEmbDividedFixed(
        height=2,
        width=2,
        num_frames=2,
        dim=4,
    )
    position_embedding.weight = nn.Parameter(position_embedding.weight.to("meta"))

    output = position_embedding.position_embeddings(torch.tensor([[2, 2, 2]]))

    assert output.device.type == "meta"


class _Tokenizer:
    def encode(self, text, allowed_special=None):
        tokens = {
            "<|media_begin|>image 1536x1024<|media_content|>": [10, 11],
            "<|media_begin|>image 1024x1536<|media_content|>": [12, 13],
            "00:00:00.000<|media_begin|>video<|media_content|>": [20, 21],
            "00:00:01.000<|media_begin|>video<|media_content|>": [22, 23],
            "<|media_begin|>image 84x28<|media_content|>": [10, 11],
            "<|media_begin|>image 28x56<|media_content|>": [12, 13],
            "<|media_end|>": [14],
            "<|media_content|>": [15],
        }
        return tokens.get(text, [])


class _FakeVideo:
    def __init__(self, frame_count=10, fps=5.0):
        self.frames = (
            torch.arange(frame_count * 6 * 8 * 3)
            .remainder(256)
            .to(torch.uint8)
            .reshape(frame_count, 6, 8, 3)
        )
        self.avg_fps = fps
        self.closed = False

    def __len__(self):
        return len(self.frames)

    def get_frames_as_tensor(self, indices, num_threads=None):
        return self.frames[indices]

    def close(self):
        self.closed = True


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


class _AnySizeTokenizer:
    def encode(self, text, allowed_special=None):
        if text.startswith("<|media_begin|>image "):
            return [10, 11]
        if text == "<|media_end|>":
            return [14]
        if text == "<|media_content|>":
            return [15]
        return []

    def decode(self, token_ids, **kwargs):
        return "".join("<|media_pad|>" if token == 42 else " " for token in token_ids)


def _k3_preprocess_config(
    *, patch_size=14, in_patch_limit=16384
) -> KimiK3PreprocessConfig:
    return KimiK3PreprocessConfig(
        patch_size=patch_size,
        merge_kernel_size=2,
        in_patch_limit=in_patch_limit,
        patch_limit_on_one_side=512,
        fixed_output_tokens=None,
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
        transparent_bg_config=None,
    )


def test_kimi_k25_fingerprint_includes_gpu_preprocessing_options():
    fingerprints = []
    for mean in ([0.5, 0.5, 0.5], [0.1, 0.1, 0.1]):
        wrapper = KimiGPUProcessorWrapper(
            _HFProcessor(),
            "<|media_pad|>",
            42,
            14,
            2,
            16384,
            512,
            None,
            mean,
            [0.5, 0.5, 0.5],
        )
        with get_context().override_server_args(
            revision=None, image_processor_backend="auto", mm_process_config={}
        ):
            fingerprints.append(
                build_processor_fingerprint(
                    wrapper, SimpleNamespace(to_dict=lambda: {})
                )
            )
    assert fingerprints[0] != fingerprints[1]


@pytest.mark.parametrize(
    ("processor_cls", "wrapper_cls"),
    [
        (KimiK2_5VLImageProcessor, KimiGPUProcessorWrapper),
        (KimiK3ImageProcessor, KimiK3GPUProcessorWrapper),
    ],
)
def test_kimi_processor_workers_clone_the_gpu_wrapper(processor_cls, wrapper_cls):
    with get_context().override_server_args(
        mm_feature_transport="cpu",
        mm_process_config={},
        mm_processor_worker_num=2,
        mm_preprocess_cache_size_mb=0,
        tokenizer_worker_num=1,
    ) as server_args:
        processor = processor_cls(
            hf_config=_KIMI_HF_CONFIG,
            server_args=server_args,
            _processor=_HFProcessor(),
            transport_mode=None,
        )
        try:
            worker_processor = asyncio.run(
                processor.mm_processor_executor.run(lambda *, processor: processor)
            )
            assert isinstance(processor._processor, wrapper_cls)
            assert isinstance(worker_processor, wrapper_cls)
            assert worker_processor is not processor._processor
            if processor_cls is KimiK3ImageProcessor:
                wrapped = processor.preprocess_fingerprint_payload()[
                    "wrapped_processor"
                ]
                fingerprint_config = wrapped["preprocess_config"]
                assert isinstance(fingerprint_config, KimiK3PreprocessConfig)
                assert fingerprint_config.patch_size == 14
                # No model_config was passed, so the wrapper keeps the resize
                # dtype and says so in its key.
                assert wrapped["output_dtype"] is None
                assert "feature_dtype" not in processor.preprocess_fingerprint_payload()
        finally:
            processor.shutdown()


class _CheckpointProcessor(_HFProcessor):
    """The checkpoint processor's CPU entry points, recording its image step."""

    def __init__(self):
        super().__init__()
        self.medias = []
        self.preprocess_threads = []
        self.media_processor.media_tokens_calculator = lambda media: 8
        self.media_processor.preprocess = self._preprocess

    def _preprocess(self, medias, return_tensors):
        self.medias.append(medias)
        self.preprocess_threads.append(threading.get_ident())
        return {
            "pixel_values": torch.ones(8, 588),
            "grid_thws": torch.tensor([[1, 2, 4]]),
        }

    def __call__(self, text, medias, **kwargs):
        # As in the checkpoint: the image step, plus the prompt's tokens.
        out = self.media_processor.preprocess(medias, return_tensors="pt")
        return {"input_ids": torch.tensor([[0]]), **out}


def _k3_wrapper():
    hf = _CheckpointProcessor()
    wrapper = KimiK3GPUProcessorWrapper(
        hf,
        image_token="<|media_pad|>",
        image_token_id=99,
        config=_k3_preprocess_config(),
    )
    return wrapper, hf


def test_kimi_k3_gpu_oom_redoes_the_images_on_the_checkpoint_processor():
    """A GPU OOM in K3's own preprocessing (the preprocess-cache path, and
    images in video requests) failed the request; it must redo the batch on
    the checkpoint CPU processor, from host copies of the decoded pixels."""
    wrapper, hf = _k3_wrapper()
    decoded = torch.randint(0, 256, (3, 56, 28), dtype=torch.uint8)
    with (
        patch("sglang.srt.multimodal.processors.kimi_k3.is_cuda", return_value=True),
        patch.object(
            wrapper,
            "_gpu_preprocess",
            side_effect=torch.cuda.OutOfMemoryError("CUDA out of memory"),
        ),
    ):
        features, sizes, _, grids = wrapper.prepare_image_features([decoded])

    ((media,),) = hf.medias
    assert isinstance(media["image"], Image.Image)
    assert np.array_equal(np.asarray(media["image"]), decoded.permute(1, 2, 0).numpy())
    assert sizes == [(28, 56)] and grids == [(1, 2, 4)]
    assert features[0].shape == (8, 588)


def test_kimi_k3_cpu_device_runs_the_checkpoint_processor_on_a_gpu_host():
    """A retry with device="cpu" takes the checkpoint processor, not the GPU path."""
    wrapper, hf = _k3_wrapper()
    with (
        patch("sglang.srt.multimodal.processors.kimi_k3.is_cuda", return_value=True),
        patch.object(wrapper, "_gpu_call", side_effect=AssertionError("GPU path")),
    ):
        out = wrapper(
            text=["a<|media_pad|>b"],
            images=[torch.zeros(3, 56, 28, dtype=torch.uint8)],
            sglang_original_input_ids=[1, 99, 2],
            device="cpu",
        )

    assert len(hf.medias) == 1
    assert out["image_grid_thw"].tolist() == [[1, 2, 4]]


def _kimi_server_args(**overrides):
    defaults = dict(
        model_path="dummy",
        mm_feature_transport="cpu",
        mm_process_config={},
        mm_io_worker_num=1,
        # One worker: preprocessing runs inline on the tokenizer event loop.
        mm_processor_worker_num=1,
        tokenizer_worker_num=1,
    )
    return ServerArgs(**{**defaults, **overrides})


_KIMI_HF_CONFIG = SimpleNamespace(
    media_placeholder_token_id=42,
    to_dict=lambda: {
        "model_type": "kimi_k3",
        "architectures": ["KimiK3ForConditionalGeneration"],
    },
)


class _GpuPreprocessing(Exception):
    pass


@pytest.mark.parametrize(
    "processor_cls, module",
    [(KimiK2_5VLImageProcessor, "kimi_k25"), (KimiK3ImageProcessor, "kimi_k3")],
)
def test_kimi_pil_backend_keeps_gpu_preprocessing(processor_cls, module):
    """Kimi's GPU preprocessing matches the checkpoint processor bit for bit, so
    --image-processor-backend pil must not move it to the slower CPU path."""
    hf = _CheckpointProcessor()
    hf.tokenizer = _AnySizeTokenizer()
    server_args = _kimi_server_args(image_processor_backend="pil")
    publish(server_args, role="tokenizer")
    try:
        processor = processor_cls(
            hf_config=_KIMI_HF_CONFIG,
            server_args=server_args,
            _processor=hf,
            transport_mode=None,
        )
        try:
            with (
                patch(
                    f"sglang.srt.multimodal.processors.{module}.is_cuda",
                    return_value=True,
                ),
                patch(
                    f"sglang.srt.multimodal.processors.{module}._gpu_preprocess_images",
                    side_effect=_GpuPreprocessing,
                ),
                pytest.raises(_GpuPreprocessing),
            ):
                processor.process_mm_data(
                    "a<|media_pad|>b",
                    images=[Image.new("RGB", (28, 56))],
                    sglang_original_input_ids=[1, 42, 2],
                )
        finally:
            processor.shutdown()
    finally:
        reset_context()

    assert hf.medias == []


def test_kimi_k3_cpu_redo_after_a_gpu_oom_runs_off_the_event_loop():
    """With one processor worker, K3 preprocesses on the tokenizer event loop;
    the seconds-long CPU redo after a GPU OOM there stalled every other stream."""
    hf = _CheckpointProcessor()
    hf.tokenizer = _AnySizeTokenizer()
    server_args = _kimi_server_args(mm_preprocess_cache_size_mb=1)
    publish(server_args, role="tokenizer")
    try:
        processor = KimiK3ImageProcessor(
            hf_config=_KIMI_HF_CONFIG,
            server_args=server_args,
            _processor=hf,
            transport_mode=None,
        )
        encoded = io.BytesIO()
        Image.new("RGB", (56, 28)).save(encoded, format="PNG")
        image_data = ImageData(
            url="data:image/png;base64," + base64.b64encode(encoded.getvalue()).decode()
        )
        request = SimpleNamespace(video_data=None, mm_content_hashes=None)
        try:
            with (
                patch(
                    "sglang.srt.multimodal.processors.kimi_k3.is_cuda",
                    return_value=True,
                ),
                patch(
                    "sglang.srt.multimodal.processors.kimi_k3._gpu_preprocess_images",
                    side_effect=torch.cuda.OutOfMemoryError("CUDA out of memory"),
                ),
                # Eager preprocessing, as for transports other than "cpu".
                patch.object(
                    processor, "_should_defer_gpu_preprocessing", return_value=False
                ),
            ):
                output = asyncio.run(
                    processor.process_mm_data_async([image_data], [1, 42, 2], request)
                )
        finally:
            processor.shutdown()
    finally:
        reset_context()

    assert processor.mm_processor_executor is None
    assert len(output.mm_items) == 1
    (redo_thread,) = hf.preprocess_threads
    assert redo_thread != threading.get_ident()


def _png_image_data(width, height, color=(0, 0, 0)):
    encoded = io.BytesIO()
    Image.new("RGB", (width, height), color).save(encoded, format="PNG")
    return ImageData(
        url="data:image/png;base64," + base64.b64encode(encoded.getvalue()).decode()
    )


@contextmanager
def _k3_processor(hf, **server_overrides):
    server_args = _kimi_server_args(**server_overrides)
    publish(server_args, role="tokenizer")
    try:
        processor = KimiK3ImageProcessor(
            hf_config=_KIMI_HF_CONFIG,
            server_args=server_args,
            _processor=hf,
            transport_mode=None,
        )
        try:
            yield processor
        finally:
            processor.shutdown()
    finally:
        reset_context()


_K3_GPU_OOM = patch(
    "sglang.srt.multimodal.processors.kimi_k3._gpu_preprocess_images",
    side_effect=torch.cuda.OutOfMemoryError("CUDA out of memory"),
)
_K3_ON_CUDA = patch(
    "sglang.srt.multimodal.processors.kimi_k3.is_cuda", return_value=True
)


def test_kimi_k3_cpu_redos_after_gpu_ooms_run_one_at_a_time_off_the_io_pool():
    """With one processor worker, concurrent GPU OOMs redid their batches on CPU
    in the IO pool at the same time, past the one-worker limit."""
    hf = _CheckpointProcessor()
    hf.tokenizer = _AnySizeTokenizer()
    redo = hf.media_processor.preprocess
    spans = []

    def slow_redo(medias, return_tensors):
        start = time.monotonic()
        time.sleep(0.2)
        spans.append((threading.current_thread().name, start, time.monotonic()))
        return redo(medias, return_tensors)

    hf.media_processor.preprocess = slow_redo
    request = SimpleNamespace(video_data=None, mm_content_hashes=None)

    async def two_requests(processor):
        return await asyncio.gather(
            *(
                processor.process_mm_data_async(
                    [_png_image_data(56, 28, color)], [1, 42, 2], request
                )
                for color in [(1, 1, 1), (2, 2, 2)]
            )
        )

    with (
        _k3_processor(
            hf, mm_io_worker_num=4, mm_preprocess_cache_size_mb=1
        ) as processor,
        _K3_ON_CUDA,
        _K3_GPU_OOM,
        patch.object(processor, "_should_defer_gpu_preprocessing", return_value=False),
    ):
        outputs = asyncio.run(two_requests(processor))

    assert processor.mm_processor_executor is None
    assert [len(output.mm_items) for output in outputs] == [1, 1]
    (first, second) = sorted(spans, key=lambda span: span[1])
    assert first[2] <= second[1], "CPU redos overlapped"
    assert not any(name.startswith("sglang-mm-io") for name, _, _ in spans)


def test_kimi_k3_gpu_oom_redoes_only_the_eager_images_of_a_batch():
    """After a GPU OOM on the eager images of a cache-miss batch, the CPU redo
    staged and hashed the batch's deferred images a second time."""
    hf = _CheckpointProcessor()
    hf.tokenizer = _AnySizeTokenizer()
    request = SimpleNamespace(video_data=None, mm_content_hashes=None)

    def defer_small(images):
        return _get_image_dimensions(unwrap_kimi_images(images)[0])[0] < 50

    with (
        _k3_processor(hf, mm_preprocess_cache_size_mb=1) as processor,
        _K3_ON_CUDA,
        _K3_GPU_OOM,
        patch.object(
            processor, "_should_defer_gpu_preprocessing", side_effect=defer_small
        ),
        patch(
            "sglang.srt.multimodal.processors.kimi_k3.to_chw_uint8",
            wraps=to_chw_uint8,
        ) as stage,
    ):
        output = asyncio.run(
            processor.process_mm_data_async(
                [_png_image_data(28, 56), _png_image_data(56, 28)],
                [1, 42, 2, 42, 3],
                request,
            )
        )

    assert stage.call_count == 1
    assert len(hf.medias) == 1 and len(hf.medias[0]) == 1
    deferred, eager = output.mm_items
    assert DEFERRED_PREPROCESSING_KEY in deferred.model_specific_data
    assert DEFERRED_PREPROCESSING_KEY not in eager.model_specific_data


def test_kimi_k3_inline_cache_miss_casts_one_image_at_a_time():
    """With one processor worker, an inline cache miss cast every resized image
    before building any artifact, so the GPU held all the cast copies at once.
    Where it fits one at a time, that redid every eager image on the CPU."""
    hf = _CheckpointProcessor()
    hf.tokenizer = _AnySizeTokenizer()
    hf.media_processor.preprocess = lambda medias, return_tensors: {
        "pixel_values": torch.ones(8 * len(medias), 588),
        "grid_thws": torch.tensor([[1, 2, 4]] * len(medias)),
    }
    request = SimpleNamespace(video_data=None, mm_content_hashes=None)
    attempts, on_gpu, cast_on_gpu = [], set(), []
    hash_feature = resolve_multimodal_item_hash

    with (
        _k3_processor(hf, mm_preprocess_cache_size_mb=1) as processor,
        patch.object(processor, "_should_defer_gpu_preprocessing", return_value=False),
    ):
        prepare = processor._processor.prepare_image_features

        def prepare_on_gpu(images, *, allow_gpu=True, retry_on_cpu=True):
            attempts.append(allow_gpu)
            features, *rest = prepare(images, allow_gpu=False)
            if allow_gpu:
                on_gpu.update(id(feature) for feature in features)
            return features, *rest

        def cast(value):
            if id(value) in on_gpu:
                if cast_on_gpu:
                    raise torch.OutOfMemoryError("CUDA out of memory")
                cast_on_gpu.append(value)
            return value.to(torch.bfloat16) if value.dtype == torch.float32 else value

        def hash_then_move_to_host(*, feature, namespace):
            cast_on_gpu.clear()
            return hash_feature(feature=feature, namespace=namespace)

        with (
            patch.object(
                processor._processor,
                "prepare_image_features",
                side_effect=prepare_on_gpu,
            ),
            patch.object(processor, "_cast_pixel_values", side_effect=cast),
            patch(
                "sglang.srt.multimodal.processors.kimi_k3.resolve_multimodal_item_hash",
                side_effect=hash_then_move_to_host,
            ),
        ):
            output = asyncio.run(
                processor.process_mm_data_async(
                    [_png_image_data(56, 28, (1, 1, 1)), _png_image_data(56, 28)],
                    [1, 42, 2, 42, 3],
                    request,
                )
            )

    assert processor.mm_processor_executor is None
    assert attempts == [True]
    assert [item.feature.dtype for item in output.mm_items] == [torch.bfloat16] * 2


def test_kimi_k3_expands_image_placeholders_with_original_dimensions():
    actual = _expand_k3_image_prompt_token_ids(
        [1, 99, 2, 99, 3],
        99,
        [3, 2],
        [(1536, 1024), (1024, 1536)],
        _Tokenizer(),
    )

    assert actual.tolist() == [[1, 10, 11, 99, 99, 99, 14, 2, 12, 13, 99, 99, 14, 3]]


def test_kimi_k3_expands_one_video_placeholder_into_timestamped_chunks():
    image = Image.new("RGB", (1536, 1024))
    frame = torch.zeros(3, 6, 8, dtype=torch.uint8)
    visual_items = [
        _KimiK3VisualItem("image", (image,), 0, 16384),
        _KimiK3VisualItem("video", (frame,) * 4, 1, 8192, "00:00:00.000"),
        _KimiK3VisualItem("video", (frame,) * 4, 1, 8192, "00:00:01.000"),
    ]

    actual = _expand_k3_visual_prompt_token_ids(
        [1, 99, 2, 99, 3],
        99,
        visual_items,
        [{"num_tokens": 3}, {"num_tokens": 2}, {"num_tokens": 2}],
        _Tokenizer(),
    )

    assert actual.tolist() == [
        [
            1,
            10,
            11,
            99,
            99,
            99,
            14,
            2,
            20,
            21,
            99,
            99,
            14,
            22,
            23,
            99,
            99,
            14,
            3,
        ]
    ]


def test_kimi_k3_samples_and_splits_video_into_four_frame_grids():
    video = _FakeVideo(frame_count=10, fps=5.0)
    config = {
        "sample_fps": 4,
        "max_num_frames_each_video": None,
        "temporal_merge_kernel_size": 4,
        "in_patch_limit": 100,
        "in_patch_limit_each_frame": 20,
        "in_patch_limit_video": 80,
        "timestamp_mode": "hh:mm:ss.fff",
    }

    chunks = _split_k3_video(video, config, source_index=0)

    assert [len(chunk.frames) for chunk in chunks] == [4, 4]
    assert [chunk.timestamp_text for chunk in chunks] == [
        "00:00:00.000",
        "00:00:01.000",
    ]
    assert all(chunk.in_patch_limit == 10 for chunk in chunks)
    assert all(frame.shape == (3, 6, 8) for chunk in chunks for frame in chunk.frames)


class _FailingVideo(_FakeVideo):
    def __init__(self, error):
        super().__init__(frame_count=10, fps=5.0)
        self.error = error

    def get_frames_as_tensor(self, indices, num_threads=None):
        raise self.error


_VIDEO_CONFIG = {
    "sample_fps": 4,
    "max_num_frames_each_video": None,
    "temporal_merge_kernel_size": 4,
    "in_patch_limit": 100,
    "in_patch_limit_each_frame": 20,
    "in_patch_limit_video": 80,
    "timestamp_mode": "hh:mm:ss.fff",
}


def test_kimi_k3_corrupt_video_frames_are_a_client_error():
    """A damaged packet must be a 400, not a 500.

    The header opens fine, so load_video's mapping never sees it; torchcodec
    then raises a bare RuntimeError (FFmpeg AVERROR_INVALIDDATA) from the frame
    decode. Other RuntimeErrors from the same call -- driver, CUDA, bugs -- are
    server faults and must not be relabeled.
    """
    bad_data = RuntimeError(
        "decode_av_frame, SingleStreamDecoder.cpp:1538, Could not push packet "
        "to decoder: Invalid data found when processing input"
    )
    with pytest.raises(
        ValueError, match=r"^Could not decode video: video is corrupted or truncated$"
    ) as excinfo:
        _split_k3_video(_FailingVideo(bad_data), _VIDEO_CONFIG, source_index=0)
    assert excinfo.value.__cause__ is bad_data

    server_fault = RuntimeError("Found no NVIDIA driver on your system.")
    with pytest.raises(RuntimeError, match="NVIDIA driver"):
        _split_k3_video(_FailingVideo(server_fault), _VIDEO_CONFIG, source_index=0)


def test_kimi_k3_preprocess_preserves_temporal_grid_dimension():
    frames = tuple(torch.full((3, 14, 14), i, dtype=torch.uint8) for i in range(4))
    item = _KimiK3VisualItem(
        "video",
        frames,
        source_index=0,
        in_patch_limit=100,
        timestamp_text="00:00:00.000",
    )
    resize_config = {
        "new_height": 14,
        "new_width": 14,
        "pad_height": 14,
        "pad_width": 14,
    }

    def preprocess(frames, configs):
        return _gpu_preprocess_images(
            frames,
            configs,
            torch.full((1, 3, 1, 1), 1 / 255),
            torch.zeros(1, 3, 1, 1),
            patch_size=14,
            to_chw=lambda frame: frame,
        )

    pixel_values, grid_thw = _gpu_preprocess_k3_visual_items(
        [item],
        [resize_config],
        preprocess,
        patch_size=14,
    )

    assert pixel_values.shape == (16, 3, 14, 14)
    assert grid_thw.tolist() == [[4, 2, 2]]


def test_kimi_k3_preprocesses_video_chunks_without_a_full_request_concat():
    frames = tuple(torch.zeros((3, 14, 14), dtype=torch.uint8) for _ in range(4))
    items = [
        _KimiK3VisualItem("video", frames, 0, 100, "00:00:00.000"),
        _KimiK3VisualItem("video", frames, 0, 100, "00:00:01.000"),
    ]
    resize_config = {
        "new_height": 14,
        "new_width": 14,
        "pad_height": 14,
        "pad_width": 14,
    }
    calls = []

    def preprocess(images, *_args, **_kwargs):
        calls.append(len(images))
        value = float(len(calls))
        return (
            torch.full((len(images) * 4, 3, 2, 2), value),
            torch.tensor([[1, 2, 2]] * len(images)),
        )

    pixel_values, grid_thw = _gpu_preprocess_k3_visual_items(
        items,
        [resize_config, resize_config],
        preprocess,
        patch_size=14,
    )

    assert calls == [4, 4]
    assert pixel_values.shape == (32, 3, 2, 2)
    assert torch.all(pixel_values[:16] == 1)
    assert torch.all(pixel_values[16:] == 2)
    assert grid_thw.tolist() == [[4, 2, 2], [4, 2, 2]]


def _bare_k3_processor():
    """A KimiK3ImageProcessor without __init__ (which loads the HF processor).
    Sets the preprocessing knobs __init__ resolves from the environment to its
    defaults: "auto" mode, no image GPU budget, no video admission limit."""
    processor = object.__new__(KimiK3ImageProcessor)
    processor._feature_transport = MultimodalFeatureTransport(
        "cpu", base_gpu_id=0, skip_mm_pool=True
    )
    processor._image_preprocess_mode = "auto"
    processor._gpu_preprocess_budget_bytes = None
    processor._preprocess_release_threshold_bytes = 512 * 1024 * 1024
    processor._log_preprocess_backend = False
    processor._video_gpu_frame_budget = None
    processor._video_gpu_queue_depth_limit = None
    return processor


def test_kimi_k3_cpu_prompt_uses_the_same_media_contract():
    actual = _expand_k3_image_prompt_text(
        "before<|media_pad|>between<|media_pad|>after",
        "<|media_pad|>",
        [3, 2],
        [(1536, 1024), (1024, 1536)],
    )

    assert actual == (
        "before<|media_begin|>image 1536x1024<|media_content|>"
        "<|media_pad|><|media_pad|><|media_pad|><|media_end|>between"
        "<|media_begin|>image 1024x1536<|media_content|>"
        "<|media_pad|><|media_pad|><|media_end|>after"
    )


@pytest.mark.parametrize(
    ("config_cls", "model_cls"),
    [
        (KimiK3Config, KimiK3ForConditionalGeneration),
        (KimiK31Config, KimiK31ForConditionalGeneration),
    ],
)
def test_kimi_k3_epd_rebuild_uses_the_same_media_contract(config_cls, model_cls):
    processor = object.__new__(KimiK3ImageProcessor)
    processor.processor_fingerprint = "sha256:" + "ef" * 32
    processor.hf_config = SimpleNamespace(
        vision_config=SimpleNamespace(merge_kernel_size=(2, 2))
    )
    processor.mm_tokens = SimpleNamespace(image_token_id=99)
    processor._tokenizer = _Tokenizer()
    embeddings = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    parts = (embeddings[:3], embeddings[3:])
    sizes = [(84, 28), (28, 56)]
    encoder = object.__new__(EncoderPreprocessor)
    encoder.model_type = config_cls.model_type
    encoder.model_config = SimpleNamespace(hf_config=processor.hf_config)
    encoder.image_processor = _HFProcessor().media_processor
    encoder.vision_config = {}
    encoder.encoder_media_processor_config = model_cls.encoder_media_processor_config
    encoder._model_preprocessor = functools.partial(
        model_cls.preprocess_mm_for_encoder, SimpleNamespace()
    )
    # owner-side image processing stays deferred; no vision weights or GPU needed
    encoder.use_image_processor_gpu = True
    media = {"type": "image", "image": [Image.new("RGB", size) for size in sizes]}
    with (
        patch(
            "sglang.srt.multimodal.kimi_k3_image_processing.is_cuda", return_value=True
        ),
        ThreadPoolExecutor(max_workers=1) as encoder.io_executor,
        ThreadPoolExecutor(max_workers=1) as encoder.preproc_executor,
    ):
        prepared, counts = asyncio.run(
            encoder.process_batch_mm_items([{"mm_items": [media]}], Modality.IMAGE)
        )
    assert counts == [2]
    assert prepared.token_counts == [3, 2]
    part = EmbeddingData(
        req_id="kimi-image-sizes",
        num_parts=1,
        part_idx=0,
        modality=Modality.IMAGE,
        grid_dim=prepared.grid_thw,
        embedding=embeddings,
        **_build_mm_aux_data(prepared.mm_inputs, encoder.model_type),
    )
    header = safe_pickle_loads(pickle.dumps(part.copy_without_embedding()))
    header.embedding = part.embedding
    aggregate = _aggregate_embedding_part(None, header, encoder.model_type)

    output = processor.get_validated_mm_data(
        [1, 99, 2, 99, 3],
        aggregate.get_embedding(is_concat=True),
        **aggregate.get_mm_extra_meta(),
    )

    assert output.input_ids == [
        1,
        10,
        11,
        99,
        99,
        99,
        14,
        2,
        12,
        13,
        99,
        99,
        14,
        3,
    ]
    assert [item.offsets for item in output.mm_items] == [[(3, 5)], [(10, 11)]]
    torch.testing.assert_close(output.mm_items[0].precomputed_embeddings, parts[0])
    torch.testing.assert_close(output.mm_items[1].precomputed_embeddings, parts[1])


def test_kimi_k3_epd_appended_image_keeps_the_kv_prefix():
    """A prefill fed by an EPD encoder must reuse the turns before an appended image.

    The rebuilt prompt carries each embedding's identity in its padding, so the
    request needs no namespace naming its whole media list.
    """
    processor = object.__new__(KimiK3ImageProcessor)
    processor.processor_fingerprint = "sha256:" + "ef" * 32
    processor.hf_config = SimpleNamespace(
        vision_config=SimpleNamespace(merge_kernel_size=(2, 2))
    )
    processor.mm_tokens = SimpleNamespace(image_token_id=99)
    processor._tokenizer = _Tokenizer()
    embeddings = torch.arange(64, dtype=torch.float32).reshape(16, 4)
    grids, sizes = [[1, 4, 8], [1, 4, 8]], [[1536, 1024], [1024, 1536]]

    def prefill_request(prompt, num_images, rows):
        output = processor.get_validated_mm_data(
            prompt,
            {Modality.IMAGE: rows},
            img_grid_thw=torch.tensor(grids[:num_images]),
            original_image_sizes=sizes[:num_images],
        )
        mm_inputs = MultimodalInputs.from_processor_output(output)
        req = Req(
            "epd",
            None,
            pad_mm_tokens(array("q", output.input_ids), mm_inputs),
            SamplingParams(),
            cache_salt="tenant",
        )
        req.extend_image_inputs(mm_inputs)
        return req

    first = prefill_request([1, 99, 2], 1, embeddings[:8])
    appended = prefill_request([1, 99, 2, 99, 3], 2, embeddings)
    replaced = prefill_request([1, 99, 2], 1, embeddings[8:])

    assert first.cache_salt == appended.cache_salt == replaced.cache_salt == "tenant"
    assert appended.origin_input_ids[: len(first.origin_input_ids)] == (
        first.origin_input_ids
    )
    image_start = first.multimodal_inputs.mm_items[0].offsets[0][0]
    assert (
        replaced.origin_input_ids[:image_start] == first.origin_input_ids[:image_start]
    )
    assert replaced.origin_input_ids[image_start] != first.origin_input_ids[image_start]


def _cached_k3_artifact(content_digest, artifact_key, value=1):
    return KimiK3ImagePreprocessArtifact(
        content_digest=content_digest,
        artifact_key=artifact_key,
        feature_hash=123,
        original_size=(1536, 1024),
        resize_config=KimiK3ResizeConfig(
            num_tokens=3,
            new_width=6,
            new_height=2,
            pad_width=0,
            pad_height=0,
        ),
        grid_thw=(1, 2, 6),
        feature=torch.full((12, 2), value, dtype=torch.float32),
    )


def test_kimi_k3_cached_artifact_is_composed_per_prompt():
    processor = object.__new__(KimiK3ImageProcessor)
    processor.mm_tokens = SimpleNamespace(image_token_id=99)
    processor._tokenizer = _Tokenizer()
    processor._feature_transport = MultimodalFeatureTransport(
        "cpu", base_gpu_id=0, skip_mm_pool=True
    )
    artifact = _cached_k3_artifact("sha256:" + "ab" * 32, "sha256:" + "cd" * 32)

    first = processor.compose_request([1, 99, 2], [artifact])
    second = processor.compose_request([3, 4, 99, 5], [artifact])

    assert first.input_ids != second.input_ids
    assert first.mm_items[0].offsets == [(3, 5)]
    assert second.mm_items[0].offsets == [(4, 6)]
    identity = kimi_image_identity(artifact.artifact_key, artifact.grid_thw)
    assert first.mm_items[0].identity == second.mm_items[0].identity == identity
    assert first.mm_items[0].hash == second.mm_items[0].hash
    assert first.mm_items[0].pad_values == second.mm_items[0].pad_values
    torch.testing.assert_close(first.mm_items[0].feature, second.mm_items[0].feature)


def test_kimi_k3_cached_deferred_artifact_has_model_contract():
    processor = _bare_k3_processor()
    feature = torch.zeros((3, 2, 2), dtype=torch.uint8)

    artifact = processor._make_artifact(
        content_digest="sha256:" + "ab" * 32,
        artifact_key="sha256:" + "cd" * 32,
        original_size=(2, 2),
        resize_config={
            "num_tokens": 1,
            "new_width": 2,
            "new_height": 2,
            "pad_width": 0,
            "pad_height": 0,
        },
        grid_thw=(1, 1, 1),
        feature=feature,
        deferred=KimiK3DeferredPreprocessing(
            backend="gpu",
            image_mean=[0.5, 0.5, 0.5],
            image_std=[0.5, 0.5, 0.5],
            transparent_bg_config=None,
            resize_config={
                "num_tokens": 1,
                "new_width": 2,
                "new_height": 2,
                "pad_width": 0,
                "pad_height": 0,
            },
        ),
    )

    config = artifact.deferred
    assert config.backend == "gpu"
    assert config.resize_config["new_width"] == 2


@pytest.mark.parametrize("cls", [KimiK2_5VLImageProcessor, KimiK3ImageProcessor])
def test_kimi_rocm_cpu_retry_does_not_reuse_float_identity(cls):
    processor = object.__new__(cls)
    key = "sha256:" + "cd" * 32
    grid = (1, 2, 6)
    item = _image_item(torch.ones(12, 2), [grid])
    with (
        patch("sglang.srt.multimodal.processors.kimi_common.is_hip", return_value=True),
        patch.object(processor, "kimi_content_config_digest", return_value=key),
    ):
        processor.assign_kimi_image_identities([item], [object()])
    assert item.identity == kimi_image_identity(key, grid, checkpoint_retry=True)
    assert item.identity != kimi_image_identity(key, grid)


def test_kimi_k3_rocm_cpu_retry_is_transient():
    hf = _CheckpointProcessor()
    hf.tokenizer = _AnySizeTokenizer()
    with (
        _k3_processor(hf, mm_preprocess_cache_size_mb=1) as processor,
        patch("sglang.srt.multimodal.processors.kimi_k3.is_hip", return_value=True),
        patch.object(processor, "_should_defer_gpu_preprocessing", return_value=False),
        patch.object(
            processor._processor,
            "_gpu_preprocess",
            side_effect=torch.cuda.OutOfMemoryError("CUDA out of memory"),
        ) as resize,
    ):
        image = _png_image_data(56, 28)
        for _ in range(2):
            (artifact,) = asyncio.run(processor.prepare_media_artifacts([image]))
            assert artifact.cache_value() is None
            output = processor.compose_request([1, 42, 2], [artifact])
            assert output.mm_items[0].identity == kimi_image_identity(
                artifact.artifact_key, artifact.grid_thw, checkpoint_retry=True
            )
        assert resize.call_count == 2


def test_kimi_k3_normal_cache_path_connects_real_producer_to_model_consumer():
    hf_processor = _HFProcessor()
    hf_processor.tokenizer = _AnySizeTokenizer()
    hf_config = SimpleNamespace(
        media_placeholder_token_id=42,
        to_dict=lambda: {
            "model_type": "kimi_k3",
            "architectures": ["KimiK3ForConditionalGeneration"],
        },
    )
    server_args = ServerArgs(
        model_path="dummy",
        mm_feature_transport="cpu",
        mm_process_config={},
        mm_io_worker_num=1,
        mm_processor_worker_num=0,
        tokenizer_worker_num=1,
        mm_preprocess_cache_size_mb=1,
    )
    publish(server_args, role="tokenizer")
    try:
        processor = KimiK3ImageProcessor(
            hf_config=hf_config,
            server_args=server_args,
            _processor=hf_processor,
            transport_mode=None,
        )
        image = Image.new("RGB", (28, 28), color=(1, 2, 3))
        encoded_image = io.BytesIO()
        image.save(encoded_image, format="PNG")
        image_data = ImageData(
            url="data:image/png;base64,"
            + base64.b64encode(encoded_image.getvalue()).decode()
        )
        request = SimpleNamespace(video_data=None, mm_content_hashes=None)

        class _Tower(nn.Module):
            device = torch.device("cpu")
            patch_size = 14

            def __init__(self):
                super().__init__()
                self.patch_embed = SimpleNamespace(
                    proj=SimpleNamespace(weight=torch.empty(1, dtype=torch.float32))
                )

            def forward(self, pixel_values, _grid_thws):
                return pixel_values

        model = KimiK3ForConditionalGeneration.__new__(KimiK3ForConditionalGeneration)
        nn.Module.__init__(model)
        model.use_data_parallel = False
        model.vision_tower = _Tower()
        model.mm_projector = _Projector()

        try:
            with (
                patch(
                    "sglang.srt.multimodal.processors.kimi_k3.is_cuda",
                    return_value=True,
                ),
                patch.object(
                    processor,
                    "_run_preprocess_and_build_artifact_batch",
                    wraps=processor._run_preprocess_and_build_artifact_batch,
                ) as prepare_artifacts,
            ):
                cold = asyncio.run(
                    processor.process_mm_data_async([image_data], [1, 42, 2], request)
                )
                hot = asyncio.run(
                    processor.process_mm_data_async([image_data], [3, 42, 4], request)
                )
            cold_items = pickle.loads(pickle.dumps(cold.mm_items))
            hot_items = pickle.loads(pickle.dumps(hot.mm_items))

            with (
                get_parallel().override(tp_size=1),
                patch(
                    "sglang.srt.multimodal.processors.kimi_k25._gpu_preprocess_images",
                    return_value=(
                        torch.ones((4, 3), dtype=torch.float32),
                        torch.tensor([[1, 2, 2]], dtype=torch.int64),
                    ),
                ),
            ):
                cold_features = model.get_image_feature(cold_items)
                hot_features = model.get_image_feature(hot_items)
        finally:
            processor.shutdown()

        assert prepare_artifacts.call_count == 1
        assert cold.mm_items[0].hash == hot.mm_items[0].hash
        assert cold.mm_items[0].offsets == hot.mm_items[0].offsets == [(3, 3)]
        assert (
            cold_items[0].model_specific_data[DEFERRED_PREPROCESSING_KEY].backend
            == "gpu"
        )
        torch.testing.assert_close(cold_features, hot_features)
    finally:
        reset_context()


def test_kimi_k3_model_accepts_mixed_cached_eager_and_deferred_artifacts():
    class _Tower(nn.Module):
        device = torch.device("cpu")
        patch_size = 2

        def __init__(self):
            super().__init__()
            self.patch_embed = SimpleNamespace(
                proj=SimpleNamespace(weight=torch.empty(1, dtype=torch.float32))
            )

        def forward(self, pixel_values, _grid_thws):
            return pixel_values

    model = KimiK3ForConditionalGeneration.__new__(KimiK3ForConditionalGeneration)
    nn.Module.__init__(model)
    model.use_data_parallel = False
    model.vision_tower = _Tower()
    model.mm_projector = _Projector()
    eager = _image_item(torch.ones((1, 3)), [[1, 1, 1]])
    deferred = _image_item(torch.zeros((3, 2, 2), dtype=torch.uint8), [[1, 1, 1]])
    deferred.model_specific_data[DEFERRED_PREPROCESSING_KEY] = (
        KimiK3DeferredPreprocessing(
            backend="gpu",
            image_mean=[0.5, 0.5, 0.5],
            image_std=[0.5, 0.5, 0.5],
            transparent_bg_config=None,
            resize_config={
                "num_tokens": 1,
                "new_width": 2,
                "new_height": 2,
                "pad_width": 0,
                "pad_height": 0,
            },
        )
    )

    with (
        get_parallel().override(tp_size=1),
        patch("sglang.srt.models.kimi_k3.is_cuda", return_value=True),
        patch(
            "sglang.srt.multimodal.processors.kimi_k25._gpu_preprocess_images",
            return_value=(torch.full((1, 3), 2.0), torch.tensor([[1, 1, 1]])),
        ),
    ):
        output = model.get_image_feature([eager, deferred])

    torch.testing.assert_close(output, torch.tensor([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]))


class _K3CpuImageProcessor:
    """The checkpoint processor's contract: one constant patch row per patch."""

    media_proc_cfg = _HFProcessor().media_processor.media_proc_cfg

    def preprocess(self, medias, return_tensors):
        cfg = self.media_proc_cfg
        grids, pixel_values = [], []
        for media in medias:
            image = media["image"]
            resize_config = navit_resize_config(
                *image.size,
                cfg["patch_size"],
                cfg["merge_kernel_size"],
                cfg["in_patch_limit"],
                cfg["patch_limit_on_one_side"],
            )
            grid = _grid_thw_from_resize_config(resize_config, cfg["patch_size"])
            grids.append(grid)
            value = float(image.getpixel((0, 0))[0])
            pixel_values.append(torch.full((math.prod(grid), 4), value))
        return {
            "pixel_values": torch.cat(pixel_values),
            "grid_thws": torch.tensor(grids, dtype=torch.int64),
        }


def test_kimi_k3_rank_uses_ready_and_raw_images_after_a_partial_cache_hit():
    """After a partial cache hit, one rank can own raw and preprocessed images."""

    class _Tower(nn.Module):
        device = torch.device("cpu")
        patch_size = 14

        def __init__(self):
            super().__init__()
            self.patch_embed = SimpleNamespace(
                proj=SimpleNamespace(weight=torch.empty(1, dtype=torch.float32))
            )

        def forward(self, pixel_values, _grid_thws):
            return pixel_values

    processor = _K3CpuImageProcessor()
    # 16, 12, 8 and 4 patches.
    sizes = ((56, 56), (84, 28), (56, 28), (28, 28))
    images = [
        Image.new("RGB", size, (10 * (index + 1), 0, 0))
        for index, size in enumerate(sizes)
    ]
    output = prepare_kimi_k3_encoder_inputs(images, processor)
    output.materialize_for_rank(1, 2)
    # Image 0 hits the cache; the other three are re-balanced across two ranks.
    missing = [1, 2, 3]
    shuffled, counts, _ = get_dp_encoder_lb_assignment(
        [output.item_sizes[index] for index in missing], 2
    )
    owned = [missing[index] for index in shuffled[counts[0] :]]
    items = [output.mm_items[index] for index in owned]
    assert {LOCAL_PREPROCESSED_KEY in item.model_specific_data for item in items} == {
        True,
        False,
    }

    model = KimiK3ForConditionalGeneration.__new__(KimiK3ForConditionalGeneration)
    nn.Module.__init__(model)
    model.use_data_parallel = False
    model.vision_tower = _Tower()
    model.mm_projector = _Projector()
    model._encoder_image_processor = processor
    with get_parallel().override(tp_size=1):
        features = model.get_image_feature(items)

    expected = processor.preprocess(
        [{"type": "image", "image": images[index]} for index in owned],
        return_tensors="pt",
    )["pixel_values"]
    torch.testing.assert_close(features, expected)


@pytest.mark.parametrize("keep_on_device", [False, True])
@pytest.mark.parametrize("failing_step", ["cast", "hash"])
def test_kimi_k3_artifact_gpu_oom_reuses_resized_pixels(failing_step, keep_on_device):
    """A cache-miss artifact casts and hashes one image on the GPU. When either
    allocation fails, that image finishes on the CPU instead of failing the request."""
    processor = object.__new__(KimiK3ImageProcessor)
    processor._feature_transport = SimpleNamespace(
        keep_mm_features_on_device=keep_on_device
    )
    host = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    expected = host.to(torch.bfloat16)
    feature = Mock(device=torch.device("cuda"))
    feature.cpu.return_value = host
    cast_on_gpu = Mock(device=torch.device("cuda"))
    cast_on_gpu.cpu.return_value = expected
    key = "sha256:" + "01" * 32

    def cast(value):
        if value.device.type != "cuda":
            return value.to(torch.bfloat16)
        if failing_step == "cast":
            raise torch.OutOfMemoryError("GPU cast")
        return cast_on_gpu

    def hash_feature(*, feature, namespace):
        if feature.device.type == "cuda":
            raise torch.OutOfMemoryError("GPU hash scratch")
        return resolve_multimodal_item_hash(feature=feature, namespace=namespace)

    with (
        patch.object(processor, "_cast_pixel_values", side_effect=cast),
        patch(
            "sglang.srt.multimodal.processors.kimi_k3.resolve_multimodal_item_hash",
            side_effect=hash_feature,
        ),
    ):
        artifact = processor._make_artifact(
            content_digest="sha256:" + "ab" * 32,
            artifact_key=key,
            original_size=(2, 2),
            grid_thw=(1, 1, 1),
            feature=feature,
            resize_config=dict(
                num_tokens=1, new_width=2, new_height=2, pad_width=0, pad_height=0
            ),
        )
    (feature if failing_step == "cast" else cast_on_gpu).cpu.assert_called_once_with()
    if failing_step == "hash" and keep_on_device:
        assert artifact.feature is cast_on_gpu
    else:
        assert torch.equal(artifact.feature, expected)
        assert artifact.feature.dtype == torch.bfloat16
    assert artifact.feature_hash == resolve_multimodal_item_hash(
        feature=expected, namespace=key
    )


def test_kimi_k3_trusted_hot_hit_skips_media_read():
    processor = _bare_k3_processor()
    processor.processor_fingerprint = "processor"
    processor.trust_mm_content_hashes = True
    processor.mm_preprocess_cache = MultimodalPreprocessCache(1024 * 1024)
    processor.io_executor = ThreadPoolExecutor(max_workers=1)
    digest = "sha256:" + "ab" * 32
    key = processor._artifact_key(digest, "unread-source")
    artifact = _cached_k3_artifact(digest, key)
    processor.mm_preprocess_cache.put(key, artifact)

    try:
        with patch(
            "sglang.srt.multimodal.media_artifacts.base.snapshot_media",
            side_effect=AssertionError("trusted cache hit must not read media"),
        ):
            result = asyncio.run(
                processor.prepare_media_artifacts(
                    ["unread-source"],
                    content_hashes=[digest],
                )
            )
    finally:
        processor.io_executor.shutdown()

    assert result == [artifact]


def test_kimi_k3_default_media_options_share_one_artifact_key():
    processor = _bare_k3_processor()
    processor.processor_fingerprint = "processor"
    digest = "sha256:" + "ab" * 32

    keys = {
        processor._artifact_key(digest, "image.png"),
        processor._artifact_key(digest, ImageData(url="image.png")),
        processor._artifact_key(digest, {"url": "image.png", "detail": "auto"}),
    }

    assert len(keys) == 1


def test_kimi_k3_output_affecting_media_options_do_not_share_artifacts():
    processor = _bare_k3_processor()
    processor.processor_fingerprint = "processor"
    digest = "sha256:" + "ab" * 32
    base = processor._artifact_key(digest, ImageData(url="image.png"))

    assert base != processor._artifact_key(
        digest, ImageData(url="image.png", detail="low")
    )
    assert base != processor._artifact_key(
        digest, ImageData(url="image.png", max_dynamic_patch=4)
    )
    assert base != processor._artifact_key(
        digest,
        ImageData(url="image.png", preprocess_kwargs={"max_pixels": 1024}),
    )
    assert base != processor._artifact_key(
        digest,
        {"url": "image.png", "future_model_option": "new-behavior"},
    )


def test_kimi_k3_replaces_changed_feature_hash_for_same_artifact():
    processor = _bare_k3_processor()
    processor.processor_fingerprint = "processor"
    processor.trust_mm_content_hashes = False
    processor.mm_preprocess_cache = MultimodalPreprocessCache(1024 * 1024)
    processor.mm_processor_executor = None
    processor.io_executor = ThreadPoolExecutor(max_workers=2)
    image = Image.new("RGB", (2, 2), color=(1, 2, 3))
    digest = snapshot_media(image).content_digest
    key = processor._artifact_key(digest, image)
    old = replace(_cached_k3_artifact(digest, key), feature=None)
    new = replace(_cached_k3_artifact(digest, key), feature_hash=old.feature_hash + 1)
    processor.mm_preprocess_cache.put(key, old)

    async def prepare(_entries):
        return [new]

    processor._run_preprocess_and_build_artifact_batch = prepare
    try:
        (resolved,) = asyncio.run(processor.prepare_media_artifacts([image]))
    finally:
        processor.io_executor.shutdown()

    assert resolved == new
    assert processor.mm_preprocess_cache.stats()["drifts"] == 1
    assert processor.mm_preprocess_cache.pop(key) == new.cache_value()


def test_kimi_k3_artifact_and_data_item_share_hash_resolution():
    processor = object.__new__(KimiK3ImageProcessor)
    processor.mm_tokens = SimpleNamespace(image_token_id=99)
    processor._tokenizer = _Tokenizer()
    processor._feature_transport = MultimodalFeatureTransport(
        "cpu", base_gpu_id=0, skip_mm_pool=True
    )
    feature = torch.zeros((4, 3), dtype=torch.float32)
    digest = "sha256:" + "ab" * 32

    artifact = processor._make_artifact(
        content_digest=digest,
        artifact_key="sha256:" + "01" * 32,
        original_size=(2, 2),
        resize_config={
            "num_tokens": 1,
            "new_width": 2,
            "new_height": 2,
            "pad_width": 0,
            "pad_height": 0,
        },
        grid_thw=(1, 1, 1),
        feature=feature,
    )
    direct_item = MultimodalDataItem(modality=Modality.IMAGE, feature=feature)
    direct_item.set_pad_value()
    composed_item = processor.compose_request([1, 99, 2], [artifact]).mm_items[0]

    expected_hash = resolve_multimodal_item_hash(
        feature=direct_item.feature,
        namespace=artifact.artifact_key,
    )
    assert artifact.feature_hash == expected_hash
    expected_item = MultimodalDataItem(modality=Modality.IMAGE)
    expected_item.set_identity(
        kimi_image_identity(artifact.artifact_key, artifact.grid_thw)
    )
    assert composed_item.identity == expected_item.identity
    assert composed_item.hash == expected_item.hash
    assert composed_item.pad_values == expected_item.pad_values

    # A freshly preprocessed image and the same image served from the
    # preprocess cache must resolve to the same identity.
    image = torch.arange(3 * 2 * 4, dtype=torch.uint8).reshape(3, 2, 4)
    resize_config = {
        "num_tokens": 2,
        "new_width": 4,
        "new_height": 2,
        "pad_width": 0,
        "pad_height": 2,
    }
    deferred = functools.partial(
        KimiK3DeferredPreprocessing,
        backend="gpu",
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
        transparent_bg_config=None,
    )
    processor._processor = SimpleNamespace(
        preprocess_config=_k3_preprocess_config(patch_size=2),
        prepare_deferred=Mock(
            return_value=(torch.tensor([[1, 99, 99, 2]]), [resize_config], deferred)
        ),
    )
    processor.processor_fingerprint = "sha256:" + "ef" * 32
    fresh_item = processor._build_deferred_output(
        SimpleNamespace(input_text="prompt", images=[image], input_ids=[1, 99, 2])
    ).mm_items[0]

    cached_artifact = processor._make_artifact(
        content_digest=snapshot_media(image).content_digest,
        artifact_key=processor._artifact_key(
            snapshot_media(image).content_digest, image
        ),
        original_size=(4, 2),
        resize_config=resize_config,
        grid_thw=tuple(fresh_item.image_grid_thw.flatten().tolist()),
        feature=fresh_item.feature,
        deferred=deferred(resize_config=resize_config),
    )
    cached_item = processor.compose_request([1, 99, 2], [cached_artifact]).mm_items[0]
    assert fresh_item.identity is not None
    assert cached_item.identity == fresh_item.identity
    assert cached_item.hash == fresh_item.hash
    assert cached_item.pad_values == fresh_item.pad_values


def test_kimi_k3_untrusted_path_change_is_a_cache_miss():
    processor = object.__new__(KimiK3ImageProcessor)
    processor.processor_fingerprint = "processor"
    processor.trust_mm_content_hashes = False
    processor.mm_preprocess_cache = MultimodalPreprocessCache(1024 * 1024)
    processor.mm_processor_executor = None
    processor.io_executor = ThreadPoolExecutor(max_workers=2)

    async def prepare(entries):
        return [
            _cached_k3_artifact(
                entry.content_digest,
                entry.artifact_key,
                entry.media.getpixel((0, 0))[0],
            )
            for entry in entries
        ]

    processor._run_preprocess_and_build_artifact_batch = prepare
    try:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mutable.png"
            Image.new("RGB", (2, 2), color=(1, 0, 0)).save(path)
            first = asyncio.run(processor.prepare_media_artifacts([str(path)]))[0]
            Image.new("RGB", (2, 2), color=(2, 0, 0)).save(path)
            second = asyncio.run(processor.prepare_media_artifacts([str(path)]))[0]
    finally:
        processor.io_executor.shutdown()

    assert first.content_digest != second.content_digest
    assert first.artifact_key != second.artifact_key
    assert first.feature[0, 0].item() == 1
    assert second.feature[0, 0].item() == 2


def test_kimi_k3_partial_hits_deduplicate_misses_and_preserve_order():
    processor = object.__new__(KimiK3ImageProcessor)
    processor.processor_fingerprint = "processor"
    processor.trust_mm_content_hashes = False
    processor.mm_preprocess_cache = MultimodalPreprocessCache(1024 * 1024)
    processor.mm_processor_executor = None
    processor.io_executor = ThreadPoolExecutor(max_workers=4)
    cached_image = Image.new("RGB", (2, 2), color=(1, 0, 0))
    missed_image = Image.new("RGB", (2, 2), color=(2, 0, 0))
    cached_digest = snapshot_media(cached_image).content_digest
    missed_digest = snapshot_media(missed_image).content_digest
    cached_key = processor._artifact_key(cached_digest, cached_image)
    cached = _cached_k3_artifact(cached_digest, cached_key, value=1)
    processor.mm_preprocess_cache.put(cached_key, cached)
    batches = []

    async def prepare(entries):
        batches.append(entries)
        return [
            replace(
                _cached_k3_artifact(
                    entry.content_digest,
                    entry.artifact_key,
                    entry.media.getpixel((0, 0))[0],
                ),
                feature_hash=456,
            )
            for entry in entries
        ]

    processor._run_preprocess_and_build_artifact_batch = prepare
    try:
        artifacts = asyncio.run(
            processor.prepare_media_artifacts(
                [cached_image, missed_image, missed_image, cached_image],
            )
        )
    finally:
        processor.io_executor.shutdown()

    assert len(batches) == 1
    assert len(batches[0]) == 1
    assert batches[0][0].content_digest == missed_digest
    assert batches[0][0].artifact_key == processor._artifact_key(
        missed_digest, missed_image
    )
    assert [artifact.content_digest for artifact in artifacts] == [
        cached_digest,
        missed_digest,
        missed_digest,
        cached_digest,
    ]
    assert artifacts[0] is artifacts[3]
    assert artifacts[1] is artifacts[2]


def test_kimi_k3_cancelled_artifact_owner_does_not_fail_joiner():
    processor = object.__new__(KimiK3ImageProcessor)
    processor.processor_fingerprint = "processor"
    processor.trust_mm_content_hashes = False
    processor.mm_preprocess_cache = MultimodalPreprocessCache(1024 * 1024)
    processor.mm_processor_executor = None
    processor.io_executor = ThreadPoolExecutor(max_workers=2)
    processor._preprocess_metrics_callback = None
    image = Image.new("RGB", (2, 2), color=(1, 2, 3))
    started = asyncio.Event()
    release = asyncio.Event()

    async def prepare(entries):
        started.set()
        await release.wait()
        return [
            _cached_k3_artifact(
                entry.content_digest,
                entry.artifact_key,
                entry.media.getpixel((0, 0))[0],
            )
            for entry in entries
        ]

    processor._run_preprocess_and_build_artifact_batch = prepare

    async def run():
        owner = asyncio.create_task(processor.prepare_media_artifacts([image]))
        await started.wait()
        joiner = asyncio.create_task(processor.prepare_media_artifacts([image]))
        await asyncio.sleep(0)
        owner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await owner

        release.set()
        artifacts = await joiner
        assert len(artifacts) == 1
        assert artifacts[0].feature[0, 0].item() == 1

    try:
        asyncio.run(run())
    finally:
        processor.io_executor.shutdown()


def test_kimi_k3_cpu_transport_defers_gpu_preprocessing():
    processor = object.__new__(KimiK3ImageProcessor)
    processor.mm_tokens = SimpleNamespace(image_token_id=99)
    processor._feature_transport = MultimodalFeatureTransport(
        "cpu", base_gpu_id=0, skip_mm_pool=True
    )
    processor._processor = SimpleNamespace(
        preprocess_config=_k3_preprocess_config(patch_size=2),
        prepare_deferred=Mock(
            return_value=(
                torch.tensor([[1, 99, 99, 2, 99, 3]]),
                [
                    {
                        "num_tokens": 2,
                        "new_width": 4,
                        "new_height": 2,
                        "pad_width": 0,
                        "pad_height": 2,
                    },
                    {
                        "num_tokens": 1,
                        "new_width": 2,
                        "new_height": 2,
                        "pad_width": 2,
                        "pad_height": 2,
                    },
                ],
                functools.partial(
                    KimiK3DeferredPreprocessing,
                    backend="gpu",
                    image_mean=[0.5, 0.5, 0.5],
                    image_std=[0.5, 0.5, 0.5],
                    transparent_bg_config=None,
                ),
            )
        ),
    )
    images = [
        torch.arange(3 * 2 * 4, dtype=torch.uint8).reshape(3, 2, 4),
        torch.arange(3 * 2 * 2, dtype=torch.uint8).reshape(3, 2, 2),
    ]
    base_output = SimpleNamespace(
        input_text="prompt", images=images, input_ids=[1, 99, 2, 99, 3]
    )

    processor.processor_fingerprint = "sha256:" + "ef" * 32

    output = processor._build_deferred_output(base_output)

    assert output.input_ids == [1, 99, 99, 2, 99, 3]
    assert [item.offsets for item in output.mm_items] == [[(1, 2)], [(4, 4)]]
    first, second = output.mm_items
    assert len(first.identity) == len(second.identity) == 32
    assert set(first.pad_values).isdisjoint(second.pad_values)
    assert [item.feature.dtype for item in output.mm_items] == [
        torch.uint8,
        torch.uint8,
    ]
    assert [item.feature.shape for item in output.mm_items] == [
        torch.Size([3, 2, 4]),
        torch.Size([3, 2, 2]),
    ]
    assert [item.image_grid_thw.tolist() for item in output.mm_items] == [
        [[1, 2, 2]],
        [[1, 2, 2]],
    ]
    assert all(item.hash is not None for item in output.mm_items)
    assert all(item.pad_value is not None for item in output.mm_items)
    deferred = [
        item.model_specific_data[DEFERRED_PREPROCESSING_KEY] for item in output.mm_items
    ]
    # The staged features are CHW uint8, so the config has to route them to the
    # GPU arm of `materialize_item_features`.
    assert [config.backend for config in deferred] == ["gpu", "gpu"]
    assert [config.resize_config["new_width"] for config in deferred] == [4, 2]


@pytest.mark.parametrize(
    "cuda, hip, version",
    [
        (True, False, DEFERRED_PREPROCESSING_VERSION),
        (False, True, FLOAT_PREPROCESSING_VERSION),
        (False, False, None),
    ],
)
def test_kimi_k3_encoder_gpu_preprocessing_follows_the_platform(cuda, hip, version):
    """CUDA defers exact items, ROCm float items; other owners keep the CPU processor."""
    image = Image.fromarray(np.zeros((28, 56, 3), dtype=np.uint8))
    image_processor = _HFProcessor().media_processor
    with (
        patch(
            "sglang.srt.multimodal.kimi_k3_image_processing.is_cuda", return_value=cuda
        ),
        patch(
            "sglang.srt.multimodal.kimi_k3_image_processing.is_hip", return_value=hip
        ),
    ):
        output = prepare_kimi_k3_encoder_inputs(
            [image], image_processor, use_gpu_preprocessing=True
        )
    (item,) = output.mm_items
    config = item.model_specific_data[DEFERRED_PREPROCESSING_KEY]
    if version is None:
        assert config.backend == "cpu"
        assert item.feature is image
        assert output.materialize_local_items is not None
        return
    assert config.backend == "gpu"
    assert config.version == version
    assert torch.equal(item.feature, torch.zeros((3, 28, 56), dtype=torch.uint8))
    assert output.materialize_local_items is None


def test_kimi_k3_deferred_images_run_the_float_path_off_cuda():
    """A ROCm owner preprocesses deferred images on its device without mm.resize_rgb."""

    class _Tower(nn.Module):
        device = torch.device("cpu")
        patch_size = 14

        def __init__(self):
            super().__init__()
            self.patch_embed = SimpleNamespace(
                proj=SimpleNamespace(weight=torch.empty(1, dtype=torch.float32))
            )

        def forward(self, pixel_values, _grid_thws):
            return pixel_values

    colors = [(0, 128, 255), (51, 102, 204)]
    images = [Image.new("RGB", (56, 28), colors[0]), Image.new("LA", (28, 28))]
    images[1].putdata([(colors[1][0], 255)] * (28 * 28))
    image_processor = _HFProcessor().media_processor
    with (
        patch(
            "sglang.srt.multimodal.kimi_k3_image_processing.is_cuda", return_value=False
        ),
        patch(
            "sglang.srt.multimodal.kimi_k3_image_processing.is_hip", return_value=True
        ),
    ):
        output = prepare_kimi_k3_encoder_inputs(
            images, image_processor, use_gpu_preprocessing=True
        )

    model = KimiK3ForConditionalGeneration.__new__(KimiK3ForConditionalGeneration)
    nn.Module.__init__(model)
    model.use_data_parallel = False
    model.vision_tower = _Tower()
    model.mm_projector = _Projector()
    with (
        patch("sglang.srt.models.kimi_k3.is_cuda", return_value=False),
        get_parallel().override(tp_size=1),
    ):
        features = model.get_image_feature(output.mm_items)

    # The opaque LA image is gray in every channel.
    rgb = [colors[0], (colors[1][0],) * 3]
    levels = [c for c, n in zip(rgb, output.item_sizes) for _ in range(n)]
    expected = torch.tensor(levels, dtype=torch.float32) / 255 / 0.5 - 1
    expected = expected[:, :, None, None].expand(-1, -1, 14, 14)
    torch.testing.assert_close(features.reshape(-1, 3, 14, 14), expected)


@contextlib.contextmanager
def _kimi_platform(cuda, hip):
    with contextlib.ExitStack() as stack:
        for module in ("kimi_k25", "kimi_k3"):
            target = f"sglang.srt.multimodal.processors.{module}"
            stack.enter_context(patch(f"{target}.is_cuda", return_value=cuda))
            stack.enter_context(patch(f"{target}.is_hip", return_value=hip))
        yield


def _kimi_k25_wrapper(device=None):
    hf_processor = _HFProcessor()
    cfg = hf_processor.media_processor.media_proc_cfg
    return KimiGPUProcessorWrapper(
        hf_processor,
        image_token="<|media_pad|>",
        image_token_id=7,
        patch_size=cfg["patch_size"],
        merge_kernel_size=cfg["merge_kernel_size"],
        in_patch_limit=cfg["in_patch_limit"],
        patch_limit_on_one_side=cfg["patch_limit_on_one_side"],
        fixed_output_tokens=None,
        image_mean=cfg["image_mean"],
        image_std=cfg["image_std"],
        device=device,
    )


def _kimi_k3_wrapper(device=None):
    return KimiK3GPUProcessorWrapper(
        _HFProcessor(),
        image_token="<|media_pad|>",
        image_token_id=7,
        config=_k3_preprocess_config(),
        device=device,
    )


@pytest.mark.parametrize("make_wrapper", [_kimi_k25_wrapper, _kimi_k3_wrapper])
def test_kimi_float_preprocessing_has_its_own_fingerprint(make_wrapper):
    """Exact (CUDA) and float (ROCm) patches never share an artifact identity."""
    wrapper = make_wrapper()
    payloads = []
    for cuda, hip in ((True, False), (False, True)):
        with _kimi_platform(cuda, hip):
            payloads.append(wrapper.preprocess_fingerprint_payload())
    assert payloads[0] != payloads[1]


def test_kimi_cuda_fingerprints_keep_their_payload():
    with _kimi_platform(cuda=True, hip=False):
        k25 = _kimi_k25_wrapper().preprocess_fingerprint_payload()
        k3 = _kimi_k3_wrapper().preprocess_fingerprint_payload()
    assert "image_preprocessing" not in k25 and k25["cuda_available"] is True
    assert k3 == _k3_preprocess_config()


def test_kimi_float_path_runs_on_the_engine_device():
    """The float path allocates on the wrapper's device, not the thread's current one."""
    image = Image.fromarray(np.full((28, 56, 3), 128, dtype=np.uint8))
    cpu = torch.device("cpu")
    k25, k3 = _kimi_k25_wrapper(cpu), _kimi_k3_wrapper(cpu)
    with _kimi_platform(cuda=False, hip=True):
        out = k25._gpu_call("a<|media_pad|>b", [image], original_input_ids=[1, 7, 2])
        k3_pixels, _ = k3._gpu_preprocess(
            [image],
            [navit_resize_config(56, 28, 14, 2, 16384, 512, None)],
        )
    assert out["pixel_values"].device == k3_pixels.device == cpu
    torch.testing.assert_close(out["pixel_values"], k3_pixels)


def test_kimi_k3_deferred_identity_changes_with_preprocessing_version():
    """A shared embedding cache must not serve embeddings an older resize produced."""
    rgba = np.random.default_rng(0).integers(0, 256, (28, 56, 4), dtype=np.uint8)
    image_processor = _HFProcessor().media_processor
    with patch(
        "sglang.srt.multimodal.kimi_k3_image_processing.is_cuda", return_value=True
    ):
        current, older = (
            prepare_kimi_k3_encoder_inputs(
                [Image.fromarray(rgba, "RGBA")],
                image_processor,
                use_gpu_preprocessing=True,
            ).mm_items[0]
            for _ in range(2)
        )
    config = older.model_specific_data[DEFERRED_PREPROCESSING_KEY]
    older.model_specific_data[DEFERRED_PREPROCESSING_KEY] = replace(
        config, version=config.version - 1
    )
    assert torch.equal(current.feature, older.feature)
    assert current.cache_key != older.cache_key


@pytest.mark.parametrize(
    ("image_shape", "in_patch_limit", "expected"),
    [((3, 32, 32), 65536, True), ((3, 1024, 1024), 1, False)],
)
def test_kimi_k3_defers_only_when_raw_transport_is_smaller(
    image_shape, in_patch_limit, expected
):
    processor = _bare_k3_processor()
    processor._processor = SimpleNamespace(
        preprocess_config=_k3_preprocess_config(in_patch_limit=in_patch_limit),
    )
    image = torch.zeros(image_shape, dtype=torch.uint8)

    with patch("sglang.srt.multimodal.processors.kimi_k3.is_cuda", return_value=True):
        assert processor._should_defer_gpu_preprocessing([image]) is expected


def test_kimi_k3_does_not_defer_non_uint8_tensor_preprocessing():
    processor = _bare_k3_processor()

    with patch("sglang.srt.multimodal.processors.kimi_k3.is_cuda", return_value=True):
        assert not processor._should_defer_gpu_preprocessing(
            [torch.zeros((3, 32, 32), dtype=torch.float32)]
        )


def test_kimi_k3_does_not_defer_empty_image_batch():
    processor = _bare_k3_processor()

    with patch("sglang.srt.multimodal.processors.kimi_k3.is_cuda", return_value=True):
        assert not processor._should_defer_gpu_preprocessing([])


def test_kimi_k3_eager_preprocessing_preserves_float_tensor_support():
    from sglang.srt.multimodal.processors.kimi_k3 import _k3_to_cuda_chw

    image = torch.zeros((1, 4, 4), dtype=torch.float32)
    with patch.object(torch.Tensor, "cuda", lambda self: self):
        output = _k3_to_cuda_chw(image)

    assert output.dtype == torch.float32
    assert output.shape == (3, 4, 4)


@pytest.mark.parametrize("transport", ["cuda_ipc", "cuda_vmm"])
def test_kimi_k3_keeps_gpu_transport_preprocessing_eager(transport):
    processor = _bare_k3_processor()
    processor._feature_transport = MultimodalFeatureTransport(
        transport, base_gpu_id=0, skip_mm_pool=True
    )

    with patch("sglang.srt.multimodal.processors.kimi_k3.is_cuda", return_value=True):
        assert not processor._should_defer_gpu_preprocessing(
            [torch.zeros((3, 32, 32), dtype=torch.uint8)]
        )


def test_kimi_k3_rejects_silently_dropped_images():
    processor = _bare_k3_processor()
    processor.mm_tokens = Mock()
    processor.mm_preprocess_cache = MultimodalPreprocessCache(0)
    processor.load_mm_data = AsyncMock(
        return_value=SimpleNamespace(images=[object()], videos=[])
    )

    with pytest.raises(ValueError, match=r"expected 2 image\(s\).*loaded 1 image\(s\)"):
        asyncio.run(
            processor.process_mm_data_async(
                image_data=["image-1", "image-2"],
                input_text="<|media_pad|><|media_pad|>",
                request_obj=SimpleNamespace(video_data=None, mm_content_hashes=None),
            )
        )


def test_kimi_k3_uses_token_ids_to_preserve_media_boundaries():
    processor = _bare_k3_processor()
    processor.mm_preprocess_cache = MultimodalPreprocessCache(0)
    processor.mm_tokens = SimpleNamespace(image_token_id=99)
    processor._feature_transport = MultimodalFeatureTransport(
        "cuda_ipc", base_gpu_id=0, skip_mm_pool=True
    )
    processor.fast_load_mm_data = AsyncMock(
        return_value=SimpleNamespace(
            images=[object(), object()], videos=[], input_ids=[1, 99, 2, 99, 3]
        )
    )
    processor.load_mm_data = AsyncMock()
    processor.process_and_combine_mm_data_async = AsyncMock(
        return_value=([], torch.tensor([[1, 2]]), None)
    )

    asyncio.run(
        processor.process_mm_data_async(
            image_data=["image-1", "image-2"],
            input_text=[1, 99, 2, 99, 3],
            request_obj=SimpleNamespace(video_data=None, mm_content_hashes=None),
        )
    )

    processor.fast_load_mm_data.assert_awaited_once()
    processor.load_mm_data.assert_not_awaited()


def test_kimi_k3_loads_mixed_media_and_preserves_source_order():
    processor = _bare_k3_processor()
    processor.mm_tokens = SimpleNamespace(
        image_token="<|media_pad|>", image_token_id=99
    )
    # This test bypasses __init__ (object.__new__), so the frame-weighted
    # GPU-preprocess gate's own state -- and the IO thread pool
    # _split_k3_video now runs on -- must be set up by hand; this test is
    # about media-loading order, not about that gate's own behavior, so
    # disable the gate (None budget) and use a real small thread pool.
    processor._video_gpu_frame_budget = None
    processor._video_gpu_inflight_frames = 0
    processor._video_gpu_condition = asyncio.Condition()
    processor.io_executor = ThreadPoolExecutor(max_workers=1)
    processor.media_proc_cfg = {
        "sample_fps": 4,
        "max_num_frames_each_video": None,
        "temporal_merge_kernel_size": 4,
        "in_patch_limit": 100,
        "in_patch_limit_each_frame": 20,
        "in_patch_limit_video": 80,
        "timestamp_mode": "hh:mm:ss.fff",
    }
    video = _FakeVideo(frame_count=10, fps=5.0)
    loaded = SimpleNamespace(
        images=[object()],
        videos=[video],
        input_ids=[1, 99, 2, 99, 3],
    )
    processor.fast_load_mm_data = AsyncMock(return_value=loaded)
    processor.load_mm_data = AsyncMock()
    processor.process_and_combine_mm_data_async = AsyncMock(
        return_value=([], torch.tensor([[1, 2]]), None)
    )

    asyncio.run(
        processor.process_mm_data_async(
            image_data=["image-1"],
            input_text=[1, 99, 2, 99, 3],
            request_obj=SimpleNamespace(
                rid="mixed-media", video_data=["video-1"], modalities=["video", "image"]
            ),
        )
    )

    processor.fast_load_mm_data.assert_awaited_once()
    processor.load_mm_data.assert_not_awaited()
    assert [item.media_type for item in loaded.images] == ["video", "video", "image"]
    assert [item.source_index for item in loaded.images] == [0, 0, 1]
    assert [len(item.frames) for item in loaded.images] == [4, 4, 1]
    assert loaded.videos == []
    assert video.closed
    processor.io_executor.shutdown()


def test_kimi_k3_rejects_tokenized_placeholder_mismatch():
    processor = _bare_k3_processor()
    processor.mm_tokens = SimpleNamespace(image_token_id=99)
    processor.fast_load_mm_data = AsyncMock()
    processor.load_mm_data = AsyncMock()

    with pytest.raises(ValueError, match=r"expected 2, found 1 token\(s\)"):
        asyncio.run(
            processor.process_mm_data_async(
                image_data=["image-1", "image-2"],
                input_text=torch.tensor([[1, 99, 2]]),
                request_obj=SimpleNamespace(video_data=None),
            )
        )

    processor.fast_load_mm_data.assert_not_awaited()
    processor.load_mm_data.assert_not_awaited()


def test_kimi_k3_rejects_audio_input():
    processor = _bare_k3_processor()
    processor.mm_tokens = Mock()
    processor.load_mm_data = AsyncMock()

    with pytest.raises(ValueError, match=r"video input \(without audio track\) only"):
        asyncio.run(
            processor.process_mm_data_async(
                image_data=[],
                input_text="prompt",
                request_obj=SimpleNamespace(video_data=None),
                audio_data=["audio"],
            )
        )
    processor.load_mm_data.assert_not_awaited()


class _Video(VideoDecoderWrapper):
    avg_fps = frame_shape = None  # shadow the decoder-backed properties

    def __init__(self, *, num_frames, fps, height, width):
        self.avg_fps = fps
        self.frame_shape = (height, width)
        self._num_frames = num_frames

    def __len__(self):
        return self._num_frames

    def get_frames_at(self, indices):
        return np.zeros((len(indices), *self.frame_shape, 3), dtype=np.uint8)


# Video keys of the Kimi-K3 checkpoint's preprocessor_config.json media_proc_cfg.
_K3_VIDEO_CFG = {
    "in_patch_limit_each_frame": 16384,
    "in_patch_limit_video": 655360,
    "sample_fps": 8.0,
    "max_num_frames_each_video": None,
    "temporal_merge_kernel_size": 4,
    "timestamp_mode": "hh:mm:ss.fff",
}


# Clips whose token counts were measured with Moonshot's hosted K3 estimator.
@pytest.mark.parametrize(
    ("width", "height", "num_frames", "fps", "frames", "chunk_tokens"),
    [
        (448, 448, 120, 30.0, 32, 256),  # sample_fps, not the source rate
        # Over in_patch_limit_video: full-size frames, fewer of them.
        (1920, 1088, 1800, 30.0, 60, 2691),
    ],
)
def test_kimi_k3_video_plan_matches_hosted_api(
    width, height, num_frames, fps, frames, chunk_tokens
):
    indices, resize_config = _plan_k3_slot_video(
        num_frames,
        fps,
        width,
        height,
        _K3_VIDEO_CFG,
        _k3_preprocess_config(in_patch_limit=65536),
    )

    assert len(indices) == frames
    assert (indices[0], indices[-1]) == (0, num_frames - 1)
    assert resize_config["num_tokens"] == chunk_tokens


def test_kimi_k3_video_request_serves_chunks_and_images_in_prompt_order():
    processor = _bare_k3_processor()
    processor.server_args = SimpleNamespace(base_gpu_id=0)
    processor.mm_tokens = MultimodalSpecialTokens(
        image_token="<|media_pad|>", image_token_id=99
    )
    processor.video_slot_token_id = 77
    processor.media_proc_cfg = _K3_VIDEO_CFG
    processor._feature_transport = MultimodalFeatureTransport(
        "cpu", base_gpu_id=0, skip_mm_pool=True
    )
    processor._tokenizer = SimpleNamespace(
        encode=lambda text, allowed_special=None: [5]
    )
    processor._processor = SimpleNamespace(
        preprocess_config=_k3_preprocess_config(),
        prepare_image_features=lambda images, **_: (
            [torch.zeros(4, 3, 14, 14)],
            [(28, 28)],
            [{"num_tokens": 1}],
            [(1, 2, 2)],
        ),
    )
    processor.mm_processor_executor = None
    processor.io_executor = ThreadPoolExecutor(1)
    processor.hash_executor = MultimodalHashExecutor(max_workers=1)
    processor.fast_load_mm_data = AsyncMock(
        return_value=SimpleNamespace(
            images=[Image.new("RGB", (28, 28))],
            videos=[_Video(num_frames=10, fps=10.0, height=28, width=56)],
        )
    )

    try:
        output = asyncio.run(
            processor.process_mm_data_async(
                image_data=["image"],
                input_text=[1, 77, 99],
                request_obj=SimpleNamespace(
                    video_data=["video"], mm_content_hashes=None
                ),
            )
        )
    finally:
        processor.io_executor.shutdown()
        processor.hash_executor.shutdown()

    # 8 of 10 frames at 8 fps: two 4-frame chunks of 2 tokens, then the image.
    assert output.input_ids == [1, 5, 5, 99, 99, 5, 99, 99, 5, 5, 99, 5]
    assert [item.offsets for item in output.mm_items] == [
        [(3, 4)],
        [(6, 7)],
        [(10, 10)],
    ]
    assert [
        item.model_specific_data["image_grid_thw"].tolist() for item in output.mm_items
    ] == [[[4, 2, 4]], [[4, 2, 4]], [[1, 2, 2]]]
    assert [item.feature.shape[0] for item in output.mm_items] == [32, 32, 4]
    assert all(item.pad_value is not None for item in output.mm_items)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
