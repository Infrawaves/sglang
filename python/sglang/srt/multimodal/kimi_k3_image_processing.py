import functools
import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Literal, Optional, Sequence, Union

import numpy as np
import torch
from PIL import Image
from sglang.srt.utils import is_cuda, is_hip

DEFERRED_PREPROCESSING_KEY = "kimi_k3_deferred_preprocessing"
# Part of each deferred item's cache identity: bump it when the owner-side
# preprocessing output changes for the same staged pixels and config.
DEFERRED_PREPROCESSING_VERSION = 2
# Where mm.resize_rgb does not run, the owner runs the float path instead.
FLOAT_PREPROCESSING_VERSION = 1


def kimi_k3_media_proc_cfg_hash(media_proc_cfg: dict) -> str:
    """Stable SHA-256 digest of K3 preprocessing fields shared between P and E."""
    payload = {
        "patch_size": int(media_proc_cfg["patch_size"]),
        "merge_kernel_size": int(media_proc_cfg["merge_kernel_size"]),
        "in_patch_limit": int(media_proc_cfg["in_patch_limit"]),
        "patch_limit_on_one_side": int(media_proc_cfg["patch_limit_on_one_side"]),
        "fixed_output_tokens": (
            None
            if media_proc_cfg.get("fixed_output_tokens") is None
            else int(media_proc_cfg["fixed_output_tokens"])
        ),
        "temporal_merge_kernel_size": int(
            media_proc_cfg.get("temporal_merge_kernel_size", 4)
        ),
        "sample_fps": (
            None
            if media_proc_cfg.get("sample_fps") is None
            else float(media_proc_cfg["sample_fps"])
        ),
        "max_num_frames_each_video": (
            None
            if media_proc_cfg.get("max_num_frames_each_video") is None
            else int(media_proc_cfg["max_num_frames_each_video"])
        ),
        "in_patch_limit_video": (
            None
            if media_proc_cfg.get("in_patch_limit_video") is None
            else int(media_proc_cfg["in_patch_limit_video"])
        ),
        "image_mean": [float(v) for v in media_proc_cfg["image_mean"]],
        "image_std": [float(v) for v in media_proc_cfg["image_std"]],
        "transparent_bg_config": media_proc_cfg.get("transparent_bg_config"),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class KimiK3DeferredPreprocessing:
    """Parameters the vision-DP owner needs to finish one deferred image/video chunk.

    ``backend`` is the producer's decision and cannot be recovered from the
    item; the feature's own layout stays observable on ``item.feature``, so it
    is not mirrored here.
    """

    backend: Literal["gpu", "cpu"]
    image_mean: list[float]
    image_std: list[float]
    transparent_bg_config: Optional[dict]
    resize_config: dict
    version: int = DEFERRED_PREPROCESSING_VERSION
    is_video_chunk: bool = False


def prepare_kimi_k3_encoder_inputs(
    images, image_processor, *, use_gpu_preprocessing=False
):
    """Keep K3 EPD images raw until the vision-DP owner is known.

    The lightweight NaViT shape calculation runs on every encoder rank.  The
    expensive resize, normalization, and patchification remain deferred in each
    item and are executed by ``KimiK3ForConditionalGeneration`` only for images
    assigned to the local vision rank.
    """
    from sglang.srt.disaggregation.encoder.server import InternalError
    from sglang.srt.managers.req_types import MultimodalDataItem
    from sglang.srt.multimodal.encoder_preprocessing import (
        EncoderPreprocessOutput,
        hash_raw_encoder_item,
    )
    from sglang.srt.multimodal.modality import Modality
    from sglang.srt.multimodal.processors.kimi_k25 import (
        _grid_thw_from_resize_config,
        navit_resize_config,
    )

    # The deferred GPU arm runs mm.resize_rgb on NVIDIA CUDA and the float path
    # on ROCm; elsewhere the checkpoint processor runs on the owner's CPU.
    use_gpu_preprocessing = use_gpu_preprocessing and (is_cuda() or is_hip())
    try:
        media_proc_cfg = image_processor.media_proc_cfg
    except AttributeError as exc:
        raise ValueError(
            "Kimi-K3 EPD owner-side preprocessing requires "
            "image_processor.media_proc_cfg"
        ) from exc
    if not isinstance(media_proc_cfg, dict):
        raise ValueError(
            "Kimi-K3 EPD owner-side preprocessing requires "
            "image_processor.media_proc_cfg"
        )

    required = (
        "patch_size",
        "merge_kernel_size",
        "in_patch_limit",
        "patch_limit_on_one_side",
        "image_mean",
        "image_std",
    )
    missing = [name for name in required if name not in media_proc_cfg]
    if missing:
        raise ValueError(
            "Kimi-K3 image processor is missing deferred-preprocessing config: "
            + ", ".join(missing)
        )

    expected_cfg_hash = kimi_k3_media_proc_cfg_hash(media_proc_cfg)
    concrete_images = []
    content_digests = []
    expected_grids = []
    for image in images:
        content_digest = None
        req_cfg_hash = None
        expected_grid = None
        if isinstance(image, dict):
            if image.get("type") != "image" or "image" not in image:
                raise ValueError(f"Unsupported Kimi-K3 encoder media item: {image}")
            content_digest = image.get("content_hash")
            req_cfg_hash = image.get("media_proc_cfg_hash")
            expected_grid = image.get("expected_grid_thw")
            image = image["image"]
        if req_cfg_hash is not None and req_cfg_hash != expected_cfg_hash:
            raise InternalError(
                "Kimi-K3 P/E media_proc_cfg mismatch: "
                f"prefill sent {req_cfg_hash}, encoder has {expected_cfg_hash}"
            )
        concrete_images.append(image)
        content_digests.append(content_digest)
        expected_grids.append(expected_grid)

    patch_size = int(media_proc_cfg["patch_size"])
    merge_kernel_size = int(media_proc_cfg["merge_kernel_size"])
    deferred_preprocessing = functools.partial(
        KimiK3DeferredPreprocessing,
        backend="gpu" if use_gpu_preprocessing else "cpu",
        version=(
            FLOAT_PREPROCESSING_VERSION
            if use_gpu_preprocessing and not is_cuda()
            else DEFERRED_PREPROCESSING_VERSION
        ),
        image_mean=list(media_proc_cfg["image_mean"]),
        image_std=list(media_proc_cfg["image_std"]),
        transparent_bg_config=media_proc_cfg.get("transparent_bg_config"),
    )

    items = []
    grids = []
    original_image_sizes = []
    for image, content_digest, expected_grid in zip(
        concrete_images, content_digests, expected_grids
    ):
        width, height = (
            (int(image.shape[-1]), int(image.shape[-2]))
            if isinstance(image, torch.Tensor)
            else image.size
        )
        resize_config = navit_resize_config(
            width,
            height,
            patch_size,
            merge_kernel_size,
            int(media_proc_cfg["in_patch_limit"]),
            int(media_proc_cfg["patch_limit_on_one_side"]),
            media_proc_cfg.get("fixed_output_tokens"),
        )
        grid_thw = _grid_thw_from_resize_config(resize_config, patch_size)
        if expected_grid is not None and tuple(int(v) for v in expected_grid) != tuple(
            grid_thw
        ):
            raise InternalError(
                "Kimi-K3 image grid mismatch on encoder: "
                f"computed {tuple(grid_thw)}, expected {tuple(int(v) for v in expected_grid)}"
            )
        grid_tensor = torch.tensor([grid_thw], dtype=torch.int64)
        model_specific_data = {
            "grid_thws": grid_tensor,
            DEFERRED_PREPROCESSING_KEY: deferred_preprocessing(
                resize_config=resize_config
            ),
        }
        if content_digest is not None:
            model_specific_data["content_digest"] = content_digest
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=(
                to_chw_uint8(image, resize_config) if use_gpu_preprocessing else image
            ),
            model_specific_data=model_specific_data,
        )
        if not use_gpu_preprocessing:
            item.set_hash(hash_raw_encoder_item(image))
        items.append(item)
        grids.append(grid_thw)
        original_image_sizes.append([width, height])

    grid_thws = torch.tensor(grids, dtype=torch.int64)
    return EncoderPreprocessOutput(
        {
            # Preserve the conventional feature key for cache/accounting code;
            # EncoderPreprocessOutput.mm_items is the authoritative per-item view.
            "pixel_values": [item.feature for item in items],
            "grid_thws": grid_thws,
            "original_image_sizes": original_image_sizes,
        },
        mm_items=items,
        item_sizes=[math.prod(grid) for grid in grids],
        materialize_local_items=(
            None
            if use_gpu_preprocessing
            else functools.partial(
                materialize_kimi_k3_cpu_item_features,
                image_processor=image_processor,
            )
        ),
    )


def prepare_kimi_k3_encoder_video_inputs(
    videos: Sequence[Any],
    image_processor,
    *,
    use_gpu_preprocessing: bool = True,
):
    """Decode only the requested video chunk frames and build per-chunk items for E.

    Each element in ``videos`` is either a ``{"type": "video", "video": decoder,
    "video_chunks": [...], ...}`` dict produced by ``EncoderPreprocessor`` from
    P's ``/encode_bin`` payload, or a bare ``VideoDecoderWrapper`` (fallback for
    direct JSON calls without explicit chunk planning).
    """
    from sglang.srt.disaggregation.encoder.server import BadRequestError, InternalError
    from sglang.srt.environ import envs
    from sglang.srt.managers.req_types import MultimodalDataItem
    from sglang.srt.multimodal.encoder_preprocessing import EncoderPreprocessOutput
    from sglang.srt.multimodal.modality import Modality
    from sglang.srt.multimodal.processors.kimi_k25 import (
        _grid_thw_from_resize_config,
        navit_resize_config,
    )
    from sglang.srt.utils.common import CORRUPT_VIDEO_MESSAGE, is_corrupt_video_error

    media_proc_cfg = getattr(image_processor, "media_proc_cfg", None)
    if not isinstance(media_proc_cfg, dict):
        raise ValueError(
            "Kimi-K3 EPD video preprocessing requires image_processor.media_proc_cfg"
        )
    expected_cfg_hash = kimi_k3_media_proc_cfg_hash(media_proc_cfg)
    patch_size = int(media_proc_cfg["patch_size"])
    merge_kernel_size = int(media_proc_cfg["merge_kernel_size"])
    patch_limit_on_one_side = int(media_proc_cfg["patch_limit_on_one_side"])
    fixed_output_tokens = media_proc_cfg.get("fixed_output_tokens")
    image_mean = list(media_proc_cfg["image_mean"])
    image_std = list(media_proc_cfg["image_std"])
    transparent_bg_config = media_proc_cfg.get("transparent_bg_config")

    items: list[MultimodalDataItem] = []
    grids: list[tuple[int, int, int]] = []
    decode_threads = envs.SGLANG_K3_VIDEO_DECODE_THREADS.get()

    for entry in videos:
        video_chunks = None
        content_digest = None
        req_cfg_hash = None
        if isinstance(entry, dict):
            if "video" not in entry:
                raise ValueError(
                    f"Unsupported Kimi-K3 encoder video item: {entry.keys()}"
                )
            video_chunks = entry.get("video_chunks")
            content_digest = entry.get("content_hash")
            req_cfg_hash = entry.get("media_proc_cfg_hash")
            video = entry["video"]
        else:
            video = entry

        if req_cfg_hash is not None and req_cfg_hash != expected_cfg_hash:
            raise InternalError(
                "Kimi-K3 P/E media_proc_cfg mismatch: "
                f"prefill sent {req_cfg_hash}, encoder has {expected_cfg_hash}"
            )

        if not video_chunks:
            # Direct call without pre-planned chunks: plan locally using K3's single source of truth.
            from sglang.srt.multimodal.processors.kimi_k3 import (
                _plan_k3_video_from_decoder,
            )

            plan = _plan_k3_video_from_decoder(video, media_proc_cfg)
            video_chunks = [
                {
                    "chunk_idx": c.chunk_idx,
                    "frame_indices": list(c.frame_indices),
                    "in_patch_limit": int(c.in_patch_limit),
                    "expected_grid_thw": list(c.grid_thw),
                    "expected_frame_size": [
                        int(plan.header.width),
                        int(plan.header.height),
                    ],
                    "expected_num_tokens": int(c.num_tokens),
                }
                for c in plan.chunks
            ]

        all_chunk_indices: list[list[int]] = []
        for chunk_pos, chunk in enumerate(video_chunks):
            if not isinstance(chunk, dict):
                raise ValueError(
                    f"Kimi-K3 video_chunks[{chunk_pos}] must be a dict, "
                    f"got {type(chunk).__name__}"
                )
            raw_indices = chunk.get("frame_indices")
            if not isinstance(raw_indices, (list, tuple)) or not raw_indices:
                raise BadRequestError(
                    f"Kimi-K3 video_chunks[{chunk_pos}] specified no frame_indices"
                )
            parsed_indices: list[int] = []
            for raw_idx in raw_indices:
                if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
                    raise ValueError(
                        f"Kimi-K3 video_chunks[{chunk_pos}] contains non-integer "
                        f"frame index: {raw_idx!r}"
                    )
                parsed_indices.append(int(raw_idx))
            all_chunk_indices.append(parsed_indices)

        unique_indices = sorted(
            {idx for indices in all_chunk_indices for idx in indices}
        )
        if not unique_indices:
            raise BadRequestError("Kimi-K3 video_chunks specified no frame_indices")

        total_frames = int(len(video))
        if total_frames <= 0:
            raise ValueError("Kimi-K3 video contains no decodable frames")
        min_idx, max_idx = unique_indices[0], unique_indices[-1]
        if min_idx < 0 or max_idx >= total_frames:
            raise ValueError(
                f"Kimi-K3 video_chunks frame_indices out of bounds: "
                f"min={min_idx}, max={max_idx}, video_total_frames={total_frames}"
            )

        try:
            if hasattr(video, "get_frames_as_tensor"):
                decoded = video.get_frames_as_tensor(
                    unique_indices, num_threads=decode_threads
                )
            elif hasattr(video, "get_frames_at"):
                decoded = video.get_frames_at(unique_indices)
            else:
                decoded = [video[i] for i in unique_indices]
        except RuntimeError as exc:
            if is_corrupt_video_error(exc):
                raise BadRequestError(CORRUPT_VIDEO_MESSAGE) from exc
            raise

        if len(decoded) != len(unique_indices):
            raise ValueError(
                f"Kimi-K3 video decoder returned {len(decoded)} frame(s) for "
                f"{len(unique_indices)} requested frame indices"
            )

        frame_map: dict[int, torch.Tensor] = {}
        for idx, raw_frame in zip(unique_indices, decoded):
            frame = (
                torch.from_numpy(raw_frame)
                if isinstance(raw_frame, np.ndarray)
                else raw_frame
            )
            if isinstance(frame, torch.Tensor):
                if frame.ndim != 3:
                    raise BadRequestError(
                        f"Expected 3D video frame, got shape {tuple(frame.shape)}"
                    )
                if frame.shape[-1] in (1, 3, 4) and frame.shape[0] not in (1, 3, 4):
                    frame = frame.permute(2, 0, 1)
                frame = frame.contiguous()
            else:
                frame = to_chw_uint8(frame)
            frame_map[idx] = frame

        for chunk_pos, (chunk, chunk_indices) in enumerate(
            zip(video_chunks, all_chunk_indices)
        ):
            chunk_frames = [frame_map[i] for i in chunk_indices]
            first_shape = tuple(chunk_frames[0].shape)
            for f in chunk_frames[1:]:
                if tuple(f.shape) != first_shape:
                    raise ValueError(
                        f"Kimi-K3 video chunk {chunk_pos} has inconsistent frame "
                        f"shapes: {tuple(f.shape)} != {first_shape}"
                    )
            stacked = torch.stack(chunk_frames, dim=0)  # [T_c, C, H, W] uint8
            height, width = int(stacked.shape[-2]), int(stacked.shape[-1])
            expected_frame_size = chunk.get("expected_frame_size")
            if expected_frame_size is not None:
                if (
                    not isinstance(expected_frame_size, (list, tuple))
                    or len(expected_frame_size) != 2
                ):
                    raise ValueError(
                        f"Kimi-K3 video chunk {chunk_pos} has invalid "
                        f"expected_frame_size: {expected_frame_size!r}"
                    )
                exp_w, exp_h = int(expected_frame_size[0]), int(expected_frame_size[1])
                if (width, height) != (exp_w, exp_h):
                    raise ValueError(
                        f"Kimi-K3 video chunk {chunk_pos} decoded frame dimensions "
                        f"mismatch on encoder: decoded ({width}, {height}), "
                        f"expected ({exp_w}, {exp_h})"
                    )
            in_patch_limit = int(
                chunk.get("in_patch_limit") or media_proc_cfg["in_patch_limit"]
            )
            resize_config = navit_resize_config(
                width,
                height,
                patch_size,
                merge_kernel_size,
                in_patch_limit,
                patch_limit_on_one_side,
                fixed_output_tokens,
            )
            _, gh, gw = _grid_thw_from_resize_config(resize_config, patch_size)
            grid_thw = (len(chunk_indices), int(gh), int(gw))
            expected_grid = chunk.get("expected_grid_thw")
            if (
                expected_grid is not None
                and tuple(int(v) for v in expected_grid) != grid_thw
            ):
                raise InternalError(
                    f"Kimi-K3 video chunk grid mismatch on encoder: "
                    f"computed {grid_thw}, expected {tuple(int(v) for v in expected_grid)}"
                )
            expected_num_tokens = chunk.get("expected_num_tokens")
            if expected_num_tokens is not None and int(
                resize_config["num_tokens"]
            ) != int(expected_num_tokens):
                raise ValueError(
                    f"Kimi-K3 video chunk {chunk_pos} token count mismatch on encoder: "
                    f"computed {int(resize_config['num_tokens'])}, "
                    f"expected {int(expected_num_tokens)}"
                )
            grid_tensor = torch.tensor([grid_thw], dtype=torch.int64)
            model_specific_data: dict[str, Any] = {
                "video_grid_thw": grid_tensor,
                "grid_thws": grid_tensor,
                DEFERRED_PREPROCESSING_KEY: KimiK3DeferredPreprocessing(
                    backend="gpu",
                    image_mean=image_mean,
                    image_std=image_std,
                    transparent_bg_config=transparent_bg_config,
                    resize_config=resize_config,
                    is_video_chunk=True,
                    version=(
                        FLOAT_PREPROCESSING_VERSION
                        if is_hip()
                        else DEFERRED_PREPROCESSING_VERSION
                    ),
                ),
            }
            if content_digest is not None:
                model_specific_data["content_digest"] = content_digest
            item = MultimodalDataItem(
                modality=Modality.VIDEO,
                feature=stacked,
                model_specific_data=model_specific_data,
            )
            items.append(item)
            grids.append(grid_thw)

    video_grid_thw = torch.tensor(grids, dtype=torch.int64)
    return EncoderPreprocessOutput(
        {
            "pixel_values_videos": [item.feature for item in items],
            "video_grid_thw": video_grid_thw,
            "grid_thws": video_grid_thw,
        },
        mm_items=items,
        item_sizes=[math.prod(grid) for grid in grids],
    )


def materialize_kimi_k3_cpu_features(items, image_processor) -> torch.Tensor:
    """Run the checkpoint's exact processor only on locally owned images."""
    medias = [{"type": "image", "image": to_pil_image(item.feature)} for item in items]

    output = image_processor.preprocess(medias, return_tensors="pt")
    expected_grids = torch.cat(
        [item.model_specific_data["grid_thws"] for item in items], dim=0
    )
    if not torch.equal(output["grid_thws"].cpu(), expected_grids.cpu()):
        raise ValueError("Kimi-K3 deferred CPU preprocessing produced wrong grids")
    return output["pixel_values"]


def materialize_kimi_k3_cpu_item_features(items, image_processor) -> list[torch.Tensor]:
    """Return exact checkpoint-processor features split by logical image."""
    pixel_values = materialize_kimi_k3_cpu_features(items, image_processor)
    patch_counts = [
        math.prod(item.model_specific_data["grid_thws"][0].tolist()) for item in items
    ]
    if sum(patch_counts) != pixel_values.shape[0]:
        raise ValueError(
            "Kimi-K3 processor feature length does not match image grids: "
            f"{pixel_values.shape[0]} != {sum(patch_counts)}"
        )
    return list(pixel_values.split(patch_counts))


def to_pil_image(image: Union[torch.Tensor, Image.Image]) -> Image.Image:
    """The image as the checkpoint's CPU processor takes it; tensors stay exact."""
    if isinstance(image, Image.Image):
        return image
    if not isinstance(image, torch.Tensor) or image.dtype != torch.uint8:
        raise TypeError("Kimi CPU preprocessing expects PIL or uint8 tensors")
    array = to_hwc_uint8(image).numpy()
    channels = array.shape[-1]
    if channels == 1:
        return Image.fromarray(array[..., 0], mode="L")
    if channels == 3:
        return Image.fromarray(array, mode="RGB")
    if channels == 4:
        return Image.fromarray(array, mode="RGBA")
    raise ValueError(f"Unsupported Kimi image channel count: {channels}")


def to_hwc_uint8(image: Union[torch.Tensor, Image.Image]) -> torch.Tensor:
    """Stage an exact CPU image without doing resize/normalize work."""
    if isinstance(image, Image.Image):
        has_alpha = image.mode != "RGB" and (
            "A" in image.getbands() or "transparency" in image.info
        )
        array = np.array(image.convert("RGBA" if has_alpha else "RGB"), copy=True)
        return torch.from_numpy(array)

    if image.dtype != torch.uint8:
        raise ValueError(
            f"Kimi-K3 preprocessing expects raw uint8 pixels, got {image.dtype}"
        )
    if image.dim() == 2:
        image = image.unsqueeze(-1)
    elif image.dim() == 3 and image.shape[0] in (1, 3, 4):
        image = image.permute(1, 2, 0)
    if image.shape[-1] == 1:
        image = image.repeat(1, 1, 3)
    return image.cpu().contiguous()


# Modes whose resize followed by ``fill_transparent_bg_with``'s conversion equals
# converting first and resizing as RGB or RGBA: L channels resample alike, and
# Pillow premultiplies LA exactly as it does RGBA.
_CONVERT_BEFORE_RESIZE = {"RGB": "RGB", "RGBA": "RGBA", "L": "RGB", "LA": "RGBA"}


def _pil_source_pixels(image: Image.Image, resize_config: dict) -> np.ndarray:
    """HWC uint8 RGB or RGBA that resizes to what the checkpoint composites.

    The checkpoint resizes in the source mode and converts afterwards. Other
    modes (nearest-neighbor P and 1, a transparency key, CMYK, 16-bit) are
    resized on the host with the checkpoint's own call, so the GPU only
    composites, pads and normalizes.
    """
    mode = _CONVERT_BEFORE_RESIZE.get(image.mode)
    if mode is None or (image.mode == "L" and "transparency" in image.info):
        size = (resize_config["new_width"], resize_config["new_height"])
        image = image.resize(size, resample=Image.Resampling.BICUBIC)
        has_alpha = "A" in image.getbands() or "transparency" in image.info
        mode = "RGBA" if has_alpha else "RGB"
    return np.array(image.convert(mode), copy=True)


def to_chw_uint8(
    image: Union[torch.Tensor, Image.Image],
    resize_config: Optional[dict] = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Stage a K3 image as CHW uint8 RGB or RGBA for ``k3_source_hwc``."""
    if isinstance(image, Image.Image):
        if resize_config is None:
            resize_config = {"new_width": image.width, "new_height": image.height}
        image = torch.from_numpy(_pil_source_pixels(image, resize_config))
        image = image.permute(2, 0, 1)

    if image.dtype != torch.uint8:
        raise ValueError(
            f"Kimi-K3 preprocessing expects raw uint8 pixels, got {image.dtype}"
        )
    if image.dim() == 2:
        image = image.unsqueeze(0)
    if image.shape[0] == 1:
        image = image.repeat(3, 1, 1)
    if device is not None:
        image = image.to(device)
    return image


def k3_source_hwc(
    image: Union[torch.Tensor, Image.Image], resize_config: dict
) -> torch.Tensor:
    return to_chw_uint8(image, resize_config).permute(1, 2, 0)


@functools.lru_cache(maxsize=1)
def _alpha_fractions() -> torch.Tensor:
    # The checkpoint's alpha.astype(np.float32) / 255.0, a true float32 division.
    return torch.from_numpy(np.arange(256, dtype=np.float32) / 255.0)


def _background(
    bg_config: dict, height: int, width: int, device: torch.device
) -> torch.Tensor:
    pattern = bg_config.get("pattern", "black")
    if pattern == "chessboard":
        square = bg_config.get("chessboard_square_size", 16)
        white = float(bg_config.get("chessboard_white_value", 255))
        gray = float(bg_config.get("chessboard_gray_value", 200))
        top_left = bg_config.get("chessboard_square_on_top_left", True)
        ys = torch.arange(height, device=device) // square
        xs = torch.arange(width, device=device) // square
        parity = (ys.unsqueeze(1) + xs.unsqueeze(0)) % 2
        background = torch.where(parity == (1 if top_left else 0), gray, white)
        return background.unsqueeze(-1)
    values = {"white": 255.0, "black": 0.0, "gray": 128.0}
    if pattern not in values:
        raise ValueError(f"Invalid background pattern: {pattern}")
    return torch.full((1, 1, 1), values[pattern], device=device)


def composite_transparent_bg(
    rgba: torch.Tensor, bg_config: Union[dict, None]
) -> torch.Tensor:
    """Flatten resized HWC uint8 RGBA to RGB as ``fill_transparent_bg_with`` does.

    Same float32 operations in the same order as the checkpoint's numpy code,
    each correctly rounded, then truncated to uint8: the result is bit-exact.
    """
    rgb = rgba[..., :3]
    if bg_config is None:
        return rgb
    height, width = rgba.shape[:2]
    background = _background(bg_config, height, width, rgba.device)
    alpha = _alpha_fractions().to(rgba.device)[rgba[..., 3:].long()]
    result = alpha * rgb
    result += (1 - alpha) * background
    return result.to(torch.uint8)


def fill_transparent_bg(x: torch.Tensor, bg_config: Union[dict, None]) -> torch.Tensor:
    from sglang.srt.multimodal.kimi_float_image_preprocess import (
        fill_transparent_bg as fill,
    )

    return fill(x, bg_config)


def normalization_tensors(
    image_mean: list[float],
    image_std: list[float],
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    scale = torch.tensor(
        [1.0 / (255.0 * std) for std in image_std],
        device=device,
        dtype=torch.float32,
    ).view(1, 3, 1, 1)
    bias = torch.tensor(
        [-mean / std for mean, std in zip(image_mean, image_std)],
        device=device,
        dtype=torch.float32,
    ).view(1, 3, 1, 1)
    return scale, bias
