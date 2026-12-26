"""Kimi K3 multimodal processor.

GPU image preprocessing dedicated to K3: unlike the K2.5 wrapper it keeps
the alpha channel through the bicubic resize and then composites RGBA
images onto the checkpoint-configured background
(``transparent_bg_config`` with ``transparent_bg_fill_stage ==
"after_resize"`` in preprocessor_config.json), instead of dropping alpha
at load time.
"""

import asyncio
import functools
import hashlib
import io
import logging
import math
import re
import struct
import threading
import time
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from http import HTTPStatus
from typing import Any, Dict, List, Literal, Optional, Union

import numpy as np
import torch
from fastapi import HTTPException
from PIL import Image
from sglang.srt import platforms
from sglang.srt.cache_accounting.multimodal import CacheArtifactIdentity
from sglang.srt.entrypoints.openai.serving_kimi_k3 import KIMI_K3_VIDEO_SLOT
from sglang.srt.environ import envs
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.models.kimi_k3 import (
    KimiK3ForConditionalGeneration,
    KimiK31ForConditionalGeneration,
)
from sglang.srt.multimodal import kimi_float_image_preprocess
from sglang.srt.multimodal.cache import (
    CONTENT_HASH_PREFIX,
    build_artifact_key,
    parse_content_hash,
    resolve_multimodal_item_hash,
    snapshot_media,
)
from sglang.srt.multimodal.cache.digest import structured_digest
from sglang.srt.multimodal.demand_preprocess import (
    DemandImageSources,
    DemandVideoChunkMeta,
)
from sglang.srt.multimodal.kimi_k3_image_processing import (
    DEFERRED_PREPROCESSING_KEY,
    DEFERRED_PREPROCESSING_VERSION,
    FLOAT_PREPROCESSING_VERSION,
    KimiK3DeferredPreprocessing,
    composite_transparent_bg,
    k3_source_hwc,
    kimi_k3_media_proc_cfg_hash,
    to_chw_uint8,
    to_hwc_uint8,
    to_pil_image,
)
from sglang.srt.multimodal.media_artifacts import (
    MediaArtifactCacheMixin,
    MediaArtifactInput,
)
from sglang.srt.multimodal.media_artifacts.kimi_k3 import (
    KimiK3ImagePreprocessArtifact,
    KimiK3PreprocessConfig,
    KimiK3ResizeConfig,
)
from sglang.srt.multimodal.media_io import (
    ImageData,
    get_video_bytes,
    load_image,
    load_video,
)
from sglang.srt.multimodal.mm_utils import has_valid_data
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor as SGLangBaseProcessor,
)
from sglang.srt.multimodal.processors.base_processor import (
    MultimodalSpecialTokens,
)
from sglang.srt.multimodal.processors.kimi_common import (
    KimiGridMMDataMixin,
    KimiLoadedImage,
    kimi_image_identity,
    unwrap_kimi_images,
)
from sglang.srt.multimodal.processors.kimi_k25 import (
    KimiGPUProcessorWrapper,
    _get_image_dimensions,
    _gpu_preprocess_images,
    _grid_thw_from_resize_config,
    navit_resize_config,
    normalization_lut,
)
from sglang.srt.multimodal.serving_preprocessing import (
    is_cuda_out_of_memory,
    retry_on_cpu_after_gpu_oom,
)
from sglang.srt.multimodal.transport.cuda_ipc import (
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
)
from sglang.srt.multimodal.transport.host_copy import copy_to_host
from sglang.srt.runtime_context import get_serving
from sglang.srt.utils import is_cuda, is_hip
from sglang.srt.utils.common import CORRUPT_VIDEO_MESSAGE, is_corrupt_video_error
from sglang.srt.utils.video_decoder import VideoDecoderWrapper

logger = logging.getLogger(__name__)

# Pillow releases the GIL while resizing; one worker per frame of a temporal chunk.
_FRAME_RESIZE_POOL = ThreadPoolExecutor(
    max_workers=4, thread_name_prefix="sglang-k3-frame-resize"
)
# One thread: a CPU redo after an inline GPU OOM keeps the one-worker limit and
# leaves the IO pool to decoding.
_CPU_REDO_POOL = ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="sglang-k3-cpu-redo"
)
_LUT_CHANNELS = torch.arange(3).view(1, 3, 1, 1)

IMAGE_PREPROCESS_MODES = ("auto", "cpu", "gpu")


def _resolve_image_preprocess_mode() -> str:
    """Read and validate ``SGLANG_K3_IMAGE_PREPROCESS_MODE``.

    An unrecognized value fails here, at processor construction, rather than
    silently falling back to one of the arms -- a typo in the launch command
    would otherwise look exactly like the mode working.
    """
    mode = (envs.SGLANG_K3_IMAGE_PREPROCESS_MODE.get() or "auto").strip().lower()
    if mode not in IMAGE_PREPROCESS_MODES:
        raise ValueError(
            "SGLANG_K3_IMAGE_PREPROCESS_MODE must be one of "
            f"{', '.join(IMAGE_PREPROCESS_MODES)}; got {mode!r}"
        )
    return mode


@dataclass(frozen=True)
class _K3EncodedImage:
    """Raw image bytes plus header geometry, not yet decoded.

    Under the "auto" GPU budget the decode backend is part of the decision:
    nvJPEG decodes straight into GPU memory, so a request routed to the CPU
    must never reach it. This carries a cache miss from snapshot to the point
    where the whole batch's backend is chosen.
    """

    data: bytes
    width: int
    height: int
    channels: int


def _probe_encoded_image(data: bytes) -> Optional[_K3EncodedImage]:
    """Read width/height/alpha from the image header without decoding pixels.

    Returns None for anything PIL cannot identify, so the caller falls back to
    the regular decode path and keeps its error semantics unchanged.
    """
    try:
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
            has_alpha = image.mode != "RGB" and (
                "A" in image.getbands() or "transparency" in image.info
            )
    except Exception:
        return None
    return _K3EncodedImage(data, int(width), int(height), 4 if has_alpha else 3)


def _retain_image_source(source: Any, payload: bytes) -> Optional[Any]:
    """Replace a request image's URL/data with its downloaded bytes.

    The envelope and every preprocess option stay, so the artifact key is the
    request's; materialization then never fetches the URL a second time.
    """
    if isinstance(source, ImageData):
        return replace(source, url=payload)
    if isinstance(source, (str, bytes, bytearray)):
        return payload
    if isinstance(source, Mapping) and "format" not in source:
        if "url" in source:
            return {**source, "url": payload}
        if "image" in source:
            return {**source, "image": payload}
    return None


def _image_geometry(image) -> tuple[int, int, int]:
    """(width, height, channels) for an encoded, PIL, or CHW tensor image."""
    if isinstance(image, _K3EncodedImage):
        return image.width, image.height, image.channels
    width, height = _get_image_dimensions(image)
    if isinstance(image, torch.Tensor):
        channels = 3 if image.dim() == 2 or image.shape[0] == 1 else image.shape[0]
        return int(width), int(height), int(channels)
    has_alpha = image.mode != "RGB" and (
        "A" in image.getbands() or "transparency" in image.info
    )
    return int(width), int(height), 4 if has_alpha else 3


def _estimate_gpu_preprocess_bytes(images, config) -> int:
    """Rough peak GPU bytes for preprocessing ``images`` on the GPU path.

    Per image: the decoded uint8 source and its copy in the same-size
    ``torch.cat`` batch (2 * C * W * H), plus the fp32 resized image, its
    patchified copy and the final concat (3 * 3 * padded * 4 bytes). The fp32
    resize scratch is capped at 1 GiB by ``_resize_bicubic_chunked`` and is
    ignored. This sits on the high side of what was measured: 40x 8192x8192
    held 15 GiB when it OOMed, against ~32 GiB estimated here.
    """
    total = 0
    for image in images:
        width, height, channels = _image_geometry(image)
        resize = navit_resize_config(
            width,
            height,
            config.patch_size,
            config.merge_kernel_size,
            config.in_patch_limit,
            config.patch_limit_on_one_side,
            config.fixed_output_tokens,
        )
        padded = (resize["new_width"] + resize["pad_width"]) * (
            resize["new_height"] + resize["pad_height"]
        )
        total += 2 * channels * width * height + 3 * 3 * padded * 4
    return total


def _decode_encoded_image(image, gpu_image_decode):
    """Decode an ``_K3EncodedImage`` with an explicit backend; pass others through."""
    if not isinstance(image, _K3EncodedImage):
        return image
    from sglang.srt.multimodal.media_budget import decoding_admitted_media

    with decoding_admitted_media(image.data):
        decoded, _ = load_image(
            image.data, gpu_image_decode, apply_exif_orientation=False
        )
    if isinstance(decoded, Image.Image):
        decoded.load()
    return decoded


def _apply_k3_video_config_overrides(media_proc_cfg: dict) -> dict:
    """Let env vars override the checkpoint's own video sampling config.

    ``media_proc_cfg`` ships entirely from the checkpoint's
    ``trust_remote_code`` processor -- not from sglang, and not necessarily
    from any specific file sglang controls -- so there is normally no way to
    tune it short of locating and editing that checkpoint-side source. Each
    override is applied independently and only when its env var is set.
    """
    media_proc_cfg = dict(media_proc_cfg)
    overrides = {
        "sample_fps": envs.SGLANG_K3_VIDEO_SAMPLE_FPS.get(),
        "max_num_frames_each_video": envs.SGLANG_K3_VIDEO_MAX_NUM_FRAMES.get(),
        "in_patch_limit_video": envs.SGLANG_K3_VIDEO_IN_PATCH_LIMIT.get(),
    }
    applied = {key: value for key, value in overrides.items() if value is not None}
    if applied:
        media_proc_cfg.update(applied)
        logger.info("Kimi-K3 video media_proc_cfg overridden via env vars: %s", applied)
    return media_proc_cfg


def _encode_k3_special_tokens(tokenizer, text: str) -> list[int]:
    """Encode K3 control tokens without allowing them to be BPE-split."""
    try:
        return list(tokenizer.encode(text, allowed_special="all"))
    except TypeError:
        # Keep the helper usable with lightweight tokenizer stubs in CPU tests.
        return list(tokenizer.encode(text))


@dataclass(frozen=True)
class _KimiK3VisualItem:
    """One MoonViT input grid derived from an image or a video chunk."""

    media_type: Literal["image", "video"]
    frames: tuple[Any, ...]
    source_index: int
    in_patch_limit: int
    timestamp_text: str = ""
    # Digest of the input bytes an image or video was loaded from; video chunks
    # combine this with chunk_frame_indices + frame_size for origin-based identity.
    content_digest: Optional[str] = None
    chunk_frame_indices: Optional[tuple[int, ...]] = None
    frame_size: Optional[tuple[int, int]] = None
    # Request-level preprocess options (e.g. detail="high") preserved for image
    # items in mixed image+video requests so _visual_item_digest matches the
    # pure-image and header-metadata paths bit-for-bit.
    preprocess_kwargs: Optional[Mapping[str, Any]] = None

    @property
    def size(self) -> tuple[int, int]:
        if self.frame_size is not None:
            return self.frame_size
        return _get_image_dimensions(self.frames[0])


@dataclass(frozen=True)
class KimiK3VideoHeader:
    """Container-header metadata probed from encoded video bytes without pixel decode."""

    total_frames: int
    avg_fps: float
    width: int
    height: int


@dataclass(frozen=True)
class KimiK3VideoChunkPlan:
    chunk_idx: int
    frame_indices: tuple[int, ...]
    timestamp_text: str
    in_patch_limit: int
    resize_config: dict
    grid_thw: tuple[int, int, int]
    num_tokens: int


@dataclass(frozen=True)
class KimiK3VideoPlan:
    header: KimiK3VideoHeader
    sampled_nframes: int
    frame_indices: tuple[int, ...]
    per_frame_limit: int
    chunks: tuple[KimiK3VideoChunkPlan, ...]


_VIDEO_HEADER_MAX_DEMUX_PACKETS = 100_000
_VIDEO_HEADER_DEMUX_TIMEOUT_S = 5.0
_ISOBMFF_TOP_LEVEL_TYPES = frozenset(
    (b"ftyp", b"moov", b"mdat", b"free", b"skip", b"wide", b"uuid", b"pdin", b"styp")
)


@dataclass(frozen=True)
class _MP4VideoTrackTraits:
    """Lightweight ISOBMFF traits parsed from MP4/MOV headers without pixel decode."""

    has_rotation: bool = False
    has_exotic_elst: bool = False
    has_media_time_elst: bool = False
    is_vfr_stts: bool = False


def _iter_isobmff_boxes(data: bytes, start: int, end: int):
    """Yield ``(box_type, payload_start, payload_end)`` for sibling ISOBMFF boxes."""
    pos = start
    while pos + 8 <= end:
        size, btype = struct.unpack_from(">I4s", data, pos)
        hdr = 8
        if size == 1:
            if pos + 16 > end:
                break
            size = struct.unpack_from(">Q", data, pos + 8)[0]
            hdr = 16
        elif size == 0:
            size = end - pos
        if size < hdr or pos + size > end:
            break
        yield btype, pos + hdr, pos + size
        pos += size


def _inspect_mp4_video_track_boxes(payload: bytes) -> _MP4VideoTrackTraits:
    """Inspect MP4/MOV video track boxes for rotation, edit lists, and VFR stts."""
    if len(payload) < 12 or payload[4:8] not in _ISOBMFF_TOP_LEVEL_TYPES:
        return _MP4VideoTrackTraits()

    moov_range = None
    for btype, pstart, pend in _iter_isobmff_boxes(payload, 0, len(payload)):
        if btype == b"moov":
            moov_range = (pstart, pend)
            break
    if moov_range is None:
        return _MP4VideoTrackTraits()

    mvhd_timescale = 0
    traks: list[tuple[int, int]] = []
    for btype, pstart, pend in _iter_isobmff_boxes(payload, *moov_range):
        if btype == b"mvhd" and pend - pstart >= 16:
            ver = payload[pstart]
            ts_off = pstart + (20 if ver == 1 else 12)
            if ts_off + 4 <= pend:
                mvhd_timescale = struct.unpack_from(">I", payload, ts_off)[0]
        elif btype == b"trak":
            traks.append((pstart, pend))

    for tstart, tend in traks:
        tkhd_range = None
        edts_range = None
        mdia_range = None
        for btype, pstart, pend in _iter_isobmff_boxes(payload, tstart, tend):
            if btype == b"tkhd":
                tkhd_range = (pstart, pend)
            elif btype == b"edts":
                edts_range = (pstart, pend)
            elif btype == b"mdia":
                mdia_range = (pstart, pend)
        if mdia_range is None:
            continue

        is_video = False
        mdhd_timescale = 0
        minf_range = None
        for btype, pstart, pend in _iter_isobmff_boxes(payload, *mdia_range):
            if btype == b"hdlr" and pend - pstart >= 12:
                if payload[pstart + 8 : pstart + 12] == b"vide":
                    is_video = True
            elif btype == b"mdhd" and pend - pstart >= 20:
                ver = payload[pstart]
                ts_off = pstart + (20 if ver == 1 else 12)
                if ts_off + 4 <= pend:
                    mdhd_timescale = struct.unpack_from(">I", payload, ts_off)[0]
            elif btype == b"minf":
                minf_range = (pstart, pend)
        if not is_video:
            continue

        has_rotation = False
        if tkhd_range is not None:
            tp, te = tkhd_range
            if te - tp >= 76:
                ver = payload[tp]
                mat_off = tp + (52 if ver == 1 else 40)
                if mat_off + 36 <= te:
                    matrix = struct.unpack_from(">9i", payload, mat_off)
                    # Non-zero off-diagonal terms (b, c) indicate 90/270 rotation
                    # (or shear) where coded vs display dimensions diverge.
                    if matrix[1] != 0 or matrix[3] != 0:
                        has_rotation = True

        is_vfr_stts = False
        has_ctts = False
        stts_samples = 0
        stts_duration = 0
        if minf_range is not None:
            stbl_range = None
            for btype, pstart, pend in _iter_isobmff_boxes(payload, *minf_range):
                if btype == b"stbl":
                    stbl_range = (pstart, pend)
                    break
            if stbl_range is not None:
                for btype, pstart, pend in _iter_isobmff_boxes(payload, *stbl_range):
                    if btype == b"ctts":
                        has_ctts = True
                    elif btype == b"stts" and pend - pstart >= 8:
                        entry_count = struct.unpack_from(">I", payload, pstart + 4)[0]
                        first_delta = None
                        off = pstart + 8
                        for _ in range(min(entry_count, 65536)):
                            if off + 8 > pend:
                                break
                            sc, sd = struct.unpack_from(">II", payload, off)
                            off += 8
                            if sc > 0:
                                stts_samples += sc
                                stts_duration += sc * sd
                                if sd > 0:
                                    if first_delta is None:
                                        first_delta = sd
                                    elif sd != first_delta:
                                        is_vfr_stts = True
                                        break

        has_exotic_elst = False
        has_media_time_elst = False
        if edts_range is not None:
            for btype, pstart, pend in _iter_isobmff_boxes(payload, *edts_range):
                if btype != b"elst" or pend - pstart < 8:
                    continue
                ver = payload[pstart]
                entry_count = struct.unpack_from(">I", payload, pstart + 4)[0]
                if entry_count == 0:
                    continue
                if entry_count > 1:
                    has_exotic_elst = True
                    break
                entry_size = 20 if ver == 1 else 12
                if pstart + 8 + entry_size > pend:
                    has_exotic_elst = True
                    break
                if ver == 1:
                    seg_dur, media_time = struct.unpack_from(">Qq", payload, pstart + 8)
                    rate_int, rate_frac = struct.unpack_from(
                        ">hh", payload, pstart + 24
                    )
                else:
                    seg_dur, media_time = struct.unpack_from(">Ii", payload, pstart + 8)
                    rate_int, rate_frac = struct.unpack_from(
                        ">hh", payload, pstart + 16
                    )
                if media_time < 0 or (rate_int, rate_frac) != (1, 0):
                    has_exotic_elst = True
                    break
                if media_time > 0:
                    has_media_time_elst = True
                    if not has_ctts:
                        # Positive media_time without B-frame composition offsets
                        # trims leading frames from presentation.
                        has_exotic_elst = True
                        break
                if (
                    mvhd_timescale > 0
                    and mdhd_timescale > 0
                    and stts_samples > 0
                    and stts_duration > 0
                ):
                    elst_dur_s = seg_dur / mvhd_timescale
                    media_dur_s = stts_duration / mdhd_timescale
                    frame_dur_s = media_dur_s / stts_samples
                    if abs(elst_dur_s - media_dur_s) >= 0.5 * frame_dur_s:
                        has_exotic_elst = True
                        break

        return _MP4VideoTrackTraits(
            has_rotation=has_rotation,
            has_exotic_elst=has_exotic_elst,
            has_media_time_elst=has_media_time_elst,
            is_vfr_stts=is_vfr_stts,
        )

    return _MP4VideoTrackTraits()


def _probe_video_metadata(payload: bytes) -> Optional[KimiK3VideoHeader]:
    """Read (total_frames, avg_fps, width, height) from container headers only.

    Uses ISOBMFF box checks plus PyAV demux without calling
    ``container.decode()`` so zero pixels are decoded and no temporary files
    are written. Returns ``None`` whenever the container cannot be probed or
    exhibits exotic traits whose exact frame count, FPS, or display dimensions
    depend on the active decoder backend (edit-list trims/delays, VFR, or
    90/270° display-matrix rotation), so the caller can run the lightweight
    decoder metadata probe or fall back cleanly.
    """
    from sglang.srt.utils.video_metadata_fallback import _positive_rate

    try:
        import av
    except ImportError:
        return None

    traits = _inspect_mp4_video_track_boxes(payload)
    if traits.has_rotation or traits.has_exotic_elst or traits.is_vfr_stts:
        return None

    try:
        with av.open(io.BytesIO(payload), mode="r") as container:
            if not container.streams.video:
                return None
            stream = container.streams.video[0]
            width = int(stream.codec_context.width or 0)
            height = int(stream.codec_context.height or 0)
            if width <= 0 or height <= 0:
                return None

            # Reject rotated streams: display-matrix handling is backend-dependent
            # (TorchCodec auto-rotates 90/270° frames; PyAV/decord keep coded WxH).
            for key, value in (stream.metadata or {}).items():
                if str(key).lower() == "rotate":
                    try:
                        if abs(float(value)) % 360.0 not in (0.0, 180.0):
                            return None
                    except (TypeError, ValueError):
                        return None
            side_data = getattr(stream, "side_data", None)
            if side_data and any(
                "DISPLAYMATRIX" in str(sd).upper() for sd in side_data
            ):
                return None
            if stream.start_time is not None and stream.start_time != 0:
                return None

            total_frames = int(stream.frames or 0)
            if total_frames > 0:
                if traits.has_media_time_elst:
                    # Verify edit list media_time only compensates B-frame CTS
                    # rather than trimming leading frames (which yields pts < 0).
                    checked = 0
                    for pkt in container.demux(stream):
                        if pkt.size > 0:
                            if pkt.pts is not None and pkt.pts < 0:
                                return None
                            checked += 1
                            if checked >= 8:
                                break
            else:
                # Container header omitted frame count (e.g. MKV/WebM/fMP4):
                # count non-empty demuxed packets without decoding pixels.
                # Note: Matroska H.264 B-frame reorder packets have pkt.dts=None
                # with pkt.size>0 and valid pkt.pts, whereas flush packets have
                # pkt.size==0; count by pkt.size > 0 so DTS-missing MKVs stay exact.
                deadline = time.monotonic() + _VIDEO_HEADER_DEMUX_TIMEOUT_S
                total_frames = 0
                timestamps: list[int] = []
                for pkt in container.demux(stream):
                    if pkt.size > 0:
                        total_frames += 1
                        if total_frames > _VIDEO_HEADER_MAX_DEMUX_PACKETS:
                            return None
                        ts = pkt.pts if pkt.pts is not None else pkt.dts
                        if ts is not None:
                            if ts < 0:
                                return None
                            timestamps.append(int(ts))
                    if (total_frames & 0x3FF) == 0 and time.monotonic() > deadline:
                        return None
                if len(timestamps) >= 3:
                    timestamps.sort()
                    min_delta = None
                    max_delta = None
                    for i in range(len(timestamps) - 1):
                        delta = timestamps[i + 1] - timestamps[i]
                        if delta > 0:
                            if min_delta is None or delta < min_delta:
                                min_delta = delta
                            if max_delta is None or delta > max_delta:
                                max_delta = delta
                    # Allow 1-tick container quantization jitter (e.g. 33/34ms
                    # for 30fps in 1ms MKV timebase), but fall back for VFR.
                    if (
                        min_delta is not None
                        and max_delta is not None
                        and max_delta > min_delta + 1
                        and max_delta > min_delta * 1.05
                    ):
                        return None
            if total_frames <= 0:
                return None

            average_rate = _positive_rate(stream.average_rate)
            stream_duration = (
                _positive_rate(stream.duration * stream.time_base)
                if stream.duration is not None and stream.time_base is not None
                else None
            )
            container_duration = (
                _positive_rate(container.duration / 1_000_000.0)
                if container.duration is not None
                else None
            )
            duration = stream_duration or container_duration
            guessed_rate = _positive_rate(stream.guessed_rate)

            if (
                average_rate is not None
                and guessed_rate is not None
                and abs(average_rate - guessed_rate) / max(average_rate, guessed_rate)
                > 0.02
            ):
                return None
            if (
                stream_duration is not None
                and average_rate is not None
                and abs(total_frames - stream_duration * average_rate) >= 0.5
            ):
                return None
            if (
                stream_duration is None
                and container_duration is not None
                and average_rate is not None
                and abs(total_frames - container_duration * average_rate)
                > max(1.5, 0.02 * total_frames)
            ):
                return None

            avg_fps = (
                average_rate
                or (_positive_rate(total_frames / duration) if duration else None)
                or guessed_rate
            )
            if avg_fps is None or avg_fps <= 0:
                return None
            return KimiK3VideoHeader(
                total_frames=total_frames,
                avg_fps=float(avg_fps),
                width=width,
                height=height,
            )
    except Exception:
        return None


def _probe_video_metadata_from_decoder(payload: bytes) -> Optional[KimiK3VideoHeader]:
    """Read exact ``(total_frames, avg_fps, width, height)`` via ``VideoDecoderWrapper``.

    Runs CPU metadata inspection (zero ViT, zero GPU, zero multi-frame pixel
    decode; under TorchCodec this scans container packet metadata in ~1-3ms
    with zero pixel decoding). Always closes the decoder before returning.
    Returns ``None`` on unreadable/corrupt video or missing decoder backend.
    """
    from sglang.srt.multimodal.media_budget import decoding_admitted_media

    video = None
    try:
        with decoding_admitted_media(payload):
            video = VideoDecoderWrapper(payload, device="cpu")
        total_frames = int(len(video))
        avg_fps = float(getattr(video, "avg_fps", 0) or 0)
        if total_frames <= 0 or not math.isfinite(avg_fps) or avg_fps <= 0:
            return None
        height, width = video.frame_shape
        if height <= 0 or width <= 0:
            return None
        return KimiK3VideoHeader(
            total_frames=total_frames,
            avg_fps=avg_fps,
            width=int(width),
            height=int(height),
        )
    except MemoryError:
        raise
    except Exception:
        return None
    finally:
        close = getattr(video, "close", None)
        if callable(close):
            close()


def _probe_video_header_for_planner(payload: bytes) -> Optional[KimiK3VideoHeader]:
    """Probe video metadata with guaranteed parity against ``VideoDecoderWrapper``.

    When TorchCodec is the active decoder backend, ``VideoDecoderWrapper``
    performs a zero-pixel-decode CPU metadata scan (~1-3ms, zero GPU, zero
    temp files) that matches non-EPD P, PD D, and E bit-for-bit across standard
    CFR, NTSC rational rates, edit-list MP4s, DTS-missing MKVs, VFR containers,
    and rotated display-matrix videos without FPS rounding drift.

    On non-TorchCodec backends (e.g. decord or PyAV-only test environments),
    fast container-header probing runs first and falls back to the active
    decoder metadata probe whenever exotic traits are detected.
    """
    from sglang.srt.utils import video_decoder

    if video_decoder._BACKEND == "torchcodec":
        header = _probe_video_metadata_from_decoder(payload)
        if header is not None:
            return header
        return None

    header = _probe_video_metadata(payload)
    if header is not None:
        return header
    return _probe_video_metadata_from_decoder(payload)


def _k3_sample_count(total_frames: int, avg_fps: float, media_proc_cfg: dict) -> int:
    if total_frames <= 0:
        raise ValueError("Kimi-K3 video input must contain at least one frame.")
    if not math.isfinite(avg_fps) or avg_fps <= 0:
        raise ValueError("Kimi-K3 video input must report a positive frame rate.")

    sample_fps = min(float(media_proc_cfg.get("sample_fps", 8.0)), avg_fps)
    sampled_nframes = max(round(total_frames * sample_fps / avg_fps), 1)
    max_frames = media_proc_cfg.get("max_num_frames_each_video")
    if max_frames is not None:
        sampled_nframes = min(sampled_nframes, max(1, int(max_frames)))
    return min(sampled_nframes, total_frames)


def _check_k3_frame_limit(total_sampled_frames: int, video_count: int) -> None:
    max_sampled_frames = envs.SGLANG_K3_VIDEO_MAX_SAMPLED_FRAMES.get()
    if 0 < max_sampled_frames < total_sampled_frames:
        raise HTTPException(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            detail=(
                "Kimi-K3 video request rejected: "
                f"{video_count} video(s) in this request "
                f"sampled {total_sampled_frames} frames total, "
                "exceeding this server's "
                "SGLANG_K3_VIDEO_MAX_SAMPLED_FRAMES="
                f"{max_sampled_frames} safety limit -- this is "
                "checked cumulatively across every video in the "
                "request, not per video. This backend cannot "
                "process this request right now -- retry "
                "against a different backend, or send fewer/"
                "shorter videos per request."
            ),
        )


_register_video = ContextVar("kimi_k3_register_video", default=None)


def _close_video(video):
    try:
        close = getattr(video, "close", None)
        if close is not None:
            close()
    except Exception:
        logger.warning("Failed to close Kimi-K3 video decoder", exc_info=True)


@contextmanager
def _video_jobs(executor):
    """Own decoders from load until their final executor job finishes."""
    videos = {}
    jobs = set()
    active = Counter()
    remaining = Counter()
    lock = threading.Lock()
    finished = False

    def register(video):
        # MediaThreadPool copies this context to loaders. A sibling may fail
        # or the request may be cancelled before this loader returns.
        with lock:
            if not finished:
                videos[id(video)] = video
                return
        _close_video(video)

    def submit(function, source, *args, **kwargs):
        admission = function is _admit_k3_videos
        if admission:
            for video in source:
                register(video)
            remaining.update(map(id, source))
        keys = set(map(id, source)) if admission else {id(source)}
        job = executor.submit(function, source, *args, **kwargs)
        with lock:
            jobs.add(job)
            active.update(keys)

        def done(future):
            # The asyncio waiter can finish before the worker. Keep a shared
            # decoder open until every submitted reader has stopped.
            with lock:
                jobs.remove(future)
                active.subtract(keys)
                if not admission:
                    remaining[id(source)] -= 1
                idle = take_idle(keys)
            for video in idle:
                _close_video(video)

        job.add_done_callback(done)
        return asyncio.wrap_future(job)

    def take_idle(keys):
        return [
            videos.pop(key)
            for key in keys
            if not active[key] and (finished or not remaining[key])
        ]

    token = _register_video.set(register)
    try:
        yield submit
    finally:
        _register_video.reset(token)
        with lock:
            finished = True
            pending = tuple(jobs)
            idle = take_idle(set(videos))
        for job in pending:
            job.cancel()
        for video in idle:
            _close_video(video)


def _admit_k3_videos(videos, media_proc_cfg: dict, *, slot_config=None):
    """Reject the entire request before any worker starts fetching frame batches."""
    total = 0
    plans = []
    for video in videos:
        num_frames = len(video)
        fps = float(getattr(video, "avg_fps", 0) or 0)
        if slot_config is None:
            # Geometry is read from the decoded frames on the shared-pad path.
            total += _k3_sample_count(num_frames, fps, media_proc_cfg)
            plans.append((num_frames, fps))
        else:
            height, width = video.frame_shape
            indices, resize_config = _plan_k3_slot_video(
                num_frames, fps, width, height, media_proc_cfg, slot_config
            )
            total += len(indices)
            plans.append(((width, height), fps, indices, resize_config))
    _check_k3_frame_limit(total, len(videos))
    return plans


def _plan_k3_video(
    total_frames: int,
    avg_fps: float,
    width: int,
    height: int,
    media_proc_cfg: dict,
    preprocess_config: Optional[KimiK3PreprocessConfig] = None,
) -> KimiK3VideoPlan:
    """Single source of truth for K3 video frame sampling, chunking, and grids."""
    avg_fps = float(avg_fps or 0)
    sampled_nframes = _k3_sample_count(total_frames, avg_fps, media_proc_cfg)

    frame_indices = tuple(
        int(i)
        for i in np.linspace(0, total_frames - 1, sampled_nframes)
        .round()
        .astype(int)
        .tolist()
    )

    temporal_merge = int(media_proc_cfg.get("temporal_merge_kernel_size", 4))
    if temporal_merge < 1 or temporal_merge > 4:
        raise ValueError("Kimi-K3 temporal_merge_kernel_size must be between 1 and 4.")

    per_frame_limit = int(
        media_proc_cfg.get("in_patch_limit_each_frame")
        or media_proc_cfg["in_patch_limit"]
    )
    total_patch_limit = media_proc_cfg.get("in_patch_limit_video")
    if total_patch_limit is not None:
        per_frame_limit = min(
            per_frame_limit,
            max(1, round(int(total_patch_limit) / sampled_nframes)),
        )

    patch_size = (
        preprocess_config.patch_size
        if preprocess_config is not None
        else int(media_proc_cfg.get("patch_size", 14))
    )
    merge_kernel_size = (
        preprocess_config.merge_kernel_size
        if preprocess_config is not None
        else int(media_proc_cfg.get("merge_kernel_size", 2))
    )
    patch_limit_on_one_side = (
        preprocess_config.patch_limit_on_one_side
        if preprocess_config is not None
        else int(media_proc_cfg.get("patch_limit_on_one_side", 512))
    )
    fixed_output_tokens = (
        preprocess_config.fixed_output_tokens
        if preprocess_config is not None
        else media_proc_cfg.get("fixed_output_tokens")
    )

    resize_config = navit_resize_config(
        int(width),
        int(height),
        patch_size,
        merge_kernel_size,
        per_frame_limit,
        patch_limit_on_one_side,
        fixed_output_tokens,
    )
    _, gh, gw = _grid_thw_from_resize_config(resize_config, patch_size)
    num_tokens = int(resize_config["num_tokens"])
    timestamp_mode = media_proc_cfg.get("timestamp_mode", "hh:mm:ss.fff")

    chunks: list[KimiK3VideoChunkPlan] = []
    for chunk_idx, start in enumerate(range(0, sampled_nframes, temporal_merge)):
        c_indices = frame_indices[start : start + temporal_merge]
        chunks.append(
            KimiK3VideoChunkPlan(
                chunk_idx=chunk_idx,
                frame_indices=c_indices,
                timestamp_text=_format_k3_timestamp(
                    c_indices[0] / avg_fps, timestamp_mode
                ),
                in_patch_limit=per_frame_limit,
                resize_config=dict(resize_config),
                grid_thw=(len(c_indices), int(gh), int(gw)),
                num_tokens=num_tokens,
            )
        )

    return KimiK3VideoPlan(
        header=KimiK3VideoHeader(
            total_frames=total_frames,
            avg_fps=avg_fps,
            width=int(width),
            height=int(height),
        ),
        sampled_nframes=sampled_nframes,
        frame_indices=frame_indices,
        per_frame_limit=per_frame_limit,
        chunks=tuple(chunks),
    )


def _plan_k3_video_from_decoder(video, media_proc_cfg: dict) -> KimiK3VideoPlan:
    height, width = video.frame_shape
    return _plan_k3_video(
        len(video),
        float(getattr(video, "avg_fps", 0) or 0),
        int(width),
        int(height),
        media_proc_cfg,
    )


def _sha256_content_digest(data: Union[bytes, bytearray, memoryview]) -> str:
    """Compute a ``sha256:<hex>`` content digest without copying the buffer."""
    return CONTENT_HASH_PREFIX + hashlib.sha256(data).hexdigest()


def _k3_video_chunk_artifact_key(
    *,
    video_content_digest: str,
    chunk_frame_indices: tuple[int, ...],
    in_patch_limit: int,
    timestamp_text: str,
    frame_size: tuple[int, int],
    processor_fingerprint: str,
) -> str:
    """Deterministic origin-based artifact key shared across EPD P, non-EPD P, and D."""
    chunk_digest = structured_digest(
        (
            "kimi-k3-video-chunk-v1",
            video_content_digest,
            tuple(int(i) for i in chunk_frame_indices),
            int(in_patch_limit),
            str(timestamp_text),
            (int(frame_size[0]), int(frame_size[1])),
        )
    ).hex()
    return build_artifact_key(
        CONTENT_HASH_PREFIX + chunk_digest,
        modality="video",
        processor_fingerprint=processor_fingerprint,
    )


def _format_k3_timestamp(timestamp: float, mode: str) -> str:
    total_seconds = max(0, int(timestamp))
    milliseconds = int((max(0.0, timestamp) % 1) * 1000)
    hours = (total_seconds // 3600) % 24
    minutes = (total_seconds // 60) % 60
    seconds = total_seconds % 60
    if mode == "hh:mm:ss.fff":
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"
    if mode == "mm:ss.fff":
        return f"{(total_seconds // 60) % 60:02d}:{seconds:02d}.{milliseconds:03d}"
    if mode == "mm:ss":
        return f"{(total_seconds // 60) % 60:02d}:{seconds:02d}"
    raise ValueError(f"Invalid Kimi-K3 timestamp mode: {mode}")


def _video_frame_to_chw(frame):
    if isinstance(frame, np.ndarray):
        frame = torch.from_numpy(frame)
    if isinstance(frame, torch.Tensor):
        if frame.ndim != 3:
            raise ValueError(f"Expected a 3D video frame, got shape {frame.shape}.")
        if frame.shape[-1] in (1, 3, 4) and frame.shape[0] not in (1, 3, 4):
            frame = frame.permute(2, 0, 1)
        return frame.contiguous()
    if isinstance(frame, Image.Image):
        return frame
    raise TypeError(f"Unsupported Kimi-K3 video frame type: {type(frame)}")


def _split_k3_video(
    video,
    media_proc_cfg: dict,
    source_index: int,
    *,
    content_digest: Optional[str] = None,
    timing: Optional[tuple[int, float]] = None,
) -> list[_KimiK3VisualItem]:
    total_frames, avg_fps = timing or (
        len(video),
        float(getattr(video, "avg_fps", 0) or 0),
    )
    sampled_nframes = _k3_sample_count(total_frames, avg_fps, media_proc_cfg)

    frame_indices = (
        np.linspace(0, total_frames - 1, sampled_nframes).round().astype(int).tolist()
    )
    try:
        if hasattr(video, "get_frames_as_tensor"):
            # This function runs one video per thread on the shared IO pool, so
            # the decoder's own inner thread pool would multiply against that
            # outer concurrency -- see SGLANG_K3_VIDEO_DECODE_THREADS (default 1).
            decoded_frames = video.get_frames_as_tensor(
                frame_indices, num_threads=envs.SGLANG_K3_VIDEO_DECODE_THREADS.get()
            )
        elif hasattr(video, "get_frames_at"):
            decoded_frames = video.get_frames_at(frame_indices)
        else:
            decoded_frames = [video[index] for index in frame_indices]
    except RuntimeError as e:
        # A damaged packet is a bad upload (400), not a server fault. The
        # header opened fine, so load_video's own mapping never saw it.
        if is_corrupt_video_error(e):
            raise ValueError(CORRUPT_VIDEO_MESSAGE) from e
        raise
    if len(decoded_frames) != len(frame_indices):
        raise ValueError(CORRUPT_VIDEO_MESSAGE)
    frames = [_video_frame_to_chw(frame) for frame in decoded_frames]
    width, height = _get_image_dimensions(frames[0])

    plan = _plan_k3_video(
        total_frames,
        avg_fps,
        width,
        height,
        media_proc_cfg,
    )
    chunks = []
    offset = 0
    for chunk_plan in plan.chunks:
        t_len = len(chunk_plan.frame_indices)
        chunks.append(
            _KimiK3VisualItem(
                media_type="video",
                frames=tuple(frames[offset : offset + t_len]),
                source_index=source_index,
                in_patch_limit=chunk_plan.in_patch_limit,
                timestamp_text=chunk_plan.timestamp_text,
                content_digest=content_digest,
                chunk_frame_indices=chunk_plan.frame_indices,
                frame_size=(width, height),
            )
        )
        offset += t_len
    return chunks


def _expand_k3_image_prompt_token_ids(
    input_ids: Union[List[int], torch.Tensor],
    image_token_id: int,
    image_token_counts: List[int],
    image_sizes: List[tuple[int, int]],
    tokenizer,
) -> torch.Tensor:
    """Expand K3 image placeholders into the checkpoint's media contract.

    K3 requires each image feature span to be enclosed by its original uploaded
    dimensions.  The chat template deliberately emits one ``media_pad`` per
    image; after decode, insert the surrounding control tokens and expand that
    one placeholder to the NaViT feature count.
    """
    if len(image_token_counts) != len(image_sizes):
        raise ValueError("Expected one original size for each K3 image.")

    if isinstance(input_ids, torch.Tensor):
        input_ids = input_ids.detach().flatten().cpu().numpy()
    input_ids = np.asarray(input_ids, dtype=np.int64)

    if input_ids.ndim != 1:
        raise ValueError("Expected a flat K3 prompt token sequence.")

    placeholder_positions = np.flatnonzero(input_ids == image_token_id)
    placeholder_count = len(placeholder_positions)
    if placeholder_count != len(image_token_counts):
        raise ValueError(
            f"Expected {len(image_token_counts)} image placeholder token(s), "
            f"found {placeholder_count}."
        )

    # Splice whole segments instead of a per-token Python loop: this runs on the
    # tokenizer event loop and long prompts (~1M tokens) blocked it for ~0.1 s.
    segments = []
    segment_start = 0
    for image_index, position in enumerate(placeholder_positions):
        segments.append(input_ids[segment_start:position])
        width, height = image_sizes[image_index]
        segments.append(
            _as_int64_array(
                _encode_k3_special_tokens(
                    tokenizer,
                    f"<|media_begin|>image {width}x{height}<|media_content|>",
                )
            )
        )
        segments.append(
            np.full(
                max(image_token_counts[image_index], 0),
                image_token_id,
                dtype=np.int64,
            )
        )
        segments.append(
            _as_int64_array(_encode_k3_special_tokens(tokenizer, "<|media_end|>"))
        )
        segment_start = position + 1
    segments.append(input_ids[segment_start:])

    return torch.from_numpy(np.concatenate(segments)).unsqueeze(0)


def _as_int64_array(token_ids: list[int]) -> np.ndarray:
    return np.asarray(token_ids, dtype=np.int64).reshape(-1)


def _expand_k3_visual_prompt_token_ids(
    input_ids: Union[List[int], torch.Tensor],
    image_token_id: int,
    visual_items: list[_KimiK3VisualItem],
    resize_configs: list[dict],
    tokenizer,
) -> torch.Tensor:
    """Replace each source-media placeholder with its MoonViT grid(s)."""
    if len(visual_items) != len(resize_configs):
        raise ValueError("Expected one resize config for each Kimi-K3 visual item.")

    if isinstance(input_ids, torch.Tensor):
        input_ids = input_ids.detach().flatten().cpu().numpy()
    input_ids = np.asarray(input_ids, dtype=np.int64)

    groups: list[list[tuple[_KimiK3VisualItem, dict]]] = []
    for item, config in zip(visual_items, resize_configs):
        if item.source_index == len(groups):
            groups.append([])
        elif item.source_index != len(groups) - 1:
            raise ValueError("Kimi-K3 visual items are not ordered by source media.")
        groups[item.source_index].append((item, config))

    placeholder_positions = np.flatnonzero(input_ids == image_token_id)
    placeholder_count = len(placeholder_positions)
    if placeholder_count != len(groups):
        raise ValueError(
            f"Expected {len(groups)} visual placeholder token(s), "
            f"found {placeholder_count}."
        )

    # Vectorized segment concatenation avoids blocking the tokenizer event loop
    # on long multimodal prompts.
    segments: list[np.ndarray] = []
    media_end_arr = _as_int64_array(
        _encode_k3_special_tokens(tokenizer, "<|media_end|>")
    )
    segment_start = 0
    for source_index, position in enumerate(placeholder_positions):
        segments.append(input_ids[segment_start:position])
        group = groups[source_index]
        if group[0][0].media_type == "image" and len(group) != 1:
            raise ValueError("A Kimi-K3 image source must produce exactly one grid.")
        for item, config in group:
            if item.media_type == "image":
                width, height = item.size
                media_prefix = f"<|media_begin|>image {width}x{height}<|media_content|>"
            else:
                media_prefix = (
                    f"{item.timestamp_text}<|media_begin|>video<|media_content|>"
                )
            segments.append(
                _as_int64_array(_encode_k3_special_tokens(tokenizer, media_prefix))
            )
            segments.append(
                np.full(
                    max(int(config["num_tokens"]), 0), image_token_id, dtype=np.int64
                )
            )
            segments.append(media_end_arr)
        segment_start = position + 1
    segments.append(input_ids[segment_start:])

    return torch.from_numpy(np.concatenate(segments)).unsqueeze(0)


def _expand_k3_image_prompt_text(
    input_text: str,
    image_token: str,
    image_token_counts: List[int],
    image_sizes: List[tuple[int, int]],
) -> str:
    """Render the K3 media framing for the CPU HF-processor fallback."""
    parts = input_text.split(image_token)
    if len(parts) - 1 != len(image_token_counts):
        raise ValueError(
            f"Expected {len(image_token_counts)} image placeholder(s), "
            f"found {len(parts) - 1}."
        )

    output = [parts[0]]
    for image_token_count, (width, height), suffix in zip(
        image_token_counts, image_sizes, parts[1:]
    ):
        output.extend(
            (
                f"<|media_begin|>image {width}x{height}<|media_content|>",
                image_token * image_token_count,
                "<|media_end|>",
                suffix,
            )
        )
    return "".join(output)


def _format_k3_slot_timestamp(frame_index: int, fps: float) -> str:
    ms = round(frame_index * 1_000_000 / fps) // 1000
    hours, minutes, secs = ms // 3600000, ms // 60000 % 60, ms // 1000 % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms % 1000:03d}"


def _plan_k3_slot_video(
    num_frames: int,
    fps: Optional[float],
    width: int,
    height: int,
    media_proc_cfg: dict,
    config: KimiK3PreprocessConfig,
) -> tuple[list[int], dict]:
    if media_proc_cfg["timestamp_mode"] != "hh:mm:ss.fff":
        raise ValueError(
            f"Unsupported timestamp_mode: {media_proc_cfg['timestamp_mode']}"
        )
    if num_frames <= 0 or fps is None or not math.isfinite(fps) or not fps > 0:
        raise ValueError(f"Invalid video: {num_frames} frames at {fps} fps")
    resize_config = navit_resize_config(
        width,
        height,
        config.patch_size,
        config.merge_kernel_size,
        media_proc_cfg["in_patch_limit_each_frame"],
        config.patch_limit_on_one_side,
        config.fixed_output_tokens,
    )
    frame_patches = math.ceil(resize_config["new_width"] / config.patch_size) * (
        math.ceil(resize_config["new_height"] / config.patch_size)
    )
    # A video over in_patch_limit_video keeps the frame size and samples fewer frames.
    max_frames = media_proc_cfg["in_patch_limit_video"] // frame_patches
    if media_proc_cfg["max_num_frames_each_video"] is not None:
        max_frames = min(max_frames, media_proc_cfg["max_num_frames_each_video"])
    sample_fps = min(media_proc_cfg["sample_fps"], fps)
    count = min(max(round(num_frames * sample_fps / fps), 1), max(max_frames, 1))
    indices = np.linspace(0, num_frames - 1, count).round().astype(int).tolist()
    return indices, resize_config


def _k3_video_prompt_ids(
    tokenizer,
    size: tuple[int, int],
    timestamps: list[str],
    chunk_tokens: int,
    pad_id: int,
) -> list[int]:
    width, height = size
    output = _encode_k3_special_tokens(
        tokenizer, f"<|media_begin|>video {width}x{height}<|media_content|>"
    )
    for timestamp in timestamps:
        output += _encode_k3_special_tokens(tokenizer, timestamp)
        output += [pad_id] * chunk_tokens
    return output + _encode_k3_special_tokens(tokenizer, "<|media_end|>")


def _resize_frame_into(
    canvas: np.ndarray, frame: np.ndarray, size: tuple[int, int]
) -> None:
    resized = Image.fromarray(frame).resize(size, Image.Resampling.BICUBIC)
    canvas[: size[1], : size[0]] = np.asarray(resized)


def _host_preprocess_frames(
    frames: np.ndarray, resize_config: dict, *, lut: torch.Tensor, patch_size: int
) -> torch.Tensor:
    """Preprocess NHWC uint8 RGB frames as the checkpoint does images, on the host."""
    count = len(frames)
    height, width = resize_config["new_height"], resize_config["new_width"]
    canvas_height = height + resize_config["pad_height"]
    canvas_width = width + resize_config["pad_width"]
    # torch zero-fills (and faults in) the canvas on its intra-op threads.
    padded = torch.zeros((count, canvas_height, canvas_width, 3), dtype=torch.uint8)
    canvas = padded.numpy()
    if frames.shape[1:3] == (height, width):
        canvas[:, :height, :width] = frames
    else:
        resize = functools.partial(_resize_frame_into, size=(width, height))
        list(_FRAME_RESIZE_POOL.map(resize, canvas, frames))
    patches = (
        padded.view(
            count,
            canvas_height // patch_size,
            patch_size,
            canvas_width // patch_size,
            patch_size,
            3,
        )
        .permute(0, 1, 3, 5, 2, 4)
        .reshape(-1, 3, patch_size, patch_size)
    )
    # Normalize after patchifying so the gather writes the output layout directly.
    return lut[_LUT_CHANNELS, patches.long()]


def _preprocess_k3_video(
    video: VideoDecoderWrapper,
    media_proc_cfg: dict,
    config: KimiK3PreprocessConfig,
    pixel_values_dtype: Optional[torch.dtype],
    plan,
) -> tuple[tuple[int, int], list[str], int, list]:
    (width, height), fps, indices, resize_config = plan
    lut = normalization_lut(config.image_mean, config.image_std)
    if pixel_values_dtype is not None:
        # Each gathered value is cast alike, so the gather writes the transport dtype.
        lut = lut.to(pixel_values_dtype)
    _, grid_h, grid_w = _grid_thw_from_resize_config(resize_config, config.patch_size)
    chunk_size = media_proc_cfg["temporal_merge_kernel_size"]
    timestamps, chunks = [], []
    for start in range(0, len(indices), chunk_size):
        chunk = indices[start : start + chunk_size]
        try:
            frames = np.asarray(video.get_frames_at(chunk))
        except RuntimeError as exc:
            if is_corrupt_video_error(exc):
                raise ValueError(CORRUPT_VIDEO_MESSAGE) from exc
            raise
        if len(frames) != len(chunk):
            raise ValueError(CORRUPT_VIDEO_MESSAGE)
        pixel_values = _host_preprocess_frames(
            frames, resize_config, lut=lut, patch_size=config.patch_size
        )
        timestamps.append(_format_k3_slot_timestamp(chunk[0], fps))
        chunks.append((pixel_values, (len(chunk), grid_h, grid_w)))
    return (width, height), timestamps, resize_config["num_tokens"], chunks


def _splice_k3_media(
    input_ids: List[int],
    *,
    image_token_id: int,
    video_slot_token_id: int,
    images: list[tuple[list[int], list]],
    videos: list[tuple[list[int], list]],
) -> tuple[List[int], list]:
    image_count = input_ids.count(image_token_id)
    video_count = input_ids.count(video_slot_token_id)
    if image_count != len(images) or video_count != len(videos):
        raise ValueError(
            "Media placeholders must map one-to-one to media data: expected "
            f"{len(images)} image(s) and {len(videos)} video(s), found "
            f"{image_count} and {video_count}"
        )
    image_iter, video_iter = iter(images), iter(videos)
    output, items = [], []
    for token_id in input_ids:
        if token_id == image_token_id:
            span_ids, span_items = next(image_iter)
        elif token_id == video_slot_token_id:
            span_ids, span_items = next(video_iter)
        else:
            output.append(token_id)
            continue
        output += span_ids
        items += span_items
    return output, items


def _k3_to_cuda_chw(image: Union[torch.Tensor, Image.Image]) -> torch.Tensor:
    if isinstance(image, Image.Image):
        return to_chw_uint8(image, device="cuda")
    image = image.cuda()
    if image.dim() == 2:
        image = image.unsqueeze(0)
    if image.shape[0] == 1:
        image = image.repeat(3, 1, 1)
    return image


def _gpu_preprocess_k3_visual_items(
    visual_items: list[_KimiK3VisualItem],
    resize_configs: list[dict],
    preprocess_frames,
    patch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Preprocess image/video frames and restore each item's temporal grid.

    Video frames are intentionally processed one temporal chunk at a time.
    ``_gpu_preprocess_images`` keeps a batched result alive until it returns,
    and its final concat needs another contiguous allocation. Running it over
    all frames of a long video therefore briefly holds roughly two copies of
    the full pre-patch tensor. The output below is allocated once and filled
    from each small chunk so the peak scales with four frames, not with the
    whole video.
    """
    if len(visual_items) != len(resize_configs):
        raise ValueError("Expected one resize config for each Kimi-K3 visual item.")

    if not visual_items:
        raise ValueError("Expected at least one Kimi-K3 visual item.")

    # Each frame contributes one (t=1, h, w) grid. Compute the final row
    # count up front so no second full-size torch.cat allocation is needed.
    total_rows = sum(
        len(item.frames) * math.prod(_grid_thw_from_resize_config(config, patch_size))
        for item, config in zip(visual_items, resize_configs)
    )
    pixel_values = None
    pixel_offset = 0
    grids = []
    for item, config in zip(visual_items, resize_configs):
        item_pixel_values, item_grids = preprocess_frames(
            list(item.frames), [config] * len(item.frames)
        )
        if len(item_grids) == 0 or not torch.all(item_grids[:, 0] == 1):
            raise ValueError("Expected one spatial MoonViT grid per video frame.")
        if not torch.all(item_grids[:, 1:] == item_grids[0, 1:]):
            raise ValueError("Kimi-K3 video frames must share one spatial grid.")

        if pixel_values is None:
            pixel_values = torch.empty(
                (total_rows, *item_pixel_values.shape[1:]),
                dtype=item_pixel_values.dtype,
                device=item_pixel_values.device,
            )
        elif pixel_values.shape[1:] != item_pixel_values.shape[1:]:
            raise ValueError("Kimi-K3 visual items produced incompatible patch shapes.")

        next_offset = pixel_offset + item_pixel_values.shape[0]
        if next_offset > total_rows:
            raise ValueError("Kimi-K3 visual preprocessing produced too many patches.")
        pixel_values[pixel_offset:next_offset].copy_(item_pixel_values)
        del item_pixel_values
        pixel_offset = next_offset
        grids.append((len(item.frames), *item_grids[0, 1:].tolist()))

    if pixel_values is None or pixel_offset != total_rows:
        raise ValueError(
            "Kimi-K3 visual preprocessing produced an unexpected patch count: "
            f"{pixel_offset} != {total_rows}"
        )
    return pixel_values, torch.tensor(grids, dtype=torch.int64)


class KimiK3GPUProcessorWrapper(KimiGPUProcessorWrapper):
    def __init__(
        self,
        hf_processor,
        image_token,
        image_token_id,
        config,
        output_dtype=None,
        device=None,
    ):
        self.preprocess_config = config
        super().__init__(
            hf_processor,
            image_token=image_token,
            image_token_id=image_token_id,
            patch_size=config.patch_size,
            merge_kernel_size=config.merge_kernel_size,
            in_patch_limit=config.in_patch_limit,
            patch_limit_on_one_side=config.patch_limit_on_one_side,
            fixed_output_tokens=config.fixed_output_tokens,
            image_mean=config.image_mean,
            image_std=config.image_std,
            device=device,
        )
        self._transparent_bg_config = config.transparent_bg_config
        self._output_dtype = output_dtype
        self._image_preprocess_mode = _resolve_image_preprocess_mode()
        self._log_preprocess_backend = envs.SGLANG_K3_IMAGE_PREPROCESS_LOG.get()
        self._oom_fallback = envs.SGLANG_K3_IMAGE_PREPROCESS_OOM_FALLBACK.get()

    def _can_retry_on_cpu(self, images) -> bool:
        """Whether a GPU OOM on ``images`` may be redone on the CPU.

        Visual items (the video path) have no CPU implementation, so their
        OOM is re-raised instead of turning into a confusing CPU-side error.
        """
        return self._oom_fallback and not any(
            isinstance(image, _KimiK3VisualItem) for image in images
        )

    def _after_gpu_oom(self, images) -> list:
        """Free the failed attempt's GPU memory; return CPU-acceptable images.

        Runs after the ``except`` block has exited, so the OOM traceback --
        whose frames still reference the partial batch tensors -- is gone and
        ``empty_cache`` can actually return that memory to the driver, where
        the scheduler on the same GPU needs it. Decoded CUDA tensors (nvJPEG
        output) are copied to the host, since the CPU processor takes PIL.
        """
        torch.cuda.empty_cache()
        logger.warning(
            "Kimi-K3 preprocess: CUDA OOM on the GPU path for %d image(s); "
            "redoing them on the CPU. Lower "
            "SGLANG_K3_IMAGE_PREPROCESS_GPU_BUDGET_MB if this repeats.",
            len(images),
        )
        return [
            (
                Image.fromarray(to_hwc_uint8(image).numpy())
                if isinstance(image, torch.Tensor)
                else image
            )
            for image in images
        ]

    @staticmethod
    def _has_video(images) -> bool:
        return any(
            isinstance(image, _KimiK3VisualItem) and image.media_type == "video"
            for image in images or ()
        )

    def _use_gpu(self, images, use_gpu: Optional[bool] = None) -> bool:
        """Whether this call preprocesses on the GPU.

        ``use_gpu`` is the per-request decision "auto" mode made from its GPU
        budget; None means "follow SGLANG_K3_IMAGE_PREPROCESS_MODE".

        Either way it only governs images. Video has no CPU preprocessing path
        at all (``_cpu_call`` goes through the checkpoint's image processor),
        so a video item keeps the GPU even when the CPU was chosen --
        otherwise that choice would turn every video request into the
        ``RuntimeError`` below instead of a slower request.
        """
        if not images or not (is_cuda() or is_hip()):
            return False
        if use_gpu is None:
            use_gpu = self._image_preprocess_mode != "cpu"
        if use_gpu:
            return True
        if self._has_video(images):
            if self._log_preprocess_backend:
                logger.info(
                    "Kimi-K3 preprocess: CPU selected (mode=%s) but request "
                    "carries video; using GPU (video has no CPU preprocessing "
                    "path)",
                    self._image_preprocess_mode,
                )
            return True
        return False

    def _log_backend(self, backend: str, images, resize_configs=None) -> None:
        if not self._log_preprocess_backend:
            return
        total_tokens = (
            sum(config["num_tokens"] for config in resize_configs)
            if resize_configs
            else None
        )
        logger.info(
            "Kimi-K3 preprocess: backend=%s mode=%s items=%d visual_tokens=%s",
            backend,
            self._image_preprocess_mode,
            len(images or ()),
            "n/a" if total_tokens is None else total_tokens,
        )

    def preprocess_fingerprint_payload(self):
        # A cached fp32 feature is not interchangeable with a bf16 one, so the
        # dtype this wrapper emits has to scope its artifact keys. Kept here
        # rather than on the base processor: only a processor that actually
        # casts should change its keys.
        if self._output_dtype is None and not is_hip():
            return self.preprocess_config
        payload = {
            "preprocess_config": self.preprocess_config,
            "output_dtype": self._output_dtype,
        }
        if is_hip():
            payload["image_preprocessing"] = "float"
        return payload

    def _normalize_visual_items(self, images) -> list[_KimiK3VisualItem]:
        return [
            (
                image
                if isinstance(image, _KimiK3VisualItem)
                else _KimiK3VisualItem(
                    media_type="image",
                    frames=(image,),
                    source_index=index,
                    in_patch_limit=self._in_patch_limit,
                )
            )
            for index, image in enumerate(images or [])
        ]

    def _prepare_input_ids(
        self, input_text, resize_configs, original_input_ids, image_sizes
    ):
        image_token_counts = [config["num_tokens"] for config in resize_configs]
        if original_input_ids is None:
            original_input_ids = _encode_k3_special_tokens(
                self._hf_processor.tokenizer, input_text
            )
        return _expand_k3_image_prompt_token_ids(
            original_input_ids,
            self._image_token_id,
            image_token_counts,
            image_sizes,
            self._hf_processor.tokenizer,
        )

    def __call__(self, text=None, images=None, **kwargs):
        images = images or kwargs.pop("images", None)
        original_input_ids = kwargs.pop("sglang_original_input_ids", None)
        use_gpu = kwargs.pop("sglang_use_gpu", None)
        if kwargs.get("device") != "cpu" and self._use_gpu(images, use_gpu):
            try:
                return self._gpu_call(text, images, original_input_ids)
            except RuntimeError as error:
                if not is_cuda_out_of_memory(error) or not self._can_retry_on_cpu(
                    images
                ):
                    raise
            # Outside the except block: see _after_gpu_oom.
            images = self._after_gpu_oom(images)
        if images and self._has_video(images):
            raise RuntimeError("Kimi-K3 video preprocessing requires CUDA.")
        return self._cpu_call(text, images, original_input_ids, **kwargs)

    def _gpu_call(self, text, images, original_input_ids=None):
        input_text = text[0] if isinstance(text, list) else text

        if any(isinstance(image, _KimiK3VisualItem) for image in images):
            visual_items = self._normalize_visual_items(images)
            resize_configs = []
            for item in visual_items:
                width, height = item.size
                resize_configs.append(
                    navit_resize_config(
                        width,
                        height,
                        self._patch_size,
                        self._merge_kernel_size,
                        item.in_patch_limit,
                        self._patch_limit_on_one_side,
                        self._fixed_output_tokens,
                    )
                )

            self._log_backend("gpu", visual_items, resize_configs)
            if any(item.media_type == "video" for item in visual_items):
                video_tokens = sum(
                    config["num_tokens"]
                    for item, config in zip(visual_items, resize_configs)
                    if item.media_type == "video"
                )
                logger.info(
                    "Kimi-K3 video preprocessing: %d video chunk(s), "
                    "%d visual token(s) from video, %d total visual token(s) "
                    "across %d item(s)",
                    sum(1 for item in visual_items if item.media_type == "video"),
                    video_tokens,
                    sum(config["num_tokens"] for config in resize_configs),
                    len(visual_items),
                )

            if original_input_ids is None:
                original_input_ids = _encode_k3_special_tokens(
                    self._hf_processor.tokenizer, input_text
                )
            input_ids = _expand_k3_visual_prompt_token_ids(
                original_input_ids,
                self._image_token_id,
                visual_items,
                resize_configs,
                self._hf_processor.tokenizer,
            )
            pixel_values, grid_thws = _gpu_preprocess_k3_visual_items(
                visual_items, resize_configs, self._gpu_preprocess, self._patch_size
            )
            return {
                "input_ids": input_ids,
                "pixel_values": pixel_values,
                "image_grid_thw": grid_thws,
            }

        resize_configs = []
        image_sizes = []
        for image in images:
            w, h = _get_image_dimensions(image)
            image_sizes.append((w, h))
            resize_configs.append(
                navit_resize_config(
                    w,
                    h,
                    self._patch_size,
                    self._merge_kernel_size,
                    self._in_patch_limit,
                    self._patch_limit_on_one_side,
                    self._fixed_output_tokens,
                )
            )

        input_ids = self._prepare_input_ids(
            input_text, resize_configs, original_input_ids, image_sizes
        )

        self._log_backend("gpu", images, resize_configs)
        pixel_values, grid_thws = self._gpu_preprocess(images, resize_configs)

        return {
            "input_ids": input_ids,
            "pixel_values": pixel_values,
            "image_grid_thw": grid_thws,
        }

    def _gpu_preprocess(self, images, resize_configs):
        if any(
            isinstance(image, torch.Tensor) and image.dtype != torch.uint8
            for image in images
        ):
            from sglang.srt.multimodal.kimi_k3_image_processing import (
                fill_transparent_bg,
                normalization_tensors,
            )

            scale, bias = normalization_tensors(
                self._image_mean, self._image_std, self._device or "cuda"
            )
            return _gpu_preprocess_images(
                images,
                resize_configs,
                scale,
                bias,
                self._patch_size,
                to_chw=_k3_to_cuda_chw,
                post_resize=lambda x: fill_transparent_bg(
                    x, self._transparent_bg_config
                ),
                output_dtype=self._output_dtype,
            )
        if not is_cuda():
            return kimi_float_image_preprocess.preprocess_k3_images(
                images,
                resize_configs,
                image_mean=self._image_mean,
                image_std=self._image_std,
                patch_size=self._patch_size,
                transparent_bg_config=self._transparent_bg_config,
                device=self._device,
            )
        return _gpu_preprocess_images(
            images,
            resize_configs,
            image_mean=self._image_mean,
            image_std=self._image_std,
            patch_size=self._patch_size,
            to_hwc=k3_source_hwc,
            output_dtype=self._output_dtype,
            device=self._device,
            composite=functools.partial(
                composite_transparent_bg, bg_config=self._transparent_bg_config
            ),
        )

    def _cpu_call(self, text, images, original_input_ids=None, **kwargs):
        """HF fallback with the same K3 media framing as the GPU path."""
        input_text = text[0] if isinstance(text, list) else text
        if not images:
            return self._hf_processor(text=[input_text], **kwargs)

        out, image_token_counts, image_sizes = self._run_checkpoint_processor(
            input_text, images, **kwargs
        )
        out["input_ids"] = self._prepare_input_ids(
            input_text,
            [{"num_tokens": count} for count in image_token_counts],
            original_input_ids,
            image_sizes,
        )
        return out

    def _run_checkpoint_processor(self, input_text, images, **kwargs):
        # A GPU-decoded image reaches here when a GPU OOM is retried on CPU.
        images = [
            to_pil_image(image) if isinstance(image, torch.Tensor) else image
            for image in images
        ]
        image_sizes = [_get_image_dimensions(image) for image in images]
        image_token_counts = [
            self._hf_processor.media_processor.media_tokens_calculator(
                {"type": "image", "image": image}
            )
            for image in images
        ]
        self._log_backend(
            "cpu", images, [{"num_tokens": count} for count in image_token_counts]
        )
        expanded_text = _expand_k3_image_prompt_text(
            input_text,
            self._image_token,
            image_token_counts,
            image_sizes,
        )
        kwargs["medias"] = [{"type": "image", "image": image} for image in images]
        out = self._hf_processor(text=[expanded_text], **kwargs)
        grid_thws = out.pop("grid_thws", None)
        if grid_thws is not None:
            out["image_grid_thw"] = grid_thws
        return out, image_token_counts, image_sizes

    def _checkpoint_preprocess(self, images):
        # The checkpoint processor's own image step, without the tokenizer, so
        # an off-loop redo shares nothing stateful with the event loop.
        medias = [{"type": "image", "image": to_pil_image(image)} for image in images]
        out = self._hf_processor.media_processor.preprocess(medias, return_tensors="pt")
        return out["pixel_values"], out["grid_thws"]

    def prepare_deferred(self, text, images, original_input_ids=None):
        input_text = text[0] if isinstance(text, list) else text
        image_sizes = [_get_image_dimensions(image) for image in images]
        resize_configs = [
            navit_resize_config(
                width,
                height,
                self._patch_size,
                self._merge_kernel_size,
                self._in_patch_limit,
                self._patch_limit_on_one_side,
                self._fixed_output_tokens,
            )
            for width, height in image_sizes
        ]
        input_ids = self._prepare_input_ids(
            input_text, resize_configs, original_input_ids, image_sizes
        )
        # This path only ever defers GPU preprocessing: the caller gates on
        # `_should_defer_gpu_preprocessing` and stages CHW uint8 features.
        deferred_preprocessing = functools.partial(
            KimiK3DeferredPreprocessing,
            backend="gpu",
            image_mean=list(self._image_mean),
            image_std=list(self._image_std),
            transparent_bg_config=self._transparent_bg_config,
        )
        return input_ids, resize_configs, deferred_preprocessing

    def prepare_image_features(
        self,
        images,
        use_gpu: Optional[bool] = None,
        *,
        allow_gpu=True,
        retry_on_cpu=True,
    ):
        """Prepare prompt-independent, per-image features in one processor call."""
        if not images:
            return [], [], [], []
        image_sizes = [_get_image_dimensions(image) for image in images]
        resize_configs = [
            navit_resize_config(
                width,
                height,
                self._patch_size,
                self._merge_kernel_size,
                self._in_patch_limit,
                self._patch_limit_on_one_side,
                self._fixed_output_tokens,
            )
            for width, height in image_sizes
        ]

        if allow_gpu and self._use_gpu(images, use_gpu):
            self._log_backend("gpu", images, resize_configs)
            pixel_values, grid_thws = retry_on_cpu_after_gpu_oom(
                lambda: self._gpu_preprocess(images, resize_configs),
                lambda: self._checkpoint_preprocess(images),
                # Inline callers let the OOM through and redo off the event loop.
                device="cuda"
                if retry_on_cpu and self._can_retry_on_cpu(images)
                else None,
                what=f"Kimi-K3 preprocessing of {len(images)} image(s)",
            )
        else:
            self._log_backend("cpu", images, resize_configs)
            pixel_values, grid_thws = self._checkpoint_preprocess(images)

        grids = [tuple(int(value) for value in grid) for grid in grid_thws.tolist()]
        patch_counts = [math.prod(grid) for grid in grids]
        if len(grids) != len(images) or sum(patch_counts) != pixel_values.shape[0]:
            raise RuntimeError(
                "Kimi-K3 processor feature length does not match image grids: "
                f"{pixel_values.shape[0]} != {patch_counts} for {len(images)} images"
            )
        return (
            list(pixel_values.split(patch_counts)),
            image_sizes,
            resize_configs,
            grids,
        )


def _release_preprocess_cache(*, threshold_bytes: int) -> None:
    if not torch.cuda.is_initialized():
        return
    stats = torch.cuda.memory_stats()
    reserved = stats["reserved_bytes.all.current"]
    # Free blocks in a segment that still holds a live block cannot be released.
    releasable = (
        reserved
        - stats["allocated_bytes.all.current"]
        - stats["inactive_split_bytes.all.current"]
    )
    # A smaller leftover stays cached for the next request instead of paying
    # cudaFree and cudaMalloc again.
    if releasable <= threshold_bytes:
        return
    # The caching allocator keeps freed preprocessing memory reserved; the
    # scheduler sharing this GPU can only use it once it is back with the driver.
    start = time.perf_counter()
    torch.cuda.empty_cache()
    # Wall time of the caller's stall: cudaFree also waits for this process's
    # pending GPU work.
    elapsed_ms = (time.perf_counter() - start) * 1000
    remaining = torch.cuda.memory_reserved()
    logger.info(
        "Kimi-K3 preprocess: released %.2f GiB of cached GPU memory in %.1f ms, "
        "%.2f GiB still reserved",
        (reserved - remaining) / 2**30,
        elapsed_ms,
        remaining / 2**30,
    )


@contextmanager
def _preprocess_cache_scope(threshold_bytes: int):
    _release_preprocess_cache(threshold_bytes=threshold_bytes)
    try:
        yield
    finally:
        _release_preprocess_cache(threshold_bytes=threshold_bytes)


class KimiK3ImageProcessor(
    KimiGridMMDataMixin,
    MediaArtifactCacheMixin,
    SGLangBaseProcessor,
):
    models = [KimiK3ForConditionalGeneration, KimiK31ForConditionalGeneration]
    pixel_values_in_model_dtype = True
    causal_media_prefix_models = (KimiK3ForConditionalGeneration,)
    artifact_modality = Modality.IMAGE
    # Preserve alpha for checkpoint-configured compositing after resize.
    artifact_discard_alpha_channel = False
    # K3 accuracy is sensitive to the chroma upsampling used for common 4:2:0
    # JPEG inputs. This mode uses interpolated nvJPEG upsampling when the K3
    # image dependency is installed and otherwise falls back to PIL.
    gpu_image_decode = "nvjpeg_fancy"
    # nvImageCodec decoding ignores EXIF orientation; the PIL path must match.
    apply_exif_orientation = False
    prefer_tokenized_input = True
    precompute_hash_before_cpu_transfer = True
    video_slot_token_id = None
    _gpu_preprocess_budget_bytes = None
    _image_preprocess_mode = "auto"
    _log_preprocess_backend = False
    auto_mm_processor_worker_num = 2
    auto_mm_io_worker_num = 16
    auto_mm_preprocess_cache_size_mb = 256
    supports_mm_processor_concurrency = True
    preserve_processor_input_ids = True
    uses_wide_image_identity = True
    # nvJPEG decodes onto the serving GPU, so a request's decoded images and
    # the preprocessing peak both come out of the tokenizer process's slice of
    # the device -- about 9 GiB in production, against 512-image requests whose
    # sources alone can exceed that. Chunk the decode+preprocess loop so
    # neither scales with the image count.
    mm_preprocess_chunk_mb = 1024

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        mm_tokens = MultimodalSpecialTokens(
            image_token="<|media_pad|>",
            image_token_id=hf_config.media_placeholder_token_id,
            image_token_regex=re.compile(r"(?:<\|media_pad\|>)+"),
        ).build(_processor)

        preprocess_config = KimiK3PreprocessConfig.from_media_processor(
            _processor.media_processor
        )

        processor = KimiK3GPUProcessorWrapper(
            _processor,
            image_token=mm_tokens.image_token,
            image_token_id=mm_tokens.image_token_id,
            config=preprocess_config,
            # ModelConfig.dtype is the resolved dtype the weights load with, so
            # the encoder receives exactly what it would have cast to itself.
            # None (the scheduler's M-RoPE fallback processor passes no
            # model_config) leaves the output in its resize dtype.
            output_dtype=getattr(kwargs.get("model_config"), "dtype", None),
            device=torch.device("cuda", server_args.base_gpu_id),
        )
        self._image_preprocess_mode = _resolve_image_preprocess_mode()
        self.retry_on_cpu_after_gpu_oom = processor._oom_fallback
        # `_load_single_item` is a classmethod and reads `cls.gpu_image_decode`,
        # so an instance attribute would not reach the decode path. Assign on
        # the class instead of hardcoding the value at class-definition time,
        # which would freeze whatever the environment held at import. The mode
        # is process-global, so every instance resolves the same value.
        type(self).gpu_image_decode = (
            False if self._image_preprocess_mode == "cpu" else "nvjpeg_fancy"
        )

        super().__init__(hf_config, server_args, processor, *args, **kwargs)
        text_config = getattr(hf_config, "text_config", None)
        expected_dim = getattr(text_config, "hidden_size", None)
        if expected_dim is None:
            expected_dim = getattr(hf_config, "hidden_size", None)
        self._expected_embedding_dim: Optional[int] = (
            int(expected_dim)
            if isinstance(expected_dim, int)
            and not isinstance(expected_dim, bool)
            and expected_dim > 0
            else None
        )
        self.mm_tokens = mm_tokens
        self.media_proc_cfg = _apply_k3_video_config_overrides(
            dict(_processor.media_processor.media_proc_cfg)
        )
        slot = _encode_k3_special_tokens(_processor.tokenizer, KIMI_K3_VIDEO_SLOT)
        self.video_slot_token_id = slot[0] if len(slot) == 1 else None
        self._preprocess_release_threshold_bytes = (
            envs.SGLANG_K3_PREPROCESS_RELEASE_THRESHOLD_MB.get() * 1024 * 1024
        )

        # "auto" GPU budget, shared by every request this tokenizer worker is
        # preprocessing. Workers in other tokenizer processes share the same
        # GPU, so each gets an equal slice. None = no budget (always GPU).
        budget_mb = envs.SGLANG_K3_IMAGE_PREPROCESS_GPU_BUDGET_MB.get()
        worker_num = max(int(get_serving().tokenizer_worker_num), 1)
        self._gpu_preprocess_budget_bytes = (
            budget_mb * 1024 * 1024 // worker_num
            if self._image_preprocess_mode == "auto" and budget_mb > 0
            else None
        )
        self._gpu_preprocess_inflight_bytes = 0
        # Reserved from processor worker threads and the event loop alike.
        self._gpu_preprocess_lock = threading.Lock()
        self._log_preprocess_backend = envs.SGLANG_K3_IMAGE_PREPROCESS_LOG.get()
        if self._gpu_preprocess_budget_bytes is not None:
            # GPU and CPU features for one image differ slightly, and a request
            # may now land on either; see artifact_feature_hash_is_backend_stable.
            self.artifact_feature_hash_is_backend_stable = False

        chunk_override = envs.SGLANG_MM_PREPROCESS_CHUNK_MB.get()
        chunk_mb = (
            self.mm_preprocess_chunk_mb if chunk_override is None else chunk_override
        )
        logger.info(
            "Kimi-K3 image preprocessing mode=%s (jpeg_decode=%s, "
            "gpu_budget=%s, configured_gpu_budget_mib=%d, tokenizer_workers=%d, "
            "chunk_budget_mib=%d, chunking_enabled=%s, detailed_logging=%s, "
            "feature_transport=%s, processor_workers=%d, "
            "io_workers=%d, preprocess_cache=%s).",
            self._image_preprocess_mode,
            "pil-cpu" if self.gpu_image_decode is False else self.gpu_image_decode,
            (
                "off"
                if self._gpu_preprocess_budget_bytes is None
                else f"{self._gpu_preprocess_budget_bytes / 2**20:.0f}MiB"
            ),
            budget_mb,
            worker_num,
            chunk_mb,
            chunk_mb > 0,
            self._log_preprocess_backend,
            self._feature_transport.mm_feature_transport,
            self.mm_processor_worker_num,
            self.mm_io_worker_num,
            "on" if self.mm_preprocess_cache.enabled else "off",
        )
        max_inflight_frames = envs.SGLANG_K3_VIDEO_MAX_INFLIGHT_FRAMES.get()
        self._video_gpu_frame_budget = (
            max_inflight_frames if max_inflight_frames > 0 else None
        )
        self._video_gpu_inflight_frames = 0
        self._video_gpu_condition = asyncio.Condition()
        max_queue_depth = envs.SGLANG_K3_VIDEO_MAX_QUEUE_DEPTH.get()
        self._video_gpu_queue_depth_limit = (
            max_queue_depth if max_queue_depth > 0 else None
        )
        self._video_gpu_queue_depth = 0

    def preprocess_fingerprint_payload(self) -> dict[str, Any]:
        """Exclude transport/decode-only knobs so EPD P, non-EPD P, and D share identities.

        K3's visual preprocessing semantics are captured by
        ``_processor.preprocess_fingerprint_payload()`` (``preprocess_config``
        and ``output_dtype``). Dropping ``feature_transport``,
        ``gpu_image_decode``, and ``image_processor_backend`` ensures an EPD
        prefill worker (``cuda_vmm``), a standard prefill worker, and a PD
        decode worker (``cpu``, metadata-only) compute bit-for-bit identical
        ``processor_fingerprint``, ``artifact_key``, ``item.identity``, and
        ``pad_values`` for cross-role prefix / HiCache / L3 cache reuse.
        """
        payload = super().preprocess_fingerprint_payload()
        wrapped = payload["wrapped_processor"]
        if isinstance(wrapped, KimiK3PreprocessConfig):
            payload["wrapped_processor"] = {
                "preprocess_config": wrapped,
                "output_dtype": None,
            }
        payload.pop("feature_transport", None)
        payload.pop("gpu_image_decode", None)
        payload.pop("image_processor_backend", None)
        return payload

    @asynccontextmanager
    async def _video_gpu_preprocess_slot(self, sampled_frames: int):
        """Block until enough of the global video-frame budget is free.

        ``SGLANG_K3_VIDEO_MAX_SAMPLED_FRAMES`` bounds one request's own
        preprocessing cost, but nothing else here bounds how many of those
        per-request peaks land on the GPU at the same time -- two or more
        requests that are each individually within budget can still add up
        past available memory. This closes that gap one level up: weighted
        by sampled frame count rather than by request count, so a request
        with a small video waits less than one with a big video -- there
        is no fixed number of concurrency "slots", just a shared frame
        budget. A request whose own frame count already exceeds the budget
        is let through alone (once no other video request is in flight)
        rather than blocked forever. A no-op for non-video requests
        (``sampled_frames <= 0``; images are cheap enough not to need this)
        or when the budget is disabled.

        ``SGLANG_K3_VIDEO_MAX_QUEUE_DEPTH`` bounds how many requests may be
        waiting at this gate at once, on top of the frame budget itself. A
        sustained burst of video requests each individually within
        ``SGLANG_K3_VIDEO_MAX_SAMPLED_FRAMES`` still pays its own decode
        cost (on the IO thread pool, before this gate is ever reached)
        regardless of how long the queue here already is -- an unbounded
        queue means an unbounded amount of already-decoded frame tensors
        sitting in host memory behind it. A request that would push the
        queue past this depth is rejected with 400 (Bad Request) before it
        joins the queue, instead of queueing indefinitely; the current
        queue depth (not counting this rejected request) is logged at INFO
        level whenever a request has to queue.
        """
        if sampled_frames <= 0 or self._video_gpu_frame_budget is None:
            yield
            return
        debug = envs.SGLANG_K3_VIDEO_DEBUG_LOG.get()
        budget = self._video_gpu_frame_budget
        queue_depth_limit = self._video_gpu_queue_depth_limit
        async with self._video_gpu_condition:
            must_queue = (
                self._video_gpu_inflight_frames > 0
                and self._video_gpu_inflight_frames + sampled_frames > budget
            )
            if must_queue:
                if (
                    queue_depth_limit is not None
                    and self._video_gpu_queue_depth >= queue_depth_limit
                ):
                    raise HTTPException(
                        status_code=HTTPStatus.BAD_REQUEST,
                        detail="Internal video format error",
                    )
                self._video_gpu_queue_depth += 1
                logger.info(
                    "Kimi-K3 video GPU-preprocess: queueing for %d frames of "
                    "budget (%d/%d in use); %d request(s) now queued",
                    sampled_frames,
                    self._video_gpu_inflight_frames,
                    budget,
                    self._video_gpu_queue_depth,
                )
            if debug:
                logger.info(
                    "Kimi-K3 video GPU-preprocess: waiting for %d frames of "
                    "budget (%d/%d in use)",
                    sampled_frames,
                    self._video_gpu_inflight_frames,
                    budget,
                )
            try:
                while (
                    self._video_gpu_inflight_frames > 0
                    and self._video_gpu_inflight_frames + sampled_frames > budget
                ):
                    await self._video_gpu_condition.wait()
            finally:
                if must_queue:
                    self._video_gpu_queue_depth -= 1
            self._video_gpu_inflight_frames += sampled_frames
            if debug:
                logger.info(
                    "Kimi-K3 video GPU-preprocess: acquired %d frames of "
                    "budget (%d/%d in use)",
                    sampled_frames,
                    self._video_gpu_inflight_frames,
                    budget,
                )
        try:
            yield
        finally:
            async with self._video_gpu_condition:
                self._video_gpu_inflight_frames -= sampled_frames
                if debug:
                    logger.info(
                        "Kimi-K3 video GPU-preprocess: released %d frames of "
                        "budget (%d/%d in use)",
                        sampled_frames,
                        self._video_gpu_inflight_frames,
                        budget,
                    )
                self._video_gpu_condition.notify_all()

    @staticmethod
    def _resolve_visual_modalities(request_obj, image_count, video_count):
        modalities = []
        for modality in getattr(request_obj, "modalities", None) or []:
            if isinstance(modality, list):
                modalities.extend(modality)
            else:
                modalities.append(modality)

        if not modalities:
            return ["image"] * image_count + ["video"] * video_count
        if (
            any(modality not in ("image", "video") for modality in modalities)
            or modalities.count("image") != image_count
            or modalities.count("video") != video_count
        ):
            raise ValueError(
                "Kimi-K3 media order does not match the supplied image/video data."
            )
        return modalities

    def _reserve_gpu_preprocess(
        self, images, *, batch_id: str = "uncached"
    ) -> tuple[Optional[bool], int]:
        """Pick this batch's backend under the "auto" GPU budget.

        Returns ``(use_gpu, reserved_bytes)``. ``use_gpu`` is None when no
        budget is active, meaning "follow the static mode" exactly as before.
        A batch goes to the GPU only if its estimate fits next to everything
        already in flight; it never waits. A batch carrying an already-decoded
        tensor keeps the GPU, since the CPU processor never received tensors
        before this switch existed. The caller must release ``reserved_bytes``.
        """
        budget = self._gpu_preprocess_budget_bytes
        bypass = budget is None or not images
        has_tensor = any(isinstance(image, torch.Tensor) for image in images)
        if not self._log_preprocess_backend:
            if bypass:
                return None, 0
            if has_tensor:
                return True, 0
        estimate = (
            _estimate_gpu_preprocess_bytes(images, self._processor.preprocess_config)
            if self._log_preprocess_backend or (not bypass and not has_tensor)
            else 0
        )
        with self._gpu_preprocess_lock:
            inflight = self._gpu_preprocess_inflight_bytes
            if bypass:
                use_gpu, reserved = None, 0
                reason = "budget_disabled" if budget is None else "empty_batch"
            elif has_tensor:
                use_gpu, reserved = True, 0
                reason = "already_decoded_tensor"
            else:
                use_gpu = inflight + estimate <= budget
                reserved = estimate if use_gpu else 0
                reason = "within_budget" if use_gpu else "budget_exceeded"
            self._gpu_preprocess_inflight_bytes += reserved
            remaining = (
                budget - self._gpu_preprocess_inflight_bytes
                if budget is not None
                else None
            )
            inflight_after = self._gpu_preprocess_inflight_bytes
        # Only a budget rejection represents lost GPU capacity. Empty batches,
        # disabled budgets, and already-decoded tensors do not compete for it.
        budget_lost = estimate if reason == "budget_exceeded" else 0
        if self._log_preprocess_backend:
            logger.info(
                "Kimi-K3 preprocess budget: batch=%s mode=%s backend=%s reason=%s "
                "items=%d estimate_mib=%.2f inflight_before_mib=%.2f "
                "reserved_mib=%.2f budget_lost_mib=%.2f inflight_after_mib=%.2f "
                "budget_mib=%s remaining_after_mib=%s "
                "(logical reservation, not free device memory)",
                batch_id,
                self._image_preprocess_mode,
                "gpu" if self._processor._use_gpu(images, use_gpu) else "cpu",
                reason,
                len(images),
                estimate / 2**20,
                inflight / 2**20,
                reserved / 2**20,
                budget_lost / 2**20,
                inflight_after / 2**20,
                f"{budget / 2**20:.2f}" if budget is not None else "off",
                f"{remaining / 2**20:.2f}" if remaining is not None else "off",
            )
        return use_gpu, reserved

    def _release_gpu_preprocess(self, reserved_bytes: int) -> None:
        if reserved_bytes:
            with self._gpu_preprocess_lock:
                self._gpu_preprocess_inflight_bytes -= reserved_bytes
                inflight_after = self._gpu_preprocess_inflight_bytes
            if self._log_preprocess_backend:
                logger.info(
                    "Kimi-K3 preprocess budget: released_mib=%.2f "
                    "inflight_after_mib=%.2f budget_mib=%s "
                    "(logical reservation returned)",
                    reserved_bytes / 2**20,
                    inflight_after / 2**20,
                    (
                        f"{self._gpu_preprocess_budget_bytes / 2**20:.2f}"
                        if self._gpu_preprocess_budget_bytes is not None
                        else "off"
                    ),
                )

    async def _decode_images_for_backend(self, images, use_gpu: Optional[bool]):
        """Decode any ``_K3EncodedImage`` on the IO pool with the chosen backend."""
        if not any(isinstance(image, _K3EncodedImage) for image in images):
            return list(images)
        gpu_image_decode = self.gpu_image_decode if use_gpu is not False else False
        loop = asyncio.get_running_loop()
        return list(
            await asyncio.gather(
                *(
                    loop.run_in_executor(
                        self.io_executor,
                        _decode_encoded_image,
                        image,
                        gpu_image_decode,
                    )
                    for image in images
                )
            )
        )

    @classmethod
    def _load_single_item(cls, data, modality, *args, **kwargs):
        if modality == Modality.IMAGE and isinstance(data, KimiLoadedImage):
            # The cache-off auto path already snapshotted and decoded this item.
            return data
        item = super()._load_single_item(data, modality, *args, **kwargs)
        if (
            modality == Modality.VIDEO
            and (register := _register_video.get()) is not None
        ):
            register(item)
        return item

    def decode_media_snapshot(self, snapshot, modality):
        """Leave raw image bytes undecoded while the "auto" budget is active.

        The batch's backend is chosen in ``_run_preprocess_and_build_artifact_batch``
        from header geometry, and only then decoded -- nvJPEG would otherwise
        put the pixels on the GPU before the request could be sent to the CPU.
        Headers PIL cannot read take the regular decode path unchanged.
        """
        if (
            self._gpu_preprocess_budget_bytes is not None
            and modality == Modality.IMAGE
            and isinstance(snapshot.data, (bytes, bytearray))
        ):
            encoded = _probe_encoded_image(bytes(snapshot.data))
            if encoded is not None:
                return encoded
        return super().decode_media_snapshot(snapshot, modality)

    async def _run_preprocess_and_build_artifact_batch(self, entries):
        use_gpu, reserved = self._reserve_gpu_preprocess(
            [entry.media for entry in entries],
            batch_id=entries[0].artifact_key[:16] if entries else "empty",
        )
        try:
            decoded = await self._decode_images_for_backend(
                [entry.media for entry in entries], use_gpu
            )
            entries = [
                replace(entry, media=media) for entry, media in zip(entries, decoded)
            ]
            if self.mm_processor_executor is None:
                artifacts, eager = self._stage_deferred_artifacts(
                    entries, use_gpu=use_gpu
                )
                features = await self._preprocess_inline(
                    [entries[index].media for index in eager],
                    allow_gpu=use_gpu is not False,
                    cast=False,
                )
                return self._complete_artifacts(artifacts, entries, eager, features)
            return await self.mm_processor_executor.run(
                self.prepare_artifact_batch, entries, use_gpu=use_gpu
            )
        finally:
            self._release_gpu_preprocess(reserved)

    def _should_defer_gpu_preprocessing(self, images) -> bool:
        """
        when raw_bytes <= processed_bytes, preprocess first would introduce larger payload, so deferring gpu preprocessing would benefit
        """
        # Both explicit modes opt out of deferral, for opposite reasons.
        # Under "cpu" this gate would otherwise win first -- its own
        # precondition is `mm_feature_transport == "cpu"`, which is exactly
        # the transport a CPU run uses -- and hand the work to the vision-DP
        # owner rank's GPU, so the request would still preprocess on a GPU,
        # just in the model process. Under "gpu" deferral is simply not the
        # eager-GPU baseline being measured.
        if self._image_preprocess_mode != "auto":
            return False
        images = unwrap_kimi_images(images or [])
        if (
            not images
            or self._feature_transport.mm_feature_transport != "cpu"
            or not is_cuda()
            or not all(
                isinstance(image, Image.Image)
                or (isinstance(image, torch.Tensor) and image.dtype == torch.uint8)
                for image in images
            )
        ):
            return False

        raw_bytes = 0
        processed_bytes = 0
        config = self._processor.preprocess_config
        patch_size = config.patch_size
        for image in images:
            width, height = _get_image_dimensions(image)
            resize_config = navit_resize_config(
                width,
                height,
                patch_size,
                config.merge_kernel_size,
                config.in_patch_limit,
                config.patch_limit_on_one_side,
                config.fixed_output_tokens,
            )
            if isinstance(image, torch.Tensor):
                channels = (
                    3 if image.dim() == 2 or image.shape[0] == 1 else image.shape[0]
                )
            else:
                channels = (
                    4
                    if image.mode != "RGB"
                    and ("A" in image.getbands() or "transparency" in image.info)
                    else 3
                )
            raw_bytes += channels * width * height
            padded_width = resize_config["new_width"] + resize_config["pad_width"]
            padded_height = resize_config["new_height"] + resize_config["pad_height"]
            processed_bytes += 3 * padded_width * padded_height * torch.float32.itemsize

        return raw_bytes <= processed_bytes

    def _build_deferred_output(self, base_output):
        images = unwrap_kimi_images(base_output.images)
        (
            input_ids,
            resize_configs,
            deferred_preprocessing,
        ) = self._processor.prepare_deferred(
            base_output.input_text,
            images,
            base_output.input_ids,
        )
        offsets = self.get_mm_items_offset(
            input_ids.flatten(), self.mm_tokens.image_token_id
        )
        if len(offsets) != len(base_output.images):
            raise RuntimeError("Expected one Kimi-K3 image span for each image")

        items = []
        for image, resize_config, offset in zip(images, resize_configs, offsets):
            grid_thw = _grid_thw_from_resize_config(
                resize_config, self._processor.preprocess_config.patch_size
            )
            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=to_chw_uint8(image, resize_config),
                offsets=[offset],
                model_specific_data={
                    "image_grid_thw": torch.tensor([grid_thw], dtype=torch.int64),
                    DEFERRED_PREPROCESSING_KEY: deferred_preprocessing(
                        resize_config=resize_config
                    ),
                },
            )
            items.append(item)

        self.assign_kimi_image_identities(items, base_output.images)
        self._precompute_hashes_before_cpu_transfer(items)
        return MultimodalProcessorOutput(
            input_ids=input_ids.flatten().tolist(),
            mm_items=items,
            im_token_id=self.mm_tokens.image_token_id,
        )

    def _make_artifact(
        self,
        *,
        content_digest: str,
        artifact_key: str,
        original_size: tuple[int, int],
        resize_config: dict,
        grid_thw: tuple[int, int, int],
        feature: torch.Tensor,
        deferred: Optional[KimiK3DeferredPreprocessing] = None,
    ) -> KimiK3ImagePreprocessArtifact:
        """Freeze one image's prompt-independent preprocessing result."""
        # Check before the cast/hash OOM handlers or transport move GPU
        # patches to the host without changing the resize algorithm.
        checkpoint_retry = (
            is_hip() and deferred is None and feature.device.type == "cpu"
        )
        cast = None
        # Use the same feature-hash contract as MultimodalDataItem.
        try:
            cast = self._cast_pixel_values(feature)
            feature_hash = resolve_multimodal_item_hash(
                feature=cast, namespace=artifact_key
            )
        except RuntimeError as error:
            if feature.device.type != "cuda" or not is_cuda_out_of_memory(error):
                raise
            # The cast and the typed BLAKE3 identity match on the CPU. Keep the
            # resized pixels and redo only the step whose GPU allocation failed.
            host_feature = self._cast_pixel_values(
                (feature if cast is None else cast).cpu()
            )
            feature_hash = resolve_multimodal_item_hash(
                feature=host_feature, namespace=artifact_key
            )
            if cast is None or not self.keep_mm_features_on_device:
                cast = host_feature
        feature = cast
        if not self.keep_mm_features_on_device and feature.device.type != "cpu":
            feature = copy_to_host(feature)
        return KimiK3ImagePreprocessArtifact(
            content_digest=content_digest,
            artifact_key=artifact_key,
            feature_hash=feature_hash,
            original_size=original_size,
            resize_config=KimiK3ResizeConfig.from_dict(resize_config),
            grid_thw=grid_thw,
            feature=feature,
            deferred=deferred,
            checkpoint_retry=checkpoint_retry,
        )

    def prepare_artifact_batch(
        self,
        entries: list[MediaArtifactInput],
        *,
        processor=None,
        use_gpu: Optional[bool] = None,
    ) -> list[KimiK3ImagePreprocessArtifact]:
        """Preprocess raw cache misses into reusable per-image cache items.

        Each entry is a confirmed cache miss. It is either processed now or
        stored with the metadata needed for deferred GPU preprocessing.
        ``use_gpu`` is the "auto" budget's decision for this batch (None:
        follow the static mode). When it chose the CPU nothing is deferred,
        since deferral would only move the GPU work to the model process.
        """
        processor = processor or self._processor
        artifacts, eager = self._stage_deferred_artifacts(entries, use_gpu=use_gpu)
        with self._on_base_gpu() if eager and use_gpu is not False else nullcontext():
            options = {} if use_gpu is None else {"use_gpu": use_gpu}
            features = processor.prepare_image_features(
                [entries[index].media for index in eager], **options
            )
        return self._complete_artifacts(artifacts, entries, eager, features)

    def _stage_deferred_artifacts(self, entries, *, use_gpu=None):
        """Build the deferred artifacts; return them with the eager entries' indices."""
        artifacts: list[Optional[KimiK3ImagePreprocessArtifact]] = [None] * len(entries)
        eager = []
        config = self._processor.preprocess_config
        for index, entry in enumerate(entries):
            image = entry.media
            if use_gpu is False or not self._should_defer_gpu_preprocessing([image]):
                eager.append(index)
                continue

            width, height = _get_image_dimensions(image)
            resize_config = navit_resize_config(
                width,
                height,
                config.patch_size,
                config.merge_kernel_size,
                config.in_patch_limit,
                config.patch_limit_on_one_side,
                config.fixed_output_tokens,
            )
            grid_thw = _grid_thw_from_resize_config(resize_config, config.patch_size)
            feature = copy_to_host(to_chw_uint8(image, resize_config)).contiguous()
            artifacts[index] = self._make_artifact(
                content_digest=entry.content_digest,
                artifact_key=entry.artifact_key,
                original_size=(width, height),
                resize_config=resize_config,
                grid_thw=grid_thw,
                feature=feature,
                deferred=KimiK3DeferredPreprocessing(
                    backend="gpu",
                    image_mean=list(config.image_mean),
                    image_std=list(config.image_std),
                    transparent_bg_config=config.transparent_bg_config,
                    resize_config=resize_config,
                ),
            )
        return artifacts, eager

    def _complete_artifacts(self, artifacts, entries, eager, features):
        """Fill the eager entries' artifacts in; return all in processor-input order."""
        for index, feature, size, resize_config, grid in zip(
            eager, *features, strict=True
        ):
            if (
                feature.device.type == "cpu"
                and feature.untyped_storage().nbytes() > feature.nbytes
            ):
                # Do not keep the entire split batch alive through one cache entry.
                feature = feature.clone()
            entry = entries[index]
            artifacts[index] = self._make_artifact(
                content_digest=entry.content_digest,
                artifact_key=entry.artifact_key,
                original_size=size,
                resize_config=resize_config,
                grid_thw=grid,
                feature=feature,
            )
        if any(artifact is None for artifact in artifacts):
            raise RuntimeError("Kimi-K3 artifact batch did not produce every image")
        return artifacts

    def compose_request(
        self,
        input_text,
        artifacts: list[KimiK3ImagePreprocessArtifact],
    ) -> MultimodalProcessorOutput:
        """Compose the current request from its prompt and ordered artifacts.

        ``prepare_media_artifacts`` has already returned one artifact for each
        processor input, either from the preprocess cache or from fresh
        preprocessing. This method expands the current prompt's image tokens
        and converts each artifact into its request-specific
        ``MultimodalDataItem`` with offsets, grid metadata, feature, and feature
        hash. It does not read raw media or access the preprocess cache.
        """
        # 1. rebuild prompt-specific tokens and offsets
        original_ids = (
            input_text
            if isinstance(input_text, (list, torch.Tensor))
            else _encode_k3_special_tokens(self._tokenizer, input_text)
        )
        input_ids = _expand_k3_image_prompt_token_ids(
            original_ids,
            self.mm_tokens.image_token_id,
            [artifact.resize_config.num_tokens for artifact in artifacts],
            [artifact.original_size for artifact in artifacts],
            self._tokenizer,
        ).flatten()
        offsets = self.get_mm_items_offset(input_ids, self.mm_tokens.image_token_id)
        if len(offsets) != len(artifacts):
            raise RuntimeError("Expected one Kimi-K3 image span for each image")

        # 2. build request-owned items from prompt-independent artifacts
        items = self._build_image_items(artifacts, offsets)
        return MultimodalProcessorOutput(
            input_ids=input_ids.tolist(),
            mm_items=self._prepare_mm_items_for_transport(items),
            im_token_id=self.mm_tokens.image_token_id,
        )

    def _build_image_items(
        self,
        artifacts: list[KimiK3ImagePreprocessArtifact],
        offsets: list[tuple[int, int]],
    ) -> list[MultimodalDataItem]:
        """Turn artifacts into request items placed at ``offsets``.

        A feature-less artifact (demand preprocessing) yields an item with the
        same grid, identity and offsets but no feature; its feature is attached
        later in the scheduler from an item built here from the real artifact.
        """
        items = []
        for artifact, offset in zip(artifacts, offsets, strict=True):
            model_specific_data = {
                "image_grid_thw": torch.tensor([artifact.grid_thw], dtype=torch.int64),
                "cache_accounting_artifact_key": CacheArtifactIdentity(
                    artifact.artifact_key
                ),
            }
            if artifact.deferred is not None:
                model_specific_data[DEFERRED_PREPROCESSING_KEY] = artifact.deferred
            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=artifact.feature,
                offsets=[offset],
                model_specific_data=model_specific_data,
            )
            if envs.SGLANG_MM_SKIP_COMPUTE_HASH.get():
                item.set_hash(artifact.feature_hash)
            else:
                item.set_identity(
                    kimi_image_identity(
                        artifact.artifact_key,
                        artifact.grid_thw,
                        checkpoint_retry=artifact.checkpoint_retry,
                    )
                )
            # Only CUDA IPC benefits from deferred reconstruction; CUDA VMM shares
            # a fixed-size pool where deferred proxies pin pool chunks while waiting.
            if (
                self._feature_transport.mm_feature_transport == "cuda_ipc"
                and item.feature is not None
            ):
                item.model_specific_data[DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY] = (
                    True
                )
            items.append(item)
        return items

    def media_proc_cfg_hash(self) -> str:
        """Stable SHA-256 of K3's media_proc_cfg sent to E for P/E config verification."""
        return kimi_k3_media_proc_cfg_hash(self.media_proc_cfg)

    def _snapshot_video_bytes(self, source: Any) -> Optional[tuple[bytes, str]]:
        """Read raw encoded video bytes and return ``(payload_bytes, sha256_digest)``."""

        try:
            payload = get_video_bytes(source)
        except Exception:
            return None
        if not isinstance(payload, (bytes, bytearray)) or not payload:
            return None
        raw = payload if isinstance(payload, bytes) else bytes(payload)
        return raw, _sha256_content_digest(raw)

    async def _compute_video_content_digest_async(
        self, video: Any, raw_video_source: Any
    ) -> Optional[str]:
        """Compute a video's ``sha256:`` digest on ``io_executor`` off the event loop."""
        loop = asyncio.get_running_loop()
        source_bytes = getattr(video, "_source_bytes", None)
        if isinstance(source_bytes, (bytes, bytearray, memoryview)):
            return await loop.run_in_executor(
                self.io_executor, _sha256_content_digest, source_bytes
            )
        if isinstance(raw_video_source, (bytes, bytearray, memoryview)):
            return await loop.run_in_executor(
                self.io_executor, _sha256_content_digest, raw_video_source
            )
        snap = await loop.run_in_executor(
            self.io_executor, self._snapshot_video_bytes, raw_video_source
        )
        return snap[1] if snap is not None else None

    async def _process_mm_metadata_impl(
        self,
        image_data,
        input_text,
        request_obj,
        *,
        retain_sources: bool,
        require_preprocess_cache: bool = True,
        allow_video: bool = False,
        raise_on_corrupt_media: bool = False,
    ) -> Optional[
        tuple[
            MultimodalProcessorOutput,
            list[Any],
            list[str],
            list[KimiK3ImagePreprocessArtifact],
            list[bytes],
            list[dict[str, Any]],
            list[str],
            list[Optional[DemandVideoChunkMeta]],
        ]
    ]:
        """Compose a K3 image/video prompt from file headers only, without pixel decode.

        When ``retain_sources`` is True (P-side demand preprocessing or EPD
        demand encode), also validates and returns the retained source envelopes
        needed to materialize items later. When False (D-side metadata-only),
        skips retaining raw bytes and does not require the preprocess cache.
        When ``raise_on_corrupt_media`` is True (EPD ``--language-only``), client
        media fetch/probe/hash errors raise ``ValueError`` (HTTP 400) directly
        instead of returning ``None``.
        """
        if has_valid_data(getattr(request_obj, "audio_data", None)):
            return None
        video_data = list(getattr(request_obj, "video_data", None) or [])
        if video_data and not allow_video:
            return None
        image_data = list(image_data or [])
        if not image_data and not video_data:
            return None
        if any(self._is_preprocessed_input(i) for i in image_data):
            return None
        if (
            retain_sources
            and require_preprocess_cache
            and not self.mm_preprocess_cache.enabled
        ):
            return None
        if envs.SGLANG_MM_SKIP_COMPUTE_HASH.get():
            # That mode identifies items by feature hash, which needs pixels.
            return None
        if input_text is None:
            return None
        self.reject_caller_image_identity(image_data, request_obj)

        expected_media_count = len(image_data) + len(video_data)
        placeholder_count = self.count_image_placeholders(
            input_text, self.mm_tokens.image_token_id
        )
        if placeholder_count is None and isinstance(input_text, str):
            placeholder_count = input_text.count(self.mm_tokens.image_token)
        if placeholder_count is None or placeholder_count != expected_media_count:
            if raise_on_corrupt_media:
                raise ValueError(
                    f"Kimi-K3 prompt placeholder count ({placeholder_count}) does not "
                    f"match multimodal input count ({expected_media_count})."
                )
            return None

        if video_data:
            try:
                modalities = self._resolve_visual_modalities(
                    request_obj, len(image_data), len(video_data)
                )
            except ValueError:
                if raise_on_corrupt_media:
                    raise
                return None
        else:
            modalities = ["image"] * len(image_data)

        content_hashes = getattr(request_obj, "mm_content_hashes", None) or [
            None
        ] * len(image_data)
        if len(content_hashes) != len(image_data):
            if raise_on_corrupt_media:
                raise ValueError(
                    f"mm_content_hashes has {len(content_hashes)} entries for "
                    f"{len(image_data)} images"
                )
            return None
        try:
            content_hashes = [parse_content_hash(value) for value in content_hashes]
        except ValueError:
            if raise_on_corrupt_media:
                raise
            return None

        loop = asyncio.get_running_loop()
        try:
            image_snapshots = (
                await asyncio.gather(
                    *(
                        loop.run_in_executor(
                            self.io_executor,
                            self.snapshot_media_source,
                            source,
                            Modality.IMAGE,
                        )
                        for source in image_data
                    )
                )
                if image_data
                else []
            )
            video_snapshots = (
                await asyncio.gather(
                    *(
                        loop.run_in_executor(
                            self.io_executor,
                            self._snapshot_video_bytes,
                            source,
                        )
                        for source in video_data
                    )
                )
                if video_data
                else []
            )
        except Exception as exc:
            if raise_on_corrupt_media:
                raise ValueError(f"Could not load multimodal media: {exc}") from exc
            return None

        # Ensure processor_fingerprint is populated even when the preprocess
        # cache is disabled (D-side metadata-only does not use that cache).
        fingerprint = self._kimi_config_fingerprint()
        config = self._processor.preprocess_config

        # Fast image-only path preserves exact compose_request() behavior.
        if not video_data:
            sources, digests, artifacts = [], [], []
            raw_payloads: list[bytes] = []
            preprocess_kwargs_list: list[dict[str, Any]] = []
            for img_i, (source, snapshot, caller_hash) in enumerate(
                zip(image_data, image_snapshots, content_hashes)
            ):
                payload = snapshot.data
                if not isinstance(payload, (bytes, bytearray)):
                    return None
                if caller_hash is not None and caller_hash != snapshot.content_digest:
                    if raise_on_corrupt_media:
                        raise ValueError(
                            f"content hash mismatch for image_data[{img_i}]: "
                            f"expected {caller_hash}, got {snapshot.content_digest}"
                        )
                    return None
                payload = bytes(payload)
                encoded = _probe_encoded_image(payload)
                if encoded is None:
                    if raise_on_corrupt_media:
                        raise ValueError(
                            f"Could not decode image header for image_data[{img_i}]"
                        )
                    return None
                artifact_key = self._artifact_key(snapshot.content_digest, source)
                if retain_sources:
                    retained = _retain_image_source(source, payload)
                    if retained is None:
                        return None
                    if (
                        self._artifact_key(snapshot.content_digest, retained)
                        != artifact_key
                    ):
                        return None
                    sources.append(retained)
                    digests.append(snapshot.content_digest)
                    raw_payloads.append(payload)
                    preprocess_kwargs_list.append(
                        dict(self.artifact_preprocess_kwargs(source, Modality.IMAGE))
                    )
                resize_config = navit_resize_config(
                    encoded.width,
                    encoded.height,
                    config.patch_size,
                    config.merge_kernel_size,
                    config.in_patch_limit,
                    config.patch_limit_on_one_side,
                    config.fixed_output_tokens,
                )
                artifacts.append(
                    KimiK3ImagePreprocessArtifact(
                        content_digest=snapshot.content_digest,
                        artifact_key=artifact_key,
                        feature_hash=0,
                        original_size=(encoded.width, encoded.height),
                        resize_config=KimiK3ResizeConfig.from_dict(resize_config),
                        grid_thw=_grid_thw_from_resize_config(
                            resize_config, config.patch_size
                        ),
                        feature=None,
                    )
                )
            output = self.compose_request(input_text, artifacts)
            item_modalities = ["image"] * len(artifacts)
            video_chunk_metas: list[Optional[DemandVideoChunkMeta]] = [None] * len(
                artifacts
            )
            return (
                output,
                sources,
                digests,
                artifacts,
                raw_payloads,
                preprocess_kwargs_list,
                item_modalities,
                video_chunk_metas,
            )

        # Video or mixed image+video path: probe container/decoder metadata off the event loop.
        video_headers = await asyncio.gather(
            *(
                loop.run_in_executor(
                    self.io_executor,
                    _probe_video_header_for_planner,
                    snap[0],
                )
                if snap is not None
                else asyncio.sleep(0, result=None)
                for snap in video_snapshots
            )
        )
        if any(snap is None for snap in video_snapshots) or any(
            hdr is None for hdr in video_headers
        ):
            if raise_on_corrupt_media:
                raise ValueError(CORRUPT_VIDEO_MESSAGE)
            return None

        img_idx = 0
        vid_idx = 0
        total_sampled_frames = 0

        visual_items: list[_KimiK3VisualItem] = []
        resize_configs: list[dict] = []
        sources, digests, artifacts = [], [], []
        raw_payloads = []
        preprocess_kwargs_list = []
        item_modalities: list[str] = []
        video_chunk_metas = []

        for source_index, mod in enumerate(modalities):
            if mod == "image":
                source = image_data[img_idx]
                snapshot = image_snapshots[img_idx]
                caller_hash = content_hashes[img_idx]
                cur_img_idx = img_idx
                img_idx += 1
                payload = snapshot.data
                if not isinstance(payload, (bytes, bytearray)):
                    return None
                if caller_hash is not None and caller_hash != snapshot.content_digest:
                    if raise_on_corrupt_media:
                        raise ValueError(
                            f"content hash mismatch for image_data[{cur_img_idx}]: "
                            f"expected {caller_hash}, got {snapshot.content_digest}"
                        )
                    return None
                payload = bytes(payload)
                encoded = _probe_encoded_image(payload)
                if encoded is None:
                    if raise_on_corrupt_media:
                        raise ValueError(
                            f"Could not decode image header for image_data[{cur_img_idx}]"
                        )
                    return None
                img_preprocess_kwargs = dict(
                    self.artifact_preprocess_kwargs(source, Modality.IMAGE)
                )
                artifact_key = self._artifact_key(snapshot.content_digest, source)
                if retain_sources:
                    retained = _retain_image_source(source, payload)
                    if retained is None:
                        return None
                    if (
                        self._artifact_key(snapshot.content_digest, retained)
                        != artifact_key
                    ):
                        return None
                    sources.append(retained)
                    digests.append(snapshot.content_digest)
                    raw_payloads.append(payload)
                    preprocess_kwargs_list.append(img_preprocess_kwargs)
                resize_config = navit_resize_config(
                    encoded.width,
                    encoded.height,
                    config.patch_size,
                    config.merge_kernel_size,
                    config.in_patch_limit,
                    config.patch_limit_on_one_side,
                    config.fixed_output_tokens,
                )
                grid_thw = _grid_thw_from_resize_config(
                    resize_config, config.patch_size
                )
                visual_items.append(
                    _KimiK3VisualItem(
                        media_type="image",
                        frames=(),
                        source_index=source_index,
                        in_patch_limit=config.in_patch_limit,
                        content_digest=snapshot.content_digest,
                        frame_size=(encoded.width, encoded.height),
                        preprocess_kwargs=img_preprocess_kwargs,
                    )
                )
                resize_configs.append(resize_config)
                artifacts.append(
                    KimiK3ImagePreprocessArtifact(
                        content_digest=snapshot.content_digest,
                        artifact_key=artifact_key,
                        feature_hash=0,
                        original_size=(encoded.width, encoded.height),
                        resize_config=KimiK3ResizeConfig.from_dict(resize_config),
                        grid_thw=grid_thw,
                        feature=None,
                    )
                )
                item_modalities.append("image")
                video_chunk_metas.append(None)
                continue

            # Video source
            video_id = vid_idx
            payload, video_digest = video_snapshots[vid_idx]
            header = video_headers[vid_idx]
            vid_idx += 1
            try:
                plan = _plan_k3_video(
                    header.total_frames,
                    header.avg_fps,
                    header.width,
                    header.height,
                    self.media_proc_cfg,
                    config,
                )
            except ValueError:
                if raise_on_corrupt_media:
                    raise
                return None

            total_sampled_frames += plan.sampled_nframes
            _check_k3_frame_limit(total_sampled_frames, vid_idx)

            for chunk in plan.chunks:
                artifact_key = _k3_video_chunk_artifact_key(
                    video_content_digest=video_digest,
                    chunk_frame_indices=chunk.frame_indices,
                    in_patch_limit=chunk.in_patch_limit,
                    timestamp_text=chunk.timestamp_text,
                    frame_size=(header.width, header.height),
                    processor_fingerprint=fingerprint,
                )
                visual_items.append(
                    _KimiK3VisualItem(
                        media_type="video",
                        frames=(),
                        source_index=source_index,
                        in_patch_limit=chunk.in_patch_limit,
                        timestamp_text=chunk.timestamp_text,
                        content_digest=video_digest,
                        chunk_frame_indices=chunk.frame_indices,
                        frame_size=(header.width, header.height),
                    )
                )
                resize_configs.append(chunk.resize_config)
                artifacts.append(
                    KimiK3ImagePreprocessArtifact(
                        content_digest=video_digest,
                        artifact_key=artifact_key,
                        feature_hash=0,
                        original_size=(header.width, header.height),
                        resize_config=KimiK3ResizeConfig.from_dict(chunk.resize_config),
                        grid_thw=chunk.grid_thw,
                        feature=None,
                    )
                )
                if retain_sources:
                    sources.append(payload)
                    digests.append(video_digest)
                    raw_payloads.append(payload)
                    preprocess_kwargs_list.append({})
                item_modalities.append("video")
                video_chunk_metas.append(
                    DemandVideoChunkMeta(
                        video_id=video_id,
                        chunk_idx=chunk.chunk_idx,
                        frame_indices=chunk.frame_indices,
                        in_patch_limit=chunk.in_patch_limit,
                        timestamp_text=chunk.timestamp_text,
                        expected_grid_thw=chunk.grid_thw,
                        num_tokens=chunk.num_tokens,
                    )
                )

        original_ids = (
            input_text
            if isinstance(input_text, (list, torch.Tensor))
            else _encode_k3_special_tokens(self._tokenizer, input_text)
        )
        expanded_ids = _expand_k3_visual_prompt_token_ids(
            original_ids,
            self.mm_tokens.image_token_id,
            visual_items,
            resize_configs,
            self._tokenizer,
        ).flatten()
        offsets = self.get_mm_items_offset(expanded_ids, self.mm_tokens.image_token_id)
        if len(offsets) != len(artifacts):
            raise RuntimeError("Expected one Kimi-K3 visual span for each item/chunk")
        items = self._build_image_items(artifacts, offsets)
        output = MultimodalProcessorOutput(
            input_ids=expanded_ids.tolist(),
            mm_items=self._prepare_mm_items_for_transport(items),
            im_token_id=self.mm_tokens.image_token_id,
        )
        return (
            output,
            sources,
            digests,
            artifacts,
            raw_payloads,
            preprocess_kwargs_list,
            item_modalities,
            video_chunk_metas,
        )

    async def process_mm_metadata_async(
        self,
        image_data,
        input_text,
        request_obj,
        *,
        ticket: int,
        max_req_input_len: Optional[int] = None,
        require_preprocess_cache: bool = True,
        allow_video: bool = False,
        raise_on_corrupt_media: bool = False,
    ) -> Optional[tuple[MultimodalProcessorOutput, DemandImageSources]]:
        """Compose the prompt from media headers only, for demand preprocessing / EPD."""
        result = await self._process_mm_metadata_impl(
            image_data,
            input_text,
            request_obj,
            retain_sources=True,
            require_preprocess_cache=require_preprocess_cache,
            allow_video=allow_video,
            raise_on_corrupt_media=raise_on_corrupt_media,
        )
        if result is None:
            return None
        (
            output,
            sources,
            digests,
            artifacts,
            raw_payloads,
            preprocess_kwargs,
            item_modalities,
            video_chunk_metas,
        ) = result
        offsets = [item.offsets[0] for item in output.mm_items]
        return output, DemandImageSources(
            ticket=ticket,
            sources=sources,
            content_digests=digests,
            artifacts=artifacts,
            offsets=offsets,
            raw_payloads=raw_payloads,
            preprocess_kwargs_list=preprocess_kwargs,
            item_modalities=item_modalities,
            video_chunk_metas=video_chunk_metas,
        )

    async def process_mm_metadata_only_async(
        self,
        image_data,
        input_text,
        request_obj,
        *,
        max_req_input_len: Optional[int] = None,
    ) -> Optional[MultimodalProcessorOutput]:
        """Compose the prompt from image/video headers only, without keeping sources.

        Used on PD decode when feature tensors will be dropped before dispatch
        (``SGLANG_DISAGG_DECODE_DROP_MM_FEATURES``): avoids pixel/video decoding,
        GPU preprocessing, and preprocess-cache churn while preserving the
        exact ``input_ids``, offsets, grids, and cache identities.
        """
        result = await self._process_mm_metadata_impl(
            image_data,
            input_text,
            request_obj,
            retain_sources=False,
            require_preprocess_cache=False,
            allow_video=True,
        )
        if result is None:
            return None
        output = result[0]
        return output

    def build_precomputed_demand_output(
        self,
        demand: DemandImageSources,
        indices: list[int],
        embeddings: list[torch.Tensor],
        grid_thws: list[tuple[int, int, int]],
    ) -> MultimodalProcessorOutput:
        """Assemble demand reply items from EPD precomputed embeddings.

        Validates that each remote encoder result matches the header-derived
        grid and token count from Stage 1, and preserves the exact Stage-1
        origin-based cache identity so prefix reuse stays aligned with non-EPD
        prefill and PD decode.
        """
        if not (len(indices) == len(embeddings) == len(grid_thws)):
            raise RuntimeError(
                "EPD demand reply count mismatch: "
                f"indices={len(indices)}, embeddings={len(embeddings)}, "
                f"grids={len(grid_thws)}"
            )
        items: list[MultimodalDataItem] = []
        for index, embedding, grid_thw in zip(indices, embeddings, grid_thws):
            expected = demand.artifacts[index]
            norm_grid = tuple(int(v) for v in grid_thw)
            if len(norm_grid) == 2:
                norm_grid = (1, norm_grid[0], norm_grid[1])
            if norm_grid != tuple(expected.grid_thw):
                raise RuntimeError(
                    f"Kimi-K3 EPD demand item {index} grid mismatch: "
                    f"encoder returned {norm_grid}, expected {tuple(expected.grid_thw)}"
                )
            if not isinstance(embedding, torch.Tensor):
                raise RuntimeError(
                    f"Kimi-K3 EPD demand item {index} missing embedding tensor"
                )
            if embedding.ndim != 2:
                embedding = embedding.reshape(-1, embedding.shape[-1])
            expected_tokens = int(expected.resize_config.num_tokens)
            if embedding.shape[0] != expected_tokens:
                raise RuntimeError(
                    f"Kimi-K3 EPD demand item {index} token count mismatch: "
                    f"encoder returned {embedding.shape[0]}, expected {expected_tokens}"
                )
            expected_embedding_dim = getattr(self, "_expected_embedding_dim", None)
            if (
                expected_embedding_dim is not None
                and int(embedding.shape[-1]) != expected_embedding_dim
            ):
                raise RuntimeError(
                    f"Kimi-K3 EPD demand item {index} embedding width mismatch: "
                    f"encoder returned {int(embedding.shape[-1])}, expected {expected_embedding_dim}"
                )
            model_specific_data = {
                "image_grid_thw": torch.tensor([expected.grid_thw], dtype=torch.int64),
                "cache_accounting_artifact_key": CacheArtifactIdentity(
                    expected.artifact_key
                ),
            }
            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=None,
                precomputed_embeddings=embedding,
                offsets=[demand.offsets[index]],
                model_specific_data=model_specific_data,
            )
            if envs.SGLANG_MM_SKIP_COMPUTE_HASH.get():
                item.set_hash(expected.feature_hash)
            else:
                item.set_identity(
                    kimi_image_identity(expected.artifact_key, expected.grid_thw)
                )
            items.append(item)
        return MultimodalProcessorOutput(
            mm_items=self._prepare_mm_items_for_transport(items),
            im_token_id=self.mm_tokens.image_token_id,
        )

    async def materialize_images_async(
        self, demand: DemandImageSources, indices: list[int]
    ) -> MultimodalProcessorOutput:
        """Preprocess the requested images of a demand request.

        Runs the same cached artifact path as ``process_mm_data_async`` and
        returns items at the request's offsets, with features. A decode error
        raises the full path's ``ValueError``; an artifact that disagrees with
        the header-derived metadata raises RuntimeError.
        """
        _release_preprocess_cache(
            threshold_bytes=self._preprocess_release_threshold_bytes
        )
        try:
            artifacts = await self.prepare_media_artifacts(
                [demand.sources[i] for i in indices],
                content_hashes=[demand.content_digests[i] for i in indices],
            )
            for index, artifact in zip(indices, artifacts, strict=True):
                expected = demand.artifacts[index]
                if (
                    artifact.artifact_key != expected.artifact_key
                    or tuple(artifact.grid_thw) != tuple(expected.grid_thw)
                    or tuple(artifact.original_size) != tuple(expected.original_size)
                    or artifact.resize_config.num_tokens
                    != expected.resize_config.num_tokens
                ):
                    raise RuntimeError(
                        f"Kimi-K3 demand image {index} does not match its header "
                        f"metadata: grid {artifact.grid_thw} != {expected.grid_thw}"
                    )
                if not artifact.has_feature:
                    raise RuntimeError(
                        f"Kimi-K3 demand image {index} has no feature after "
                        "preprocessing"
                    )
            items = self._build_image_items(
                artifacts, [demand.offsets[i] for i in indices]
            )
            return MultimodalProcessorOutput(
                mm_items=self._prepare_mm_items_for_transport(items),
                im_token_id=self.mm_tokens.image_token_id,
            )
        finally:
            _release_preprocess_cache(
                threshold_bytes=self._preprocess_release_threshold_bytes
            )

    async def materialize_video_chunks_async(
        self, demand: DemandImageSources, indices: list[int]
    ) -> MultimodalProcessorOutput:
        """Locally decode and build deferred/GPU-ready features for video chunks.

        Used exclusively when ``--epd-enable-local-fallback`` falls back on P
        after all remote encoders fail for a video chunk group.
        """

        if not indices:
            return MultimodalProcessorOutput(
                mm_items=[], im_token_id=self.mm_tokens.image_token_id
            )

        by_video: dict[int, list[int]] = {}
        for idx in indices:
            chunk_meta = demand.video_chunk_at(idx)
            if chunk_meta is None:
                raise RuntimeError(
                    f"Missing DemandVideoChunkMeta for local video fallback index={idx}"
                )
            by_video.setdefault(chunk_meta.video_id, []).append(idx)

        loop = asyncio.get_running_loop()
        decode_threads = envs.SGLANG_K3_VIDEO_DECODE_THREADS.get()
        config = self._processor.preprocess_config
        item_by_index: dict[int, MultimodalDataItem] = {}

        def _decode_video_group(payload: bytes, group_indices: list[int]):
            from sglang.srt.multimodal.media_budget import decoding_admitted_media

            with decoding_admitted_media(payload):
                video = load_video(payload, use_gpu=False)
            try:
                unique_frames = sorted(
                    {
                        int(f)
                        for idx in group_indices
                        for f in demand.video_chunk_at(idx).frame_indices
                    }
                )
                try:
                    if hasattr(video, "get_frames_as_tensor"):
                        decoded = video.get_frames_as_tensor(
                            unique_frames, num_threads=decode_threads
                        )
                    elif hasattr(video, "get_frames_at"):
                        decoded = video.get_frames_at(unique_frames)
                    else:
                        decoded = [video[i] for i in unique_frames]
                except RuntimeError as e:
                    if is_corrupt_video_error(e):
                        raise ValueError(CORRUPT_VIDEO_MESSAGE) from e
                    raise
                if len(decoded) != len(unique_frames):
                    raise ValueError(CORRUPT_VIDEO_MESSAGE)
                frame_map = {
                    idx: _video_frame_to_chw(frame)
                    for idx, frame in zip(unique_frames, decoded)
                }
                return frame_map
            finally:
                close = getattr(video, "close", None)
                if close is not None:
                    close()

        for _vid_id, group_indices in by_video.items():
            payload = demand.raw_bytes_at(group_indices[0])
            frame_map = await loop.run_in_executor(
                self.io_executor, _decode_video_group, payload, group_indices
            )
            for idx in group_indices:
                expected = demand.artifacts[idx]
                chunk_meta = demand.video_chunk_at(idx)
                stacked = torch.stack(
                    [frame_map[int(f)] for f in chunk_meta.frame_indices], dim=0
                )
                model_specific_data = {
                    "image_grid_thw": torch.tensor(
                        [expected.grid_thw], dtype=torch.int64
                    ),
                    "cache_accounting_artifact_key": CacheArtifactIdentity(
                        expected.artifact_key
                    ),
                    DEFERRED_PREPROCESSING_KEY: KimiK3DeferredPreprocessing(
                        backend="gpu",
                        image_mean=list(config.image_mean),
                        image_std=list(config.image_std),
                        transparent_bg_config=config.transparent_bg_config,
                        resize_config=expected.resize_config.as_dict(),
                        is_video_chunk=True,
                        version=FLOAT_PREPROCESSING_VERSION
                        if is_hip()
                        else DEFERRED_PREPROCESSING_VERSION,
                    ),
                }
                item = MultimodalDataItem(
                    modality=Modality.IMAGE,
                    feature=stacked,
                    offsets=[demand.offsets[idx]],
                    model_specific_data=model_specific_data,
                )
                if envs.SGLANG_MM_SKIP_COMPUTE_HASH.get():
                    item.set_hash(expected.feature_hash)
                else:
                    item.set_identity(
                        kimi_image_identity(expected.artifact_key, expected.grid_thw)
                    )
                if (
                    self._feature_transport.mm_feature_transport == "cuda_ipc"
                    and item.feature is not None
                ):
                    item.model_specific_data[
                        DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY
                    ] = True
                item_by_index[idx] = item

        items = [item_by_index[idx] for idx in indices]
        return MultimodalProcessorOutput(
            mm_items=self._prepare_mm_items_for_transport(items),
            im_token_id=self.mm_tokens.image_token_id,
        )

    async def _stage_raw_images(self, image_data) -> Optional[tuple[list, list]]:
        """Fetch each raw image once and read its header, without decoding.

        Returns staged inputs and their snapshots, or None when any input
        is not plain raw media. The caller then
        keeps the previous path untouched. URLs are downloaded here exactly
        once, and the bytes are reused for the real decode.
        """
        if not image_data or any(self._is_preprocessed_input(i) for i in image_data):
            return None
        loop = asyncio.get_running_loop()
        try:
            snapshots = await asyncio.gather(
                *(
                    loop.run_in_executor(self.io_executor, snapshot_media, item)
                    for item in image_data
                )
            )
        except Exception:
            # Let the regular loader raise its usual, client-facing error.
            return None
        staged = []
        for snapshot in snapshots:
            data = snapshot.data
            if isinstance(data, (bytes, bytearray)):
                encoded = _probe_encoded_image(bytes(data))
                if encoded is None:
                    return None
                staged.append(encoded)
            elif isinstance(data, (Image.Image, torch.Tensor)):
                staged.append(data)
            else:
                return None
        return staged, snapshots

    async def _process_mm_data_uncached(
        self, image_data, input_text, request_obj, **kwargs
    ):
        """Uncached path; under the "auto" budget, pick the backend first."""
        original_image_data = list(image_data or [])
        video_data = request_obj.video_data
        staged = (
            await self._stage_raw_images(original_image_data)
            if self._gpu_preprocess_budget_bytes is not None and not video_data
            else None
        )
        if staged is None:
            return await self._process_mm_data_uncached_impl(
                image_data, input_text, request_obj, **kwargs
            )

        staged, snapshots = staged
        use_gpu, reserved = self._reserve_gpu_preprocess(staged)
        try:
            decoded = await self._decode_images_for_backend(staged, use_gpu)
            # Both backends use the original digest and options. Re-snapshotting
            # decoded PIL pixels would change identity and re-charge raw bytes.
            staged_image_data = [
                KimiLoadedImage(image, snapshot.content_digest, source=source)
                for image, snapshot, source in zip(
                    decoded, snapshots, original_image_data, strict=True
                )
            ]
            return await self._process_mm_data_uncached_impl(
                staged_image_data,
                input_text,
                request_obj,
                use_gpu=use_gpu,
                raw_image_sources=original_image_data,
                **kwargs,
            )
        finally:
            self._release_gpu_preprocess(reserved)

    async def _process_mm_data_uncached_impl(
        self,
        image_data,
        input_text,
        request_obj,
        use_gpu=None,
        raw_image_sources=None,
        submit_video=None,
        **kwargs,
    ):
        """Compatibility path for precomputed inputs and lightweight test stubs."""
        image_data = list(image_data or [])
        raw_image_sources = (
            list(raw_image_sources) if raw_image_sources is not None else image_data
        )
        video_data = list(request_obj.video_data or [])
        expected_image_count = len(image_data or [])
        placeholder_count = self.count_image_placeholders(
            input_text, self.mm_tokens.image_token_id
        )
        if video_data:
            if isinstance(input_text, torch.Tensor):
                input_text = input_text.flatten().tolist()
            base_output = await self.fast_load_mm_data(
                prompt=input_text,
                image_data=image_data,
                video_data=video_data,
                multimodal_tokens=self.mm_tokens,
                discard_alpha_channel=False,
                input_ids=input_text if placeholder_count is not None else None,
            )
        elif placeholder_count is not None:
            base_output = await self.fast_load_mm_data(
                prompt=input_text,
                image_data=image_data,
                multimodal_tokens=self.mm_tokens,
                discard_alpha_channel=False,
                input_ids=input_text,
            )
        else:
            base_output = await self.load_mm_data(
                prompt=input_text,
                image_data=image_data,
                multimodal_tokens=self.mm_tokens,
                discard_alpha_channel=False,
            )
        loaded_images = list(base_output.images or [])
        loaded_videos = list(base_output.videos or [])
        if len(loaded_images) != expected_image_count or len(loaded_videos) != len(
            video_data
        ):
            raise ValueError(
                "Kimi visual placeholders must map one-to-one to source media: "
                f"expected {expected_image_count} image(s) and {len(video_data)} "
                f"video(s), loaded {len(loaded_images)} image(s) and "
                f"{len(loaded_videos)} video(s)"
            )

        # Read by _video_gpu_preprocess_slot below regardless of whether
        # this request has any video (stays 0 for image-only requests, in
        # which case that slot is a no-op).
        total_sampled_frames = 0
        if video_data:
            modalities = self._resolve_visual_modalities(
                request_obj, len(image_data), len(video_data)
            )
            timing = await submit_video(
                _admit_k3_videos, loaded_videos, self.media_proc_cfg
            )
            image_iter = iter(loaded_images)
            image_src_iter = iter(raw_image_sources)
            video_iter = iter(zip(loaded_videos, timing, strict=True))
            video_src_iter = iter(video_data)
            visual_items = []
            for source_index, modality in enumerate(modalities):
                if modality == "image":
                    image = next(image_iter)
                    raw_image_source = next(image_src_iter)
                    img_source = (
                        image.source
                        if isinstance(image, KimiLoadedImage)
                        and image.source is not None
                        else raw_image_source
                    )
                    visual_items.append(
                        _KimiK3VisualItem(
                            media_type="image",
                            # MoonViT preprocessing reads the decoded image;
                            # the loader's digest and request preprocess kwargs
                            # stay the item's identity.
                            frames=tuple(unwrap_kimi_images([image])),
                            source_index=source_index,
                            in_patch_limit=int(self.media_proc_cfg["in_patch_limit"]),
                            content_digest=(
                                image.content_digest
                                if isinstance(image, KimiLoadedImage)
                                else None
                            ),
                            preprocess_kwargs=dict(
                                self.artifact_preprocess_kwargs(
                                    img_source, Modality.IMAGE
                                )
                            ),
                        )
                    )
                    continue

                video, (total_frames, avg_fps) = next(video_iter)
                raw_video_source = next(video_src_iter)
                video_content_digest = await self._compute_video_content_digest_async(
                    video, raw_video_source
                )
                chunks = await submit_video(
                    _split_k3_video,
                    video,
                    self.media_proc_cfg,
                    source_index,
                    content_digest=video_content_digest,
                    timing=(total_frames, avg_fps),
                )
                sampled_frames = sum(len(item.frames) for item in chunks)
                total_sampled_frames += sampled_frames
                logger.info(
                    "Kimi-K3 video request rid=%s source_index=%d "
                    "duration=%.1fs source_frames=%d avg_fps=%.2f "
                    "sampled_frames=%d chunks=%d total_sampled_frames=%d",
                    request_obj.rid,
                    source_index,
                    total_frames / avg_fps if avg_fps > 0 else float("nan"),
                    total_frames,
                    avg_fps,
                    sampled_frames,
                    len(chunks),
                    total_sampled_frames,
                )
                visual_items.extend(chunks)

            # K3 uses the image placeholder id for every MoonViT grid. The T
            # dimension distinguishes temporal video chunks from still images.
            base_output.images = visual_items
            base_output.videos = []
        elif len(loaded_images) == len(raw_image_sources):
            base_output.images = [
                replace(img, source=src) if isinstance(img, KimiLoadedImage) else img
                for img, src in zip(loaded_images, raw_image_sources)
            ]

        if use_gpu is not False and self._should_defer_gpu_preprocessing(
            base_output.images
        ):
            return self._build_deferred_output(base_output)
        async with self._video_gpu_preprocess_slot(total_sampled_frames):
            mm_items, input_ids, _ = await self.process_and_combine_mm_data_async(
                base_output,
                self.mm_tokens,
                sglang_original_input_ids=base_output.input_ids,
                sglang_use_gpu=use_gpu,
            )
        if self._feature_transport.mm_feature_transport == "cuda_ipc":
            for item in mm_items:
                item.model_specific_data[DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY] = (
                    True
                )
        return MultimodalProcessorOutput(
            input_ids=input_ids.flatten().tolist(),
            mm_items=mm_items,
            im_token_id=self.mm_tokens.image_token_id,
        )

    def kimi_content_config_digest(self, media) -> str:
        self._kimi_config_fingerprint()
        if isinstance(media, _KimiK3VisualItem):
            return self._visual_item_digest(media)
        if isinstance(media, KimiLoadedImage):
            source = media.source if media.source is not None else media.image
            return self._artifact_key(media.content_digest, source)
        return self._artifact_key(snapshot_media(media).content_digest, media)

    def _visual_item_digest(self, item: _KimiK3VisualItem) -> str:
        """Identity of one MoonViT grid of a mixed image/video request.

        An image keeps the digest of its source bytes and request preprocess
        options (e.g. ``detail="high"``), so it shares cache entries with the
        same image in an image-only request and matches header-metadata paths.
        A video chunk uses origin-based identity (raw video bytes digest +
        chunk frame indices + sampling params + frame size) whenever
        ``content_digest`` and ``chunk_frame_indices`` are known, so EPD P,
        non-EPD P, and D compute identical cache keys without decoding pixels.
        """
        if item.media_type == "image":
            digest = (
                item.content_digest or snapshot_media(item.frames[0]).content_digest
            )
            if item.preprocess_kwargs is not None:
                return build_artifact_key(
                    digest,
                    modality="image",
                    processor_fingerprint=self._kimi_config_fingerprint(),
                    preprocess_kwargs=item.preprocess_kwargs,
                )
            return self._artifact_key(digest, item.frames[0])
        if item.content_digest is not None and item.chunk_frame_indices is not None:
            return _k3_video_chunk_artifact_key(
                video_content_digest=item.content_digest,
                chunk_frame_indices=item.chunk_frame_indices,
                in_patch_limit=item.in_patch_limit,
                timestamp_text=item.timestamp_text,
                frame_size=item.size,
                processor_fingerprint=self._kimi_config_fingerprint(),
            )
        parts = [
            "video",
            str(item.in_patch_limit),
            item.timestamp_text,
            *(snapshot_media(frame).content_digest for frame in item.frames),
        ]
        digest = (
            CONTENT_HASH_PREFIX + hashlib.sha256("\n".join(parts).encode()).hexdigest()
        )
        return self._artifact_key(digest, {"in_patch_limit": item.in_patch_limit})

    async def _process_video_request(
        self, image_data, input_text, request_obj, submit_video
    ):
        if getattr(request_obj, "mm_content_hashes", None):
            raise ValueError("Video requests do not support mm_content_hashes")
        if any(self._is_preprocessed_input(image) for image in image_data or []):
            raise ValueError("Video requests do not support preprocessed images")
        input_ids = (
            _encode_k3_special_tokens(self._tokenizer, input_text)
            if isinstance(input_text, str)
            else torch.as_tensor(input_text).flatten().tolist()
        )

        base_output = await self.fast_load_mm_data(
            prompt="",  # the prompt is spliced below from input_ids
            image_data=image_data,
            video_data=request_obj.video_data,
            # The dedicated-slot path runs its frame resize on the host.
            video_decode_device="cpu",
            multimodal_tokens=self.mm_tokens,
            discard_alpha_channel=False,
        )
        if not all(
            isinstance(video, VideoDecoderWrapper) for video in base_output.videos
        ):
            # Decoded frames and preprocessed videos carry no frame rate.
            raise ValueError("Video input must be a URL, file path or encoded bytes")
        # Videos need no processor clone, so they decode on the IO pool and do
        # not hold the processor workers that image requests wait on.
        plans = await submit_video(
            _admit_k3_videos,
            base_output.videos,
            self.media_proc_cfg,
            slot_config=self._processor.preprocess_config,
        )
        video_futures = [
            submit_video(
                _preprocess_k3_video,
                video,
                self.media_proc_cfg,
                self._processor.preprocess_config,
                self._pixel_values_dtype,
                plan,
            )
            for video, plan in zip(base_output.videos, plans, strict=True)
        ]
        try:
            if not base_output.images:
                image_features = ([], [], [], [])
            elif self.mm_processor_executor is None:
                image_features = await self._preprocess_inline(base_output.images)
            else:
                image_features = await self.mm_processor_executor.run(
                    self._prepare_image_features, base_output.images
                )
            videos = await asyncio.gather(*video_futures)
        except BaseException:
            # A failed or cancelled request must not keep decoding its videos.
            for future in video_futures:
                future.cancel()
            raise

        pad_id = self.mm_tokens.image_token_id
        images = [
            (
                _expand_k3_image_prompt_token_ids(
                    [pad_id],
                    pad_id,
                    [resize_config["num_tokens"]],
                    [size],
                    self._tokenizer,
                )
                .flatten()
                .tolist(),
                [(feature, grid)],
            )
            for feature, size, resize_config, grid in zip(*image_features)
        ]
        videos = [
            (
                _k3_video_prompt_ids(
                    self._tokenizer, size, timestamps, chunk_tokens, pad_id
                ),
                chunks,
            )
            for size, timestamps, chunk_tokens, chunks in videos
        ]
        input_ids, features = _splice_k3_media(
            input_ids,
            image_token_id=pad_id,
            video_slot_token_id=self.video_slot_token_id,
            images=images,
            videos=videos,
        )
        offsets = self.get_mm_items_offset(torch.tensor(input_ids), pad_id)
        if len(offsets) != len(features):
            raise RuntimeError("Expected one Kimi-K3 media span per image or chunk")
        items = []
        for (feature, grid_thw), offset in zip(features, offsets):
            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=feature,
                offsets=[offset],
                model_specific_data={
                    "image_grid_thw": torch.tensor([grid_thw], dtype=torch.int64)
                },
            )
            if feature.is_cuda and self.keep_mm_features_on_device:
                item.model_specific_data[DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY] = (
                    True
                )
            items.append(item)
        # Host-side video chunks are hashed on the hash pool, not the event loop.
        await self.hash_executor.set_pad_values(items)
        self._precompute_hashes_before_cpu_transfer(items)
        return MultimodalProcessorOutput(
            input_ids=input_ids,
            mm_items=self._prepare_mm_items_for_transport(items),
            im_token_id=pad_id,
        )

    def _prepare_image_features(
        self, images, *, processor=None, allow_gpu=True, retry_on_cpu=True, cast=True
    ):
        processor = processor or self._processor
        with self._on_base_gpu() if allow_gpu and images else nullcontext():
            features, *rest = processor.prepare_image_features(
                unwrap_kimi_images(images),
                allow_gpu=allow_gpu,
                retry_on_cpu=retry_on_cpu,
            )
        if cast:
            features = [self._cast_pixel_values(feature) for feature in features]
        return features, *rest

    async def _preprocess_inline(self, images, *, allow_gpu=True, cast=True):
        try:
            return self._prepare_image_features(
                images, allow_gpu=allow_gpu, retry_on_cpu=False, cast=cast
            )
        except RuntimeError as error:
            if (
                not allow_gpu
                or not self.retry_on_cpu_after_gpu_oom
                or not is_cuda_out_of_memory(error)
            ):
                raise
        # Outside the except block, whose traceback pins the failed attempt's tensors.
        logger.warning("Kimi-K3 preprocessing ran out of GPU memory; retrying on CPU")
        platforms.current_platform.empty_cache()
        # The CPU redo takes seconds; on the event loop it would stall every stream.
        return await asyncio.get_running_loop().run_in_executor(
            _CPU_REDO_POOL,
            functools.partial(
                self._prepare_image_features, images, allow_gpu=False, cast=cast
            ),
        )

    async def process_mm_data_async(
        self,
        image_data: List[Union[str, bytes, Dict]],
        input_text,
        request_obj,
        *args,
        **kwargs,
    ):
        audio_data = kwargs.get("audio_data") or getattr(
            request_obj, "audio_data", None
        )
        if audio_data:
            raise ValueError(
                "Kimi-K3 supports image and video input (without audio track) only"
            )
        self.reject_caller_image_identity(image_data, request_obj)

        image_data = list(image_data or [])
        video_data = list(request_obj.video_data or [])
        expected_media_count = len(image_data) + len(video_data)
        placeholder_count = self.count_image_placeholders(
            input_text, self.mm_tokens.image_token_id
        )
        if video_data and isinstance(input_text, str):
            placeholder_count = input_text.count(self.mm_tokens.image_token)
        # Chat and metadata-first P/D use a pad per source. A media_content
        # token elsewhere in such a prompt must not change video sampling.
        if (
            video_data
            and placeholder_count == len(image_data)
            and self.video_slot_token_id is not None
        ):
            slot_count = (
                input_text.count(KIMI_K3_VIDEO_SLOT)
                if isinstance(input_text, str)
                else self.count_image_placeholders(input_text, self.video_slot_token_id)
            )
            if slot_count == len(video_data):
                with (
                    _preprocess_cache_scope(self._preprocess_release_threshold_bytes),
                    _video_jobs(self.io_executor) as submit_video,
                ):
                    return await self._process_video_request(
                        image_data, input_text, request_obj, submit_video
                    )
        if placeholder_count is not None and placeholder_count != expected_media_count:
            raise ValueError(
                "Kimi visual placeholders must map one-to-one to source media: "
                f"expected {expected_media_count}, found {placeholder_count} token(s)"
            )

        if video_data:
            self._resolve_visual_modalities(
                request_obj, len(image_data), len(video_data)
            )
        with _preprocess_cache_scope(self._preprocess_release_threshold_bytes):
            if video_data:
                with _video_jobs(self.io_executor) as submit_video:
                    return await self._process_mm_data_uncached(
                        image_data,
                        input_text,
                        request_obj,
                        submit_video=submit_video,
                        **kwargs,
                    )
            if (
                any(self._is_preprocessed_input(item) for item in image_data)
                or not self.mm_preprocess_cache.enabled
            ):
                return await self._process_mm_data_uncached(
                    image_data, input_text, request_obj, **kwargs
                )
            artifacts = await self.prepare_media_artifacts(
                image_data,
                content_hashes=request_obj.mm_content_hashes,
            )
            return self.compose_request(input_text, artifacts)

    def get_mm_data(self, prompt, embeddings, **kwargs):
        img_grid_thw = kwargs.get("img_grid_thw", None)
        output = self._build_kimi_mm_data_from_grids(
            prompt=prompt,
            embeddings=embeddings,
            image_token_id=self.mm_tokens.image_token_id,
            img_grid_thw=img_grid_thw,
        )
        image_sizes = kwargs.get("original_image_sizes")
        if image_sizes is None:
            return output

        counts = [self._num_image_tokens_from_grid(grid) for grid in img_grid_thw]
        if len(image_sizes) != len(counts):
            raise ValueError(
                "Expected one original image size for each K3 encoder grid."
            )
        output.input_ids = (
            _expand_k3_image_prompt_token_ids(
                prompt,
                self.mm_tokens.image_token_id,
                counts,
                [tuple(size) for size in image_sizes],
                self._tokenizer,
            )
            .flatten()
            .tolist()
        )

        search_start = 0
        for item, count in zip(output.mm_items, counts):
            start = output.input_ids.index(self.mm_tokens.image_token_id, search_start)
            item.offsets = [(start, start + count - 1)]
            search_start = start + count
        return output
