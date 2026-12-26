"""Binary wire protocol for ``POST /encode_bin``.

Framing (``Content-Type: application/octet-stream``)::

    +--------------------+---------------------+---------------+---------------+-----+
    | header_len (u32BE) | header_json (UTF-8) | blob_0 bytes  | blob_1 bytes  | ... |
    +--------------------+---------------------+---------------+---------------+-----+

``header_json`` carries standard encode metadata (``req_id``, ``modality``,
``num_parts``, ``part_idx``, ``prefill_host``, ``embedding_port``, optional
``patch_count``, ``timeout_s``, ``media_proc_cfg_hash``, ``time_stats_json``)
plus an ``items`` list where each entry declares ``blob_len`` and per-item
metadata (``content_hash``, ``expected_grid_thw``, ``original_size``,
``preprocess_kwargs``, ``video_chunks``, ...).  Zero base64 inflation, zero
double-download for media bytes already fetched on P.
"""

from __future__ import annotations

import struct
from typing import Any, Dict, List, Sequence, Tuple

import meteorjson

ENCODE_BIN_CONTENT_TYPE = "application/octet-stream"
_HEADER_LEN_STRUCT = struct.Struct(">I")
_MAX_HEADER_BYTES = 16 * 1024 * 1024  # 16 MiB safety cap for JSON header


def pack_encode_bin(
    header: Dict[str, Any],
    blobs: Sequence[bytes],
) -> bytes:
    """Serialize ``header`` + raw ``blobs`` into a single binary HTTP body.

    ``header["items"]`` must have the same length as ``blobs``; each item's
    ``blob_len`` is written/overwritten from the actual blob length so packing
    cannot silently drift out of sync with the trailing bytes.
    """
    items = header.get("items")
    if not isinstance(items, list) or len(items) != len(blobs):
        raise ValueError(
            f"pack_encode_bin requires len(header['items']) == len(blobs); "
            f"got items={None if items is None else len(items)}, blobs={len(blobs)}"
        )

    normalized_items = []
    blob_parts: List[bytes] = []
    for item_meta, blob in zip(items, blobs):
        if not isinstance(item_meta, dict):
            raise ValueError("Each encode_bin item descriptor must be a dict")
        if isinstance(blob, (bytearray, memoryview)):
            blob = bytes(blob)
        if not isinstance(blob, bytes):
            raise TypeError(f"encode_bin blob must be bytes, got {type(blob).__name__}")
        entry = dict(item_meta)
        entry["blob_len"] = len(blob)
        normalized_items.append(entry)
        blob_parts.append(blob)

    header_copy = dict(header)
    header_copy["items"] = normalized_items
    header_bytes = meteorjson.dumps(header_copy)
    if len(header_bytes) > _MAX_HEADER_BYTES:
        raise ValueError(
            f"encode_bin header too large: {len(header_bytes)} > {_MAX_HEADER_BYTES}"
        )

    total_len = _HEADER_LEN_STRUCT.size + len(header_bytes) + sum(
        len(b) for b in blob_parts
    )
    buf = bytearray(total_len)
    offset = 0
    _HEADER_LEN_STRUCT.pack_into(buf, offset, len(header_bytes))
    offset += _HEADER_LEN_STRUCT.size
    buf[offset : offset + len(header_bytes)] = header_bytes
    offset += len(header_bytes)
    for blob in blob_parts:
        end = offset + len(blob)
        buf[offset:end] = blob
        offset = end
    return bytes(buf)


def unpack_encode_bin(body: bytes) -> Dict[str, Any]:
    """Parse a binary ``/encode_bin`` body into a standard encoder request dict.

    Raises ``ValueError`` for any framing, JSON, or length mismatch so the HTTP
    handler can turn it directly into HTTP 400.
    """
    if not isinstance(body, (bytes, bytearray, memoryview)):
        raise ValueError("encode_bin body must be bytes-like")
    total_len = len(body)
    if total_len < _HEADER_LEN_STRUCT.size:
        raise ValueError("encode_bin body shorter than 4-byte header length prefix")

    (header_len,) = _HEADER_LEN_STRUCT.unpack_from(body, 0)
    if header_len == 0 or header_len > _MAX_HEADER_BYTES:
        raise ValueError(f"invalid encode_bin header_len={header_len}")

    header_end = _HEADER_LEN_STRUCT.size + header_len
    if header_end > total_len:
        raise ValueError(
            f"truncated encode_bin header: need {header_end} bytes, got {total_len}"
        )

    try:
        header = meteorjson.loads(body[_HEADER_LEN_STRUCT.size : header_end])
    except Exception as exc:
        raise ValueError(f"invalid encode_bin JSON header: {exc}") from exc

    if not isinstance(header, dict):
        raise ValueError("encode_bin JSON header must be an object")

    items_meta = header.pop("items", None)
    if not isinstance(items_meta, list) or len(items_meta) == 0:
        raise ValueError("encode_bin header requires a non-empty 'items' list")

    mm_items: List[Dict[str, Any]] = []
    offset = header_end
    for idx, item_meta in enumerate(items_meta):
        if not isinstance(item_meta, dict):
            raise ValueError(f"encode_bin items[{idx}] must be an object")
        blob_len = item_meta.get("blob_len")
        if (
            not isinstance(blob_len, int)
            or isinstance(blob_len, bool)
            or blob_len < 0
        ):
            raise ValueError(f"encode_bin items[{idx}] has invalid blob_len={blob_len!r}")
        end = offset + blob_len
        if end > total_len:
            raise ValueError(
                f"truncated encode_bin blob {idx}: need {end} bytes, got {total_len}"
            )
        blob = bytes(body[offset:end])
        offset = end

        item_dict: Dict[str, Any] = {
            key: value for key, value in item_meta.items() if key != "blob_len"
        }
        if "media_proc_cfg_hash" in header and "media_proc_cfg_hash" not in item_dict:
            item_dict["media_proc_cfg_hash"] = header["media_proc_cfg_hash"]
        item_dict["bytes"] = blob
        mm_items.append(item_dict)

    if offset != total_len:
        raise ValueError(
            f"trailing bytes in encode_bin body: parsed {offset}, total {total_len}"
        )

    header["mm_items"] = mm_items
    return header


def _validate_positive_grid_thw(grid: Any) -> Tuple[int, int, int]:
    """Validate and parse a 3-element positive integer ``expected_grid_thw``."""
    if not isinstance(grid, (list, tuple)) or len(grid) != 3:
        raise ValueError(f"expected_grid_thw must be a 3-element list, got {grid!r}")
    dims: List[int] = []
    for dim in grid:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError(
                f"expected_grid_thw elements must be positive integers, got {grid!r}"
            )
        dims.append(int(dim))
    return dims[0], dims[1], dims[2]


def extract_expected_grid_thws(
    request: Dict[str, Any], *, strict: bool = False
) -> Tuple[List[Tuple[int, int, int]], int]:
    """Return per-item ``expected_grid_thw`` entries (if present) and patch sum."""
    grids: List[Tuple[int, int, int]] = []
    patch_sum = 0
    for item in request.get("mm_items") or ():
        if not isinstance(item, dict):
            continue
        if "video_chunks" in item:
            chunks = item["video_chunks"]
            if chunks is None:
                continue
            if not isinstance(chunks, list):
                if strict:
                    raise ValueError(
                        f"video_chunks must be a list, got {type(chunks).__name__}"
                    )
                continue
            for chunk in chunks:
                if not isinstance(chunk, dict):
                    if strict:
                        raise ValueError("each video_chunks entry must be a dict")
                    continue
                g = chunk.get("expected_grid_thw")
                if g is None:
                    continue
                try:
                    t, h, w = _validate_positive_grid_thw(g)
                except ValueError:
                    if strict:
                        raise
                    continue
                grids.append((t, h, w))
                patch_sum += t * h * w
            continue
        g = item.get("expected_grid_thw")
        if g is None:
            continue
        try:
            t, h, w = _validate_positive_grid_thw(g)
        except ValueError:
            if strict:
                raise
            continue
        grids.append((t, h, w))
        patch_sum += t * h * w
    return grids, patch_sum
