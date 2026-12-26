"""Opt-in EPD stage timing (``SGLANG_EPD_STAGE_METRICS=1``).

Each encode request carries a small ``_epd_stage`` dict that E fills with
per-stage durations (body read, DP dispatch, queue, preprocess, ViT forward,
D2H, send) and returns to P in the ``/encode_bin`` response. P adds its own
per-item timings (router pick, remote wait, embedding materialize) and the
tokenizer adds the post-encode path (identity finalize, feature transport,
send to scheduler). Every record is logged as one ``EPD_STAGE <json>`` line
so E and P records join on ``req_id`` without clock sync, and each duration
is observed in the ``sglang:epd_stage_seconds{side,stage,modality}``
histogram.

When the switch is off, call sites only test ``stage is None``: no dict, no
extra CUDA synchronization, no log line.
"""

import json
import logging
from typing import Any, Dict, Optional

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

STAGE_KEY = "_epd_stage"

_histogram = None
_histogram_failed = False


def enabled() -> bool:
    return bool(envs.SGLANG_EPD_STAGE_METRICS.get())


def new_record() -> Optional[Dict[str, Any]]:
    """A fresh stage record, or None when stage metrics are off."""
    return {} if enabled() else None


def request_record(request: dict) -> Optional[Dict[str, Any]]:
    """The stage record carried by an encode request dict, created on demand."""
    if not enabled() or not isinstance(request, dict):
        return None
    record = request.get(STAGE_KEY)
    if not isinstance(record, dict):
        record = {}
        request[STAGE_KEY] = record
    return record


def _get_histogram():
    global _histogram, _histogram_failed
    if _histogram is None and not _histogram_failed:
        try:
            from prometheus_client import Histogram

            _histogram = Histogram(
                name="sglang:epd_stage_seconds",
                documentation="EPD per-stage latency (SGLANG_EPD_STAGE_METRICS=1).",
                labelnames=["side", "stage", "modality"],
                buckets=(
                    0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25,
                    0.5, 1.0, 2.5, 5.0, 10.0, 30.0,
                ),
            )
        except Exception:
            _histogram_failed = True
            logger.debug("EPD stage histogram unavailable", exc_info=True)
    return _histogram


def observe(side: str, record: Dict[str, Any], modality: str = "") -> None:
    """Observe every top-level ``*_ms`` field of ``record`` in the histogram."""
    histogram = _get_histogram()
    if histogram is None:
        return
    for key, value in record.items():
        if key.endswith("_ms") and isinstance(value, (int, float)) and value >= 0:
            histogram.labels(side=side, stage=key[:-3], modality=modality).observe(
                value / 1000.0
            )


def emit(
    side: str,
    record: Dict[str, Any],
    modality: str = "",
    *,
    observe_fields: bool = True,
) -> None:
    """Log one record; by default also observe its ``*_ms`` fields."""
    if not record:
        return
    if observe_fields:
        observe(side, record, modality)
    try:
        line = json.dumps({"side": side, **record}, default=str, separators=(",", ":"))
    except Exception:
        line = str(record)
    logger.info("EPD_STAGE %s", line)


def ms(seconds: float) -> float:
    return round(seconds * 1000.0, 3)
