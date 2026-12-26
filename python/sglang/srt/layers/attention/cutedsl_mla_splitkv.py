"""Opt-in CuTeDSL MLA splits. Use FlashInfer's native split argument when
available and isolate the planner override on older, pinned releases.
"""

import functools
import inspect
from importlib import import_module
from importlib.metadata import version
from types import FunctionType

# These releases have the same monolithic wrapper, planner ABI and workspace
# layout; 0.7.1 only adds an ``lse_scale`` argument whose default keeps the
# natural-log LSE, and 0.7.2 sizes its reducer from the planned split count
# (capped at 48, above this planner's 32). Keep an explicit allowlist because
# this adapter uses a private API.
_PRIVATE_PLANNER_VERSIONS = ("0.6.17", "0.6.18", "0.7.1", "0.7.2")
SUPPORTED_FLASHINFER_VERSIONS = (*_PRIVATE_PLANNER_VERSIONS, "0.7.7")


def _nonempty_splits(num_splits: int, max_seq_len: int) -> int:
    if max_seq_len <= 0:
        raise ValueError("CuTeDSL MLA max_seq_len must be positive")
    k_tiles = (max_seq_len + 127) // 128
    tiles_per_split = (k_tiles + num_splits - 1) // num_splits
    return (k_tiles + tiles_per_split - 1) // tiles_per_split


@functools.lru_cache(maxsize=1024, typed=True)
def plan_cutedsl_mla_splits(
    batch_size: int,
    q_len: int,
    num_heads: int,
    kv_lora_rank: int,
    num_splits: int,
    max_seq_len: int | None = None,
) -> tuple[int, int]:
    """Return effective splits and FP32 partial-output/LSE workspace bytes.

    These are the M128/K128 layout and nonempty-partition rules from the pinned
    monolithic wrapper. Planning uses host shape bounds, never GPU seq_lens.
    Omitting max_seq_len reserves capacity for the requested split count.
    """
    if type(num_splits) is not int or not 1 <= num_splits <= 32:
        raise ValueError("CuTeDSL MLA num_splits must be an integer in [1, 32]")
    if min(batch_size, q_len, num_heads, kv_lora_rank) <= 0:
        raise ValueError("CuTeDSL MLA batch and query/KV dimensions must be positive")
    if max_seq_len is not None:
        num_splits = _nonempty_splits(num_splits, max_seq_len)

    q_tiles = (q_len * num_heads + 127) // 128
    workspace_bytes = (
        0
        if num_splits == 1
        else batch_size * 128 * q_tiles * num_splits * (kv_lora_rank + 1) * 4
    )
    return num_splits, workspace_bytes


def create_cutedsl_mla_decode_with_splits(num_splits: int):
    """Build an isolated wrapper once, before warmup/CUDA graph capture."""
    plan_cutedsl_mla_splits(1, 1, 1, 512, num_splits)
    installed = version("flashinfer-python")
    if installed not in SUPPORTED_FLASHINFER_VERSIONS:
        raise RuntimeError(
            "SGLANG_CUTEDSL_MLA_NUM_KV_SPLITS requires flashinfer-python "
            f"in {SUPPORTED_FLASHINFER_VERSIONS} "
            f"(found {installed}); unset the override for the upstream path"
        )
    module = import_module("flashinfer.cute_dsl.attention.monolithic.mla_decode")
    source = module.cute_dsl_mla_decode
    if installed == "0.7.7":
        # Native num_kv_splits is an exact launch budget. Keep the short-K
        # reduction used to size the caller's workspace, without reading GPU lengths.
        parameters = inspect.signature(source).parameters
        if "num_kv_splits" not in parameters or "max_seq_len" not in parameters:
            raise RuntimeError("Unsupported FlashInfer CuTeDSL MLA split ABI")
        max_len_index = tuple(parameters).index("max_seq_len")

        @functools.wraps(source)
        def decode_with_splits(*args, **kwargs):
            max_len = (
                args[max_len_index]
                if len(args) > max_len_index
                else kwargs["max_seq_len"]
            )
            return source(
                *args, **kwargs, num_kv_splits=_nonempty_splits(num_splits, max_len)
            )

        return decode_with_splits

    planner_name = "_get_split_kv_and_workspace_size"
    if (
        not isinstance(source, FunctionType)
        or planner_name not in source.__code__.co_names
        or planner_name not in source.__globals__
    ):
        raise RuntimeError("Unsupported FlashInfer CuTeDSL MLA wrapper/planner ABI")

    def plan(
        B,
        q_len,
        H,
        kv_lora_rank,
        max_active_blocks,
        max_seq_len=None,
        occupancy_q_tiles=None,
    ):
        # Occupancy is deliberately overridden: mixed lengths need enough
        # partitions to keep the GPU busy after the short requests finish.
        return plan_cutedsl_mla_splits(
            B, q_len, H, kv_lora_rank, num_splits, max_seq_len
        )

    globals_copy = dict(source.__globals__)
    globals_copy[planner_name] = plan
    decode = FunctionType(
        source.__code__,
        globals_copy,
        source.__name__,
        source.__defaults__,
        source.__closure__,
    )
    decode.__kwdefaults__ = (
        None if source.__kwdefaults__ is None else dict(source.__kwdefaults__)
    )
    return decode
