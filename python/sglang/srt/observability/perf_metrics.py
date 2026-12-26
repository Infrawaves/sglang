from __future__ import annotations

import logging
import os
from typing import Any, Dict, Iterable, List, Optional, Tuple

import msgspec

logger = logging.getLogger(__name__)

PRECISION_BUCKETS: Tuple[str, ...] = ("bf16", "fp8", "mxfp4")

COMPONENT_NAMES: Tuple[str, ...] = (
    "vision",
    "kda",
    "dsa_mla",
    "dsa_indexer",
    "dense_mlp",
    "moe_proj",
    "moe_shared",
    "moe_routed",
    "unembed",
    "draft",
    "attn_generic",
)

# Relative tensor-core compute speedups over dense BF16 (used only for the
# hardware-agnostic BF16-equivalent FLOPs summary; per-precision buckets are
# always recorded raw without any hardware peak assumptions).
# Note: MXFP4 routed experts execute as MXFP8xMXFP4 (W4A8) on Blackwell
# (~2x BF16 tensor-core throughput, matching FP8 pipe rate); SM90/SM89 fall
# back to W4A16 (1x BF16). Raw per-precision counters remain exact for
# hardware-specific PromQL weighting.
_EQUIV_BF16_WEIGHTS: Dict[str, float] = {
    "bf16": 1.0,
    "fp8": 0.5,
    "mxfp4": 0.5,
}

# MXFP4 packs 4-bit weights (0.5 B/param) plus one 8-bit E8M0 scale per
# 32-element microscaling block (+1/32 = +0.03125 B/param -> 0.53125 B/param).
_MXFP4_WEIGHT_BYTES_PER_PARAM: float = 0.5 + 1.0 / 32.0
_DEFAULT_DSA_PREFILL_MHA_KV_LEN_THRESHOLD: int = 2048
_INDEXER_TP_SPLIT_MIN_ROWS: int = 1024

_SUPPORTED_QUANT_KEYWORDS = (
    "mxfp4",
    "fp8",
    "w4afp8",
    "modelopt_fp8",
    "modelopt_fp4",
    "modelopt_mixed",
    "modelslim",
    "compressed-tensors",
    "quark_mxfp4",
    "w8a8_fp8",
    "w8a8_int8",
    "awq",
    "gptq",
    "fp4",
)

_KIMI_K3_ARCHS = (
    "KimiK3ForConditionalGeneration",
    "KimiK31ForConditionalGeneration",
    "KimiK3LinearForCausalLM",
    "KimiLinearForCausalLM",
)


class ComponentPerf(msgspec.Struct):
    flops_bf16: float = 0.0
    flops_fp8: float = 0.0
    flops_mxfp4: float = 0.0
    read_bytes: float = 0.0
    write_bytes: float = 0.0

    @property
    def total_flops(self) -> float:
        return self.flops_bf16 + self.flops_fp8 + self.flops_mxfp4

    def add(self, other: ComponentPerf) -> None:
        self.flops_bf16 += other.flops_bf16
        self.flops_fp8 += other.flops_fp8
        self.flops_mxfp4 += other.flops_mxfp4
        self.read_bytes += other.read_bytes
        self.write_bytes += other.write_bytes

    def scaled(self, factor: float) -> ComponentPerf:
        return ComponentPerf(
            flops_bf16=self.flops_bf16 * factor,
            flops_fp8=self.flops_fp8 * factor,
            flops_mxfp4=self.flops_mxfp4 * factor,
            read_bytes=self.read_bytes * factor,
            write_bytes=self.write_bytes * factor,
        )


class PerfEstimate(msgspec.Struct):
    """Per-GPU theoretical compute and memory traffic estimate for one batch."""

    flops_bf16: float = 0.0
    flops_fp8: float = 0.0
    flops_mxfp4: float = 0.0
    read_bytes: float = 0.0
    write_bytes: float = 0.0
    # Scheduled (pre-rejection) total FLOPs for speculative verification steps.
    scheduled_flops_total: float = 0.0
    components: Optional[Dict[str, ComponentPerf]] = None

    @property
    def total_flops(self) -> float:
        return self.flops_bf16 + self.flops_fp8 + self.flops_mxfp4

    @property
    def equiv_bf16_flops(self) -> float:
        return (
            self.flops_bf16 * _EQUIV_BF16_WEIGHTS["bf16"]
            + self.flops_fp8 * _EQUIV_BF16_WEIGHTS["fp8"]
            + self.flops_mxfp4 * _EQUIV_BF16_WEIGHTS["mxfp4"]
        )

    def add_component(
        self,
        name: str,
        *,
        flops_bf16: float = 0.0,
        flops_fp8: float = 0.0,
        flops_mxfp4: float = 0.0,
        read_bytes: float = 0.0,
        write_bytes: float = 0.0,
    ) -> None:
        self.flops_bf16 += flops_bf16
        self.flops_fp8 += flops_fp8
        self.flops_mxfp4 += flops_mxfp4
        self.read_bytes += read_bytes
        self.write_bytes += write_bytes
        if self.components is not None:
            comp = self.components.get(name)
            if comp is None:
                comp = ComponentPerf()
                self.components[name] = comp
            comp.flops_bf16 += flops_bf16
            comp.flops_fp8 += flops_fp8
            comp.flops_mxfp4 += flops_mxfp4
            comp.read_bytes += read_bytes
            comp.write_bytes += write_bytes

    def accumulate_from(self, other: PerfEstimate) -> None:
        self.flops_bf16 += other.flops_bf16
        self.flops_fp8 += other.flops_fp8
        self.flops_mxfp4 += other.flops_mxfp4
        self.read_bytes += other.read_bytes
        self.write_bytes += other.write_bytes
        self.scheduled_flops_total += other.scheduled_flops_total
        if self.components is not None and other.components is not None:
            for name, comp in other.components.items():
                dst = self.components.get(name)
                if dst is None:
                    dst = ComponentPerf()
                    self.components[name] = dst
                dst.add(comp)


class ParallelTopology(msgspec.Struct, frozen=True):
    tp_size: int = 1
    pp_size: int = 1
    pp_rank: int = 0
    attn_tp_size: int = 1
    attn_dp_size: int = 1
    attn_cp_size: int = 1
    attn_dcp_size: int = 1
    moe_ep_size: int = 1
    moe_tp_size: int = 1
    moe_dp_size: int = 1
    kda_head_tp_size: int = 1
    shared_experts_tp_size: int = 1
    dense_mlp_tp_size: int = 1
    dcp_replicate_q_proj: bool = False
    enable_dp_lm_head: bool = False
    enable_cp_decode_attn_tp: bool = False
    moe_dense_tp_size: Optional[int] = None
    uses_ep_a2a: Optional[bool] = None

    @property
    def effective_uses_ep_a2a(self) -> bool:
        if self.uses_ep_a2a is not None:
            return self.uses_ep_a2a
        return self.moe_ep_size > 1

    @property
    def effective_shared_experts_tp_size(self) -> int:
        if not self.effective_uses_ep_a2a:
            return max(1, self.tp_size)
        return max(1, self.shared_experts_tp_size)

    @property
    def effective_dense_mlp_tp_size(self) -> int:
        if self.moe_dense_tp_size is not None and self.moe_dense_tp_size > 0:
            return self.moe_dense_tp_size
        return max(1, self.dense_mlp_tp_size)

    @property
    def lm_head_tp_size(self) -> int:
        return max(1, self.attn_tp_size if self.enable_dp_lm_head else self.tp_size)

    @classmethod
    def from_runtime(cls) -> ParallelTopology:
        from sglang.srt.runtime_context import get_parallel, linear_attn_tp_size

        p = get_parallel()
        tp_size = max(1, int(p.tp_size))
        pp_size = max(1, int(p.pp_size))
        pp_rank = max(0, int(p.pp_rank))
        attn_tp_size = max(1, int(p.attn_tp_size))
        attn_dp_size = max(1, int(p.attn_dp_size))
        attn_cp_size = max(1, int(p.attn_cp_size))
        attn_dcp_size = max(1, int(p.attn_dcp_size))
        moe_ep_size = max(1, int(p.moe_ep_size))
        moe_tp_size = max(1, int(p.moe_tp_size))
        moe_dp_size = max(1, int(p.moe_dp_size))
        dcp_replicate_q_proj = bool(p.dcp_replicate_q_proj)
        enable_dp_lm_head = bool(p.enable_dp_lm_head)
        enable_cp_decode_attn_tp = bool(p.enable_cp_decode_attn_tp)

        try:
            from sglang.srt.layers.moe import get_moe_a2a_backend

            a2a = get_moe_a2a_backend()
            uses_ep_a2a = bool(
                a2a.is_megamoe()
                or a2a.is_flashinfer_megamoe()
                or a2a.is_deepep()
                or a2a.is_mooncake()
                or a2a.is_ascend_fuseep()
                or a2a.is_mori()
            )
        except Exception:
            uses_ep_a2a = moe_ep_size > 1

        try:
            kda_head_tp = max(1, int(linear_attn_tp_size()))
        except Exception:
            kda_head_tp = (
                tp_size if (attn_cp_size > 1 and attn_dp_size == 1) else attn_tp_size
            )

        req_shared_tp = p.shared_experts_tp_size
        if not uses_ep_a2a:
            shared_tp = tp_size
        elif req_shared_tp is not None:
            shared_tp = max(1, int(req_shared_tp))
        elif p.enable_shared_experts_attn_tp:
            shared_tp = attn_tp_size
        else:
            shared_tp = 1

        req_moe_dense_tp = p.moe_dense_tp_size
        moe_dense_tp = (
            max(1, int(req_moe_dense_tp)) if req_moe_dense_tp is not None else None
        )
        if moe_dense_tp is not None:
            dense_tp = moe_dense_tp
        elif p.enable_dense_mlp_attn_tp and attn_dp_size > 1:
            dense_tp = attn_tp_size
        else:
            dense_tp = tp_size

        return cls(
            tp_size=tp_size,
            pp_size=pp_size,
            pp_rank=pp_rank,
            attn_tp_size=attn_tp_size,
            attn_dp_size=attn_dp_size,
            attn_cp_size=attn_cp_size,
            attn_dcp_size=attn_dcp_size,
            moe_ep_size=moe_ep_size,
            moe_tp_size=moe_tp_size,
            moe_dp_size=moe_dp_size,
            kda_head_tp_size=kda_head_tp,
            shared_experts_tp_size=shared_tp,
            dense_mlp_tp_size=dense_tp,
            dcp_replicate_q_proj=dcp_replicate_q_proj,
            enable_dp_lm_head=enable_dp_lm_head,
            enable_cp_decode_attn_tp=enable_cp_decode_attn_tp,
            moe_dense_tp_size=moe_dense_tp,
            uses_ep_a2a=uses_ep_a2a,
        )


def _dtype_itemsize(dtype_val: Any, default: int = 2) -> int:
    if dtype_val is None:
        return default
    itemsize = getattr(dtype_val, "itemsize", None)
    if isinstance(itemsize, int) and itemsize > 0:
        return itemsize
    s = str(dtype_val).lower()
    if "fp4" in s or "int4" in s or "4" in s and ("w4" in s or "mxfp4" in s):
        return 1
    if "fp8" in s or "float8" in s or "int8" in s or "uint8" in s:
        return 1
    if "float32" in s or "fp32" in s:
        return 4
    if "bfloat16" in s or "float16" in s or "bf16" in s or "fp16" in s:
        return 2
    return default


def _resolve_kv_cache_bytes(model_config: Any, default_act_bytes: int = 2) -> float:
    kv_dtype = getattr(model_config, "kv_cache_dtype", None)
    if kv_dtype is None or str(kv_dtype).lower() == "auto":
        return float(default_act_bytes)
    s = str(kv_dtype).lower()
    if "fp8" in s or "float8" in s or "int8" in s:
        return 1.0
    if "fp4" in s:
        return 0.5
    return float(_dtype_itemsize(kv_dtype, default=default_act_bytes))


def _resolve_quant_info(model_config: Any) -> Tuple[bool, str, float, bool]:
    """Inspect model quantization config.

    Returns: (is_supported, expert_precision, expert_weight_bytes, dense_is_fp8)
    """
    quantization = getattr(model_config, "quantization", None)
    hf_quant_cfg = getattr(model_config, "hf_quant_config", None) or {}
    if not hf_quant_cfg:
        # Multimodal configs (e.g. Kimi-K3.1-Pro) place quantization_config under text_config.
        tc = getattr(model_config, "hf_text_config", None)
        tc_qcfg = getattr(tc, "quantization_config", None) if tc is not None else None
        if isinstance(tc_qcfg, dict):
            hf_quant_cfg = tc_qcfg
        elif tc_qcfg is not None and hasattr(tc_qcfg, "to_dict"):
            hf_quant_cfg = tc_qcfg.to_dict()
    quant_config = getattr(model_config, "quant_config", None)
    is_fp4_experts = bool(getattr(model_config, "is_fp4_experts", False))

    if (
        quantization is None
        and not hf_quant_cfg
        and quant_config is None
        and not is_fp4_experts
    ):
        return True, "bf16", 2.0, False

    tokens: List[str] = []
    if quantization:
        tokens.append(str(quantization).lower())
    if isinstance(hf_quant_cfg, dict):
        for key in (
            "quant_method",
            "quant_algo",
            "moe_quant_algo",
            "routed_experts_quant_method",
            "quant_format",
            "format",
            "store_dtype",
        ):
            val = hf_quant_cfg.get(key)
            if val:
                tokens.append(str(val).lower())
        # Also inspect compressed-tensors config_groups[*].format if present
        cfg_groups = hf_quant_cfg.get("config_groups")
        if isinstance(cfg_groups, dict):
            for grp in cfg_groups.values():
                if isinstance(grp, dict) and grp.get("format"):
                    tokens.append(str(grp["format"]).lower())
    q_fmt = getattr(quant_config, "quant_format", None)
    if q_fmt:
        tokens.append(str(q_fmt).lower())

    joined = " ".join(tokens)
    if (
        tokens
        and not any(kw in joined for kw in _SUPPORTED_QUANT_KEYWORDS)
        and not is_fp4_experts
    ):
        return False, "bf16", 2.0, False

    if is_fp4_experts or "mxfp4" in joined or "fp4" in joined:
        # K3.1 / DeepSeek-V4 style: dense attention & latent projs stay BF16;
        # routed MoE experts are MXFP4 (0.5 B payload + 1/32 B E8M0 block-32 scale).
        return True, "mxfp4", _MXFP4_WEIGHT_BYTES_PER_PARAM, False

    if "w4a" in joined or "awq" in joined or "gptq" in joined:
        return True, "mxfp4", 0.5, False

    if "fp8" in joined:
        return True, "fp8", 1.0, True

    return True, "bf16", 2.0, False


def _is_kda_layer(tc: Any, layer_idx: int) -> bool:
    fn = getattr(tc, "is_kda_layer", None)
    if callable(fn):
        return bool(fn(layer_idx))
    lac = getattr(tc, "linear_attn_config", None)
    if isinstance(lac, dict):
        kda_layers = lac.get("kda_layers") or []
        return (layer_idx + 1) in kda_layers
    return False


def _is_dsa_layer(tc: Any, layer_idx: int) -> bool:
    fn = getattr(tc, "is_dsa_layer", None)
    if callable(fn):
        return bool(fn(layer_idx))
    dsa_cfg = getattr(tc, "dsa_config", None)
    if isinstance(dsa_cfg, dict):
        dsa_layers = dsa_cfg.get("dsa_layers") or []
        return (layer_idx + 1) in dsa_layers
    return False


def _resolve_mamba_ssm_dtype_bytes(
    tc: Any, explicit_dtype: Optional[str] = None
) -> Tuple[str, float]:
    """Resolve Mamba / KDA SSM state dtype and element byte size.

    Precedence:
    1. Explicit override (tests / callers)
    2. Runtime resolved ``get_exec().mamba.mamba_ssm_dtype``
    3. Model config ``mamba_ssm_dtype`` or ``linear_attn_config['ssm_dtype']``
    4. Default ``float32`` (4 bytes)
    """
    dtype_val: Any = explicit_dtype
    if dtype_val is None:
        try:
            from sglang.srt.runtime_context import get_exec

            dtype_val = get_exec().mamba.mamba_ssm_dtype
        except Exception:
            dtype_val = None
    if dtype_val is None:
        dtype_val = getattr(tc, "mamba_ssm_dtype", None)
    if dtype_val is None:
        lac = getattr(tc, "linear_attn_config", None)
        if isinstance(lac, dict):
            dtype_val = lac.get("ssm_dtype")
    if dtype_val is None:
        return "float32", 4.0
    dtype_str = str(dtype_val).lower()
    if "bfloat16" in dtype_str or "bf16" in dtype_str:
        return "bfloat16", 2.0
    if "float16" in dtype_str or "fp16" in dtype_str:
        return "float16", 2.0
    if "float32" in dtype_str or "fp32" in dtype_str:
        return "float32", 4.0
    return dtype_str, float(_dtype_itemsize(dtype_val, default=4))


def _is_dsa_skip_topk_layer(tc: Any, layer_idx: int) -> bool:
    """Whether a DSA layer reuses a prior layer's topk indices (no indexer weights/FLOPs)."""
    pattern = getattr(tc, "index_topk_pattern", None)
    if pattern is None:
        dsa_cfg = getattr(tc, "dsa_config", None)
        if isinstance(dsa_cfg, dict):
            pattern = dsa_cfg.get("index_topk_pattern")
    if pattern is not None:
        return layer_idx < len(pattern) and pattern[layer_idx] == "S"

    freq = getattr(tc, "index_topk_freq", None)
    offset = getattr(tc, "index_skip_topk_offset", None)
    dsa_cfg = getattr(tc, "dsa_config", None)
    if isinstance(dsa_cfg, dict):
        if freq is None:
            freq = dsa_cfg.get("index_topk_freq")
        if offset is None:
            offset = dsa_cfg.get("index_skip_topk_offset")
    if freq is None or int(freq) <= 1:
        return False
    freq_int = int(freq)
    if offset is not None and int(offset) > 0:
        return max(layer_idx - int(offset) + 1, 0) % freq_int != 0
    return max(layer_idx - 1, 0) % freq_int != 0


def _is_moe_layer(tc: Any, layer_idx: int) -> bool:
    num_experts = getattr(tc, "num_experts", None) or getattr(
        tc, "n_routed_experts", None
    )
    if not num_experts:
        return False
    first_dense = int(getattr(tc, "first_k_dense_replace", 0) or 0)
    freq = max(1, int(getattr(tc, "moe_layer_freq", 1) or 1))
    return layer_idx >= first_dense and (layer_idx % freq == 0)


def _causal_pairs_range(prefix_lens: Iterable[int], extend_lens: Iterable[int]) -> int:
    total = 0
    for prefix_len, extend_len in zip(prefix_lens, extend_lens):
        if extend_len > 0:
            total += extend_len * prefix_len + extend_len * (extend_len + 1) // 2
    return total


def _sparse_causal_pairs_range(
    prefix_lens: Iterable[int], extend_lens: Iterable[int], topk: int
) -> int:
    """Exact sum over t in [prefix+1, prefix+extend] of min(t, topk)."""
    if topk <= 0:
        return 0
    total = 0
    for p, e in zip(prefix_lens, extend_lens):
        if e <= 0:
            continue
        end = p + e
        if end <= topk:
            total += e * p + e * (e + 1) // 2
        elif p >= topk:
            total += e * topk
        else:
            e1 = topk - p
            e2 = e - e1
            total += e1 * p + e1 * (e1 + 1) // 2 + e2 * topk
    return total


def _expected_distinct_experts(num_local_experts: int, num_pairs: float) -> float:
    """Expected distinct experts hit among ``num_local_experts`` for ``num_pairs`` draws."""
    if num_local_experts <= 0 or num_pairs <= 0:
        return 0.0
    if num_local_experts == 1:
        return 1.0
    # Avoid underflow for huge num_pairs
    if num_pairs > num_local_experts * 20.0:
        return float(num_local_experts)
    p_miss = (1.0 - 1.0 / float(num_local_experts)) ** float(num_pairs)
    return float(num_local_experts) * (1.0 - p_miss)


def _cfg_get(obj: Any, *names: str, default: Any = None) -> Any:
    if obj is None:
        return default
    is_dict = isinstance(obj, dict)
    for name in names:
        val = obj.get(name) if is_dict else getattr(obj, name, None)
        if val is not None:
            return val
    return default


def _extract_grid_thw_rows(item: Any) -> List[Tuple[int, int, int]]:
    """Extract CPU ``(t, h, w)`` vision grids from a ``MultimodalDataItem`` without GPU sync."""
    msd = getattr(item, "model_specific_data", None)
    grid = None
    if isinstance(msd, dict):
        for key in ("image_grid_thw", "grid_thws", "image_grid_hws"):
            if msd.get(key) is not None:
                grid = msd[key]
                break
    if grid is None:
        for key in ("image_grid_thw", "grid_thws", "image_grid_hws"):
            val = getattr(item, key, None)
            if val is not None:
                grid = val
                break
    if grid is None or getattr(grid, "is_cuda", False):
        return []
    raw = grid.tolist() if hasattr(grid, "tolist") else grid
    if not raw:
        return []
    if isinstance(raw[0], (int, float)):
        raw = [raw]
    rows: List[Tuple[int, int, int]] = []
    for row in raw:
        if len(row) == 3:
            t, h, w = int(row[0]), int(row[1]), int(row[2])
        elif len(row) == 2:
            t, h, w = 1, int(row[0]), int(row[1])
        else:
            continue
        if t > 0 and h > 0 and w > 0:
            rows.append((t, h, w))
    return rows


def _probe_dsa_mha_device_support() -> bool:
    """Whether the local GPU supports DSA prefill MHA one-shot (SM90, SM100, gfx95x)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return True
        if getattr(torch.version, "hip", None):
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            arch = str(getattr(props, "gcnArchName", "") or "").lower()
            return "gfx95" in arch
        major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
        sm = major * 10 + minor
        return sm == 90 or (100 <= sm < 110)
    except Exception:
        return True


def _resolve_dsa_mha_kv_threshold(explicit: Optional[int] = None) -> int:
    if explicit is not None:
        return int(explicit)
    try:
        from sglang.srt.environ import envs

        return int(envs.SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD.get())
    except Exception:
        return _DEFAULT_DSA_PREFILL_MHA_KV_LEN_THRESHOLD


class ModelPerfEstimator:
    """Componentized, multi-precision per-GPU FLOPs and memory traffic estimator."""

    def __init__(
        self,
        model_config: Any,
        topology: Optional[ParallelTopology] = None,
        *,
        layer_range: Optional[Tuple[int, int]] = None,
        track_components: bool = False,
        draft_model_config: Any = None,
        spec_num_steps: int = 0,
        mamba_ssm_dtype: Optional[str] = None,
        dsa_prefill_device_supports_mha: Optional[bool] = None,
        dsa_prefill_mha_kv_threshold: Optional[int] = None,
    ) -> None:
        self.model_config = model_config
        self.topology = topology or ParallelTopology.from_runtime()
        self.track_components = track_components
        self.supported = True
        self.unsupported_reason: Optional[str] = None

        hf_cfg = getattr(model_config, "hf_config", None)
        tc = getattr(model_config, "hf_text_config", None) or hf_cfg
        if tc is None:
            self._disable("missing hf_text_config on model_config")
            return

        archs = list(getattr(hf_cfg, "architectures", None) or [])
        arch_name = archs[0] if archs else ""

        quant_ok, expert_prec, expert_w_bytes, dense_is_fp8 = _resolve_quant_info(
            model_config
        )
        if not quant_ok:
            self._disable(
                f"unsupported quantization config (quantization={getattr(model_config, 'quantization', None)!r})"
            )
            return

        self.expert_precision = expert_prec
        self.expert_weight_bytes = expert_w_bytes
        self.dense_precision = "fp8" if dense_is_fp8 else "bf16"
        self.dense_weight_bytes = (
            1.0
            if dense_is_fp8
            else float(_dtype_itemsize(getattr(model_config, "dtype", None), default=2))
        )
        self.act_bytes = float(
            _dtype_itemsize(getattr(model_config, "dtype", None), default=2)
        )
        self.kv_cache_bytes = _resolve_kv_cache_bytes(
            model_config, default_act_bytes=int(self.act_bytes)
        )
        self.mamba_ssm_dtype, self.mamba_ssm_bytes = _resolve_mamba_ssm_dtype_bytes(
            tc, explicit_dtype=mamba_ssm_dtype
        )

        self.hidden_size = float(getattr(tc, "hidden_size", 0) or 0)
        self.vocab_size = float(getattr(tc, "vocab_size", 0) or 0)
        self.num_hidden_layers = int(getattr(tc, "num_hidden_layers", 0) or 0)

        self.is_encoder_only = bool(getattr(hf_cfg, "encoder_only", False))
        if not self.is_encoder_only:
            try:
                from sglang.srt.runtime_context import get_disagg

                self.is_encoder_only = bool(
                    getattr(get_disagg(), "encoder_only", False)
                )
            except Exception:
                pass

        if not self.is_encoder_only and (
            self.hidden_size <= 0 or self.num_hidden_layers <= 0
        ):
            self._disable(
                f"invalid model dimensions (hidden_size={self.hidden_size}, layers={self.num_hidden_layers})"
            )
            return

        if self.is_encoder_only:
            self.start_layer, self.end_layer = 0, 0
        elif layer_range is not None:
            self.start_layer, self.end_layer = layer_range
        else:
            self.start_layer, self.end_layer = self._infer_pp_layer_range(
                self.num_hidden_layers, self.topology.pp_size, self.topology.pp_rank
            )

        self.is_kimi_k3_family = arch_name in _KIMI_K3_ARCHS or bool(
            getattr(tc, "linear_attn_config", None)
        )
        self.dsa_prefill_device_supports_mha = (
            bool(dsa_prefill_device_supports_mha)
            if dsa_prefill_device_supports_mha is not None
            else _probe_dsa_mha_device_support()
        )
        self.dsa_prefill_mha_kv_threshold = _resolve_dsa_mha_kv_threshold(
            dsa_prefill_mha_kv_threshold
        )

        self._init_static_coefficients(tc)
        self._init_vision_coefficients(hf_cfg, tc)
        if self.is_encoder_only and not self.vision_enabled:
            self._disable("encoder_only model missing valid vision_config")
            return

        # K3.1 shards DSA index-K by token across attn_dcp_size during decode/verify
        # (see kimi_k3.py:set_dsa_shards_index_k and dsa_indexer.py:_index_k_dcp).
        shards_idx_k = False
        if self.dsa_index_topk is not None and self.topology.attn_dcp_size > 1:
            try:
                from sglang.srt.layers.dcp.layout import dsa_shards_index_k

                shards_idx_k = bool(dsa_shards_index_k())
            except Exception:
                shards_idx_k = False
            if not shards_idx_k and self.is_kimi_k3_family:
                shards_idx_k = True
        self.dsa_shards_index_k = shards_idx_k

        # Optional speculative draft model (e.g. DFlash / MTP / EAGLE)
        self._draft_estimator: Optional[ModelPerfEstimator] = None
        self._spec_verify_tokens_per_req = max(1, int(spec_num_steps or 1))
        if draft_model_config is not None and self._spec_verify_tokens_per_req > 1:
            draft_est = ModelPerfEstimator(
                draft_model_config,
                topology=self.topology,
                track_components=False,
                mamba_ssm_dtype=self.mamba_ssm_dtype,
                dsa_prefill_device_supports_mha=self.dsa_prefill_device_supports_mha,
                dsa_prefill_mha_kv_threshold=self.dsa_prefill_mha_kv_threshold,
            )
            if draft_est.supported:
                self._draft_estimator = draft_est

    def _disable(self, reason: str) -> None:
        self.supported = False
        self.unsupported_reason = reason
        logger.warning(
            "Disabling MFU performance estimation: %s. "
            "sglang:estimated_flops_per_gpu_total will not be emitted to avoid partial estimates.",
            reason,
        )

    @staticmethod
    def _infer_pp_layer_range(
        num_layers: int, pp_size: int, pp_rank: int
    ) -> Tuple[int, int]:
        if pp_size <= 1:
            return 0, num_layers
        try:
            from sglang.srt.distributed.utils import get_pp_indices

            return get_pp_indices(num_layers, pp_rank, pp_size)
        except Exception:
            pass
        partition_list_str = os.getenv("SGLANG_PP_LAYER_PARTITION", None)
        if partition_list_str is not None:
            try:
                partitions = [int(layer) for layer in partition_list_str.split(",")]
                if len(partitions) == pp_size and sum(partitions) == num_layers:
                    start = sum(partitions[:pp_rank])
                    return start, start + partitions[pp_rank]
            except ValueError:
                pass
        base = num_layers // pp_size
        rem = num_layers % pp_size
        if pp_rank >= pp_size - rem:
            partitions_without_extra = pp_size - rem
            start = pp_rank * (base + 1) - partitions_without_extra
            end = start + (base + 1)
        else:
            start = pp_rank * base
            end = start + base
        return start, end

    def _init_static_coefficients(self, tc: Any) -> None:
        topo = self.topology
        H = self.hidden_size
        V = self.vocab_size
        w_dense_b = self.dense_weight_bytes
        act_b = self.act_bytes

        # Pre-aggregated static per-GPU coefficients across [start_layer, end_layer)
        self.kda_linear_flops_per_tok = 0.0
        self.kda_recur_flops_per_tok = 0.0
        self.kda_weight_bytes = 0.0
        self.kda_state_rw_bytes_per_seq = 0.0
        self.kda_act_read_bytes_per_tok = 0.0
        self.kda_act_write_bytes_per_tok = 0.0

        self.dsa_mla_replicated_proj_flops_per_tok = 0.0
        self.dsa_mla_head_q_b_flops_per_tok = 0.0
        self.dsa_mla_head_other_proj_flops_per_tok = 0.0
        self.dsa_mla_decode_w_kc_flops_per_tok = 0.0
        self.dsa_mla_decode_w_uv_flops_per_tok = 0.0
        self.dsa_mla_q_b_w_kc_weight_bytes = 0.0
        self.dsa_idx_proj_flops_per_tok = 0.0
        self.dsa_idx_k_proj_flops_per_tok = 0.0
        self.dsa_idx_qw_proj_flops_per_tok = 0.0
        self.dsa_idx_weight_bytes = 0.0
        self.dsa_idx_k_weight_bytes = 0.0
        self.dsa_idx_qw_weight_bytes = 0.0
        self.dsa_idx_k_bytes_per_tok_all_layers = 0.0
        self.dsa_idx_layers_count = 0
        self.dsa_weight_bytes = 0.0
        self.dsa_act_read_bytes_per_tok = 0.0
        self.dsa_act_write_bytes_per_tok = 0.0
        self.dsa_layers_count = 0
        self.dsa_local_q_heads = 0.0
        self.dsa_kv_lora_rank = 0.0
        self.dsa_qk_nope_dim = 0.0
        self.dsa_qk_rope_dim = 0.0
        self.dsa_v_head_dim = 0.0
        self.dsa_index_topk: Optional[int] = None
        self.dsa_index_n_heads = 0.0
        self.dsa_index_head_dim = 0.0
        self.dsa_kv_bytes_per_tok_all_layers = 0.0

        self.generic_attn_proj_flops_per_tok = 0.0
        self.generic_attn_dot_coeff = 0.0
        self.generic_attn_weight_bytes = 0.0
        self.generic_kv_bytes_per_tok = 0.0
        self.generic_attn_act_read_per_tok = 0.0
        self.generic_attn_act_write_per_tok = 0.0

        self.dense_mlp_flops_per_tok = 0.0
        self.dense_mlp_weight_bytes = 0.0
        self.dense_mlp_act_bytes_per_tok = 0.0

        self.moe_proj_flops_per_moe_tok = 0.0
        self.moe_proj_weight_bytes = 0.0
        self.moe_shared_flops_per_moe_tok = 0.0
        self.moe_shared_weight_bytes = 0.0
        self.moe_routed_flops_per_moe_tok = 0.0
        self.moe_single_expert_weight_bytes = 0.0
        self.moe_layers_count = 0
        self.moe_local_experts = 0
        self.moe_top_k = 0
        self.moe_act_bytes_per_moe_tok = 0.0
        self.moe_row_shard_div = max(1, topo.attn_tp_size * topo.attn_cp_size)
        self.moe_shards_rows = topo.effective_uses_ep_a2a and self.moe_row_shard_div > 1

        for layer_idx in range(self.start_layer, self.end_layer):
            # 1. Attention / Linear Attention branch
            if _is_kda_layer(tc, layer_idx):
                lac = tc.linear_attn_config
                num_heads = float(lac["num_heads"])
                head_dim = float(lac["head_dim"])
                conv_size = float(lac.get("short_conv_kernel_size", 4))
                full_gate = bool(lac.get("use_full_rank_gate", False))
                local_heads = num_heads / float(topo.kda_head_tp_size)
                local_proj = local_heads * head_dim

                if full_gate:
                    # fused_qkvg (H -> 4*local_proj) + f_a (H -> d_h) + b (H -> local_heads)
                    # + f_b (d_h -> local_proj) + o_proj (local_proj -> H)
                    proj_params = (
                        H * (4.0 * local_proj)
                        + H * head_dim
                        + H * local_heads
                        + head_dim * local_proj
                        + local_proj * H
                    )
                else:
                    proj_params = (
                        H * (3.0 * local_proj)
                        + H * local_heads
                        + H * (2.0 * head_dim)
                        + 2.0 * head_dim * local_proj
                        + local_proj * H
                    )

                # ScheduleBatch.extend_lens holds full un-CP-sliced sequence lengths;
                # KDA gathers CP shards and shards heads by kda_head_tp_size, so no cp_scale multiplier.
                self.kda_linear_flops_per_tok += 2.0 * proj_params
                # Short causal conv1d + delta-rule recurrent state update & readout (6 * h * d^2)
                self.kda_recur_flops_per_tok += (
                    6.0 * local_proj * conv_size
                    + 6.0 * local_heads * head_dim * head_dim
                )
                self.kda_weight_bytes += proj_params * w_dense_b
                # SSM recurrent state [local_heads, d_h, d_h] (per mamba_ssm_dtype)
                # + BF16 conv state [3*local_proj, K-1]
                state_bytes = local_heads * head_dim * head_dim * self.mamba_ssm_bytes
                conv_bytes = 3.0 * local_proj * max(0.0, conv_size - 1.0) * act_b
                self.kda_state_rw_bytes_per_seq += state_bytes + conv_bytes
                self.kda_act_read_bytes_per_tok += (
                    H + 4.0 * local_proj + head_dim
                ) * act_b
                self.kda_act_write_bytes_per_tok += (
                    4.0 * local_proj + head_dim + H
                ) * act_b

            elif getattr(tc, "kv_lora_rank", None) is not None:
                # MLA or Gated DSA layer
                num_heads = float(getattr(tc, "num_attention_heads", 0) or 0)
                local_q_heads = num_heads / float(topo.attn_tp_size)
                q_lora = float(getattr(tc, "q_lora_rank", 0) or 0)
                kv_lora = float(getattr(tc, "kv_lora_rank", 0) or 0)
                qk_nope = float(getattr(tc, "qk_nope_head_dim", 0) or 0)
                qk_rope = float(getattr(tc, "qk_rope_head_dim", 0) or 0)
                v_dim = float(getattr(tc, "v_head_dim", 0) or 0)
                use_out_gate = bool(getattr(tc, "mla_use_output_gate", False))

                q_a_params = H * q_lora if q_lora > 0 else 0.0
                q_b_params = (
                    (q_lora * local_q_heads * (qk_nope + qk_rope))
                    if q_lora > 0
                    else (H * local_q_heads * (qk_nope + qk_rope))
                )
                kv_a_params = H * (kv_lora + qk_rope)
                gate_params = H * local_q_heads * v_dim if use_out_gate else 0.0
                o_params = local_q_heads * v_dim * H
                w_kc_params = kv_lora * local_q_heads * qk_nope
                w_uv_params = kv_lora * local_q_heads * v_dim
                kv_b_params = w_kc_params + w_uv_params

                self.dsa_mla_replicated_proj_flops_per_tok += 2.0 * (
                    q_a_params + kv_a_params
                )
                self.dsa_mla_head_q_b_flops_per_tok += 2.0 * q_b_params
                self.dsa_mla_head_other_proj_flops_per_tok += 2.0 * (
                    gate_params + o_params
                )
                self.dsa_mla_decode_w_kc_flops_per_tok += 2.0 * w_kc_params
                self.dsa_mla_decode_w_uv_flops_per_tok += 2.0 * w_uv_params
                self.dsa_mla_q_b_w_kc_weight_bytes += (
                    q_b_params + w_kc_params
                ) * w_dense_b
                self.dsa_weight_bytes += (
                    q_a_params
                    + q_b_params
                    + kv_a_params
                    + gate_params
                    + o_params
                    + kv_b_params
                ) * w_dense_b
                self.dsa_act_read_bytes_per_tok += (
                    H + q_lora + local_q_heads * v_dim
                ) * act_b
                self.dsa_act_write_bytes_per_tok += (
                    q_lora + local_q_heads * (qk_nope + qk_rope + v_dim) + H
                ) * act_b

                self.dsa_layers_count += 1
                self.dsa_local_q_heads = local_q_heads
                self.dsa_kv_lora_rank = kv_lora
                self.dsa_qk_nope_dim = qk_nope
                self.dsa_qk_rope_dim = qk_rope
                self.dsa_v_head_dim = v_dim

                # KV cache per token:
                # Packed fp8_ds_mla rows store FP8 NoPE + FP32 scale per 128 NoPE + BF16 RoPE
                # (656 B for K3.1: 512 + 4*4 + 2*64; see dsa_quant_k_cache.py:6-8).
                is_dsa = _is_dsa_layer(tc, layer_idx)
                if is_dsa:
                    layer_kv_bytes = (
                        kv_lora + 4.0 * float(int(kv_lora) // 128) + 2.0 * qk_rope
                    )
                else:
                    layer_kv_bytes = (kv_lora + qk_rope) * self.kv_cache_bytes

                if is_dsa:
                    dsa_cfg = getattr(tc, "dsa_config", None) or {}
                    idx_heads = float(
                        getattr(tc, "index_n_heads", None)
                        or dsa_cfg.get("index_num_heads")
                        or dsa_cfg.get("index_n_heads")
                        or 0
                    )
                    idx_dim = float(
                        getattr(tc, "index_head_dim", None)
                        or dsa_cfg.get("index_head_dim")
                        or 0
                    )
                    idx_topk = int(
                        getattr(tc, "index_topk", None)
                        or dsa_cfg.get("index_topk")
                        or 0
                    )
                    self.dsa_index_n_heads = idx_heads
                    self.dsa_index_head_dim = idx_dim
                    self.dsa_index_topk = idx_topk if idx_topk > 0 else None
                    if not _is_dsa_skip_topk_layer(tc, layer_idx):
                        idx_in_dim = q_lora if q_lora > 0 else H
                        idx_k_params = H * idx_dim
                        idx_qw_params = (
                            idx_in_dim * (idx_heads * idx_dim) + H * idx_heads
                        )
                        idx_params = idx_k_params + idx_qw_params
                        # Indexer linear projections (wq_b, wk, weights_proj) follow the
                        # model's dense quant_config (BF16 on K3.1); only MQA scoring is FP8.
                        self.dsa_idx_k_proj_flops_per_tok += 2.0 * idx_k_params
                        self.dsa_idx_qw_proj_flops_per_tok += 2.0 * idx_qw_params
                        self.dsa_idx_proj_flops_per_tok += 2.0 * idx_params
                        self.dsa_idx_layers_count += 1
                        self.dsa_idx_k_weight_bytes += idx_k_params * w_dense_b
                        self.dsa_idx_qw_weight_bytes += idx_qw_params * w_dense_b
                        self.dsa_idx_weight_bytes += idx_params * w_dense_b
                        # Index-K cache packs FP8 keys + 4 B FP32 scale per 128 dims
                        # (132 B for K3.1; see index_key_cache.py:40-47), scanned over
                        # full context (dense_pairs) independently of top-k MLA KV.
                        self.dsa_idx_k_bytes_per_tok_all_layers += (
                            idx_dim + 4.0 * float(int(idx_dim) // 128)
                        )

                self.dsa_kv_bytes_per_tok_all_layers += layer_kv_bytes

            else:
                # Generic MHA / GQA layer
                num_heads = float(getattr(tc, "num_attention_heads", 0) or 0)
                num_kv_heads = float(
                    getattr(tc, "num_key_value_heads", None) or num_heads
                )
                head_dim = float(
                    getattr(tc, "head_dim", None) or (int(H) // max(1, int(num_heads)))
                )
                local_q_heads = num_heads / float(topo.attn_tp_size)
                kv_tp = max(1, topo.attn_tp_size // max(1, topo.attn_dcp_size))
                local_kv_heads = max(1.0, num_kv_heads / float(kv_tp))
                qkv_params = H * head_dim * (local_q_heads + 2.0 * local_kv_heads)
                o_params = H * head_dim * local_q_heads
                self.generic_attn_proj_flops_per_tok += 2.0 * (qkv_params + o_params)
                self.generic_attn_dot_coeff += 4.0 * local_q_heads * head_dim
                self.generic_attn_weight_bytes += (qkv_params + o_params) * w_dense_b
                self.generic_kv_bytes_per_tok += (
                    2.0 * local_kv_heads * head_dim * self.kv_cache_bytes
                )
                self.generic_attn_act_read_per_tok += (
                    H + (local_q_heads + 2.0 * local_kv_heads) * head_dim
                ) * act_b
                self.generic_attn_act_write_per_tok += (
                    (local_q_heads + 2.0 * local_kv_heads) * head_dim + H
                ) * act_b

            # 2. FFN / MoE branch
            if _is_moe_layer(tc, layer_idx):
                num_experts = int(
                    getattr(tc, "n_routed_experts", None)
                    or getattr(tc, "num_experts", 0)
                    or 0
                )
                top_k = int(
                    getattr(tc, "num_experts_per_token", None)
                    or getattr(tc, "num_experts_per_tok", 0)
                    or 0
                )
                moe_inter = float(getattr(tc, "moe_intermediate_size", 0) or 0)
                num_shared = int(getattr(tc, "num_shared_experts", 0) or 0)
                routed_h = float(getattr(tc, "routed_expert_hidden_size", None) or H)
                use_latent = routed_h != H and routed_h > 0

                # Non-EP-A2A gathers rows across DP groups before MoE; EP-A2A keeps
                # rank-local rows (SP-MoE shard or DP-local batch).
                dp_gather_non_a2a = (
                    float(topo.attn_dp_size)
                    if (not topo.effective_uses_ep_a2a and topo.attn_dp_size > 1)
                    else 1.0
                )

                # Router + Latent Down/Up Projections (BF16)
                proj_params = H * float(num_experts) + (
                    2.0 * H * routed_h if use_latent else 0.0
                )
                self.moe_proj_flops_per_moe_tok += 2.0 * proj_params * dp_gather_non_a2a
                self.moe_proj_weight_bytes += proj_params * w_dense_b

                # Shared Experts (BF16, 3 GEMMs)
                # Under EP-A2A: replicated on local t_moe (TP1) or gathered over shared_tp
                # against shared_inter / shared_tp (identical 6*H*shared_inter per t_moe).
                # Under non-EP-A2A: parallel_group="tp" shards shared_inter across full
                # tp_size without SP row sharding (kimi_k3.py:728-750).
                if num_shared > 0 and moe_inter > 0:
                    shared_inter = moe_inter * float(num_shared)
                    shared_tp = topo.effective_shared_experts_tp_size
                    if topo.effective_uses_ep_a2a:
                        self.moe_shared_flops_per_moe_tok += 6.0 * H * shared_inter
                    else:
                        self.moe_shared_flops_per_moe_tok += (
                            6.0
                            * H
                            * (shared_inter / float(shared_tp))
                            * dp_gather_non_a2a
                        )
                    self.moe_shared_weight_bytes += (
                        3.0 * H * (shared_inter / float(shared_tp)) * w_dense_b
                    )

                # Routed Experts (W4A8 / MXFP4 or FP8/BF16, 3 GEMMs)
                local_experts = max(1, num_experts // topo.moe_ep_size)
                local_inter = moe_inter / float(topo.moe_tp_size)
                self.moe_layers_count += 1
                self.moe_local_experts = local_experts
                self.moe_top_k = top_k
                self.moe_routed_flops_per_moe_tok += (
                    6.0 * float(top_k) * routed_h * local_inter
                )
                self.moe_single_expert_weight_bytes = (
                    3.0 * routed_h * local_inter * self.expert_weight_bytes
                )
                self.moe_act_bytes_per_moe_tok += (
                    2.0 * H + 2.0 * routed_h + 3.0 * local_inter * float(top_k)
                ) * act_b
            else:
                inter = float(
                    getattr(tc, "intermediate_size", None)
                    or getattr(tc, "ffn_hidden_size", 0)
                    or 0
                )
                if inter > 0:
                    dense_tp = topo.effective_dense_mlp_tp_size
                    local_inter = inter / float(dense_tp)
                    # When dense MLP shards across multiple DP groups (e.g. full tp_size
                    # under DP > 1), rows are gathered across those DP groups first so
                    # each GPU processes `dense_dp_gather * num_tokens` rows against
                    # `inter / dense_tp` weights.
                    dp_group_span = max(1, topo.attn_tp_size * topo.attn_cp_size)
                    dense_dp_gather = (
                        float(dense_tp) / float(dp_group_span)
                        if (topo.attn_dp_size > 1 and dense_tp > dp_group_span)
                        else 1.0
                    )
                    self.dense_mlp_flops_per_tok += (
                        6.0 * H * local_inter * dense_dp_gather
                    )
                    self.dense_mlp_weight_bytes += 3.0 * H * local_inter * w_dense_b
                    self.dense_mlp_act_bytes_per_tok += (
                        (H + 3.0 * local_inter) * act_b * dense_dp_gather
                    )

        # 3. Unembed (lm_head) on final PP rank (skipped for encoder_only instances)
        if not self.is_encoder_only and topo.pp_rank == topo.pp_size - 1 and V > 0:
            lm_tp = topo.lm_head_tp_size
            local_vocab = V / float(lm_tp)
            # Without enable_dp_lm_head, lm_head gathers across attn_dp_size DP groups
            # and shards vocab across full tp_size; global FLOPs remain conserved.
            lm_dp_gather = (
                float(topo.attn_dp_size)
                if (not topo.enable_dp_lm_head and topo.attn_dp_size > 1)
                else 1.0
            )
            self.lm_head_flops_per_logit_row = 2.0 * H * local_vocab * lm_dp_gather
            self.lm_head_weight_bytes = H * local_vocab * w_dense_b
            self.lm_head_dp_gather = lm_dp_gather
        else:
            self.lm_head_flops_per_logit_row = 0.0
            self.lm_head_weight_bytes = 0.0
            self.lm_head_dp_gather = 1.0

    def _init_vision_coefficients(self, hf_cfg: Any, tc: Any) -> None:
        """Pre-compute static FLOPs/bytes coefficients for MoonViT3d + mm_projector."""
        self.vision_enabled = False
        self.vision_patch_linear_flops_per_patch = 0.0
        self.vision_attn_dot_coeff = 0.0
        self.vision_proj_flops_per_merged_tok = 0.0
        self.vision_weight_bytes = 0.0
        self.vision_act_bytes_per_patch = 0.0
        self.vision_merge_area = 4.0
        self.vision_pool_temporal = True
        self.vision_dp_size = 1.0

        # Vision tower only executes on PP stage 0 and never in EPD language_only mode.
        if self.topology.pp_rank != 0:
            return
        try:
            from sglang.srt.runtime_context import get_disagg

            if bool(getattr(get_disagg(), "language_only", False)):
                return
        except Exception:
            pass

        vc = _cfg_get(hf_cfg, "vision_config")
        if vc is None:
            return

        vt_layers = int(
            _cfg_get(vc, "vt_num_hidden_layers", "num_hidden_layers", default=0) or 0
        )
        vt_h = float(_cfg_get(vc, "vt_hidden_size", "hidden_size", default=0) or 0)
        vt_inter = float(
            _cfg_get(vc, "vt_intermediate_size", "intermediate_size", default=0) or 0
        )
        if vt_layers <= 0 or vt_h <= 0:
            return

        vt_qkv_h = float(_cfg_get(vc, "qkv_hidden_size", default=0) or vt_h)
        patch_size = max(1, int(_cfg_get(vc, "patch_size", default=14) or 14))
        merge_ks = _cfg_get(vc, "merge_kernel_size", default=(2, 2)) or (2, 2)
        merge_area = (
            max(1, int(merge_ks[0]) * int(merge_ks[1]))
            if isinstance(merge_ks, (list, tuple)) and len(merge_ks) >= 2
            else max(1, int(merge_ks) ** 2)
        )
        merge_type = str(_cfg_get(vc, "merge_type", default="sd2_tpool") or "sd2_tpool")
        mm_h = float(_cfg_get(vc, "mm_hidden_size", default=0) or vt_h)
        text_h = float(_cfg_get(vc, "text_hidden_size", default=0) or self.hidden_size)

        # PatchEmbed (Conv2d 3*P^2 -> vt_h) + vt_layers of MoonViTEncoderLayer (wqkv + wo + 2-layer GELU MLP)
        patch_embed_params = 3.0 * float(patch_size * patch_size) * vt_h
        enc_linear_params = float(vt_layers) * (
            3.0 * vt_h * vt_qkv_h + vt_qkv_h * vt_h + 2.0 * vt_h * vt_inter
        )
        # KimiK3MultiModalProjector: Linear(proj_in, proj_in) -> GELU -> Linear(proj_in, text_h)
        proj_in = mm_h * float(merge_area)
        proj_params = proj_in * proj_in + proj_in * text_h

        self.vision_enabled = True
        self.vision_patch_linear_flops_per_patch = 2.0 * (
            patch_embed_params + enc_linear_params
        )
        # Bidirectional full self-attention (QK^T + AV, no causal 1/2 mask)
        self.vision_attn_dot_coeff = float(vt_layers) * 4.0 * vt_qkv_h
        self.vision_proj_flops_per_merged_tok = 2.0 * proj_params
        self.vision_weight_bytes = (
            patch_embed_params + enc_linear_params + proj_params
        ) * self.dense_weight_bytes
        self.vision_act_bytes_per_patch = (
            float(vt_layers) * (2.0 * vt_h + vt_inter) * self.act_bytes
        )
        self.vision_merge_area = float(merge_area)
        self.vision_pool_temporal = merge_type == "sd2_tpool"
        # KimiK3ForConditionalGeneration uses vision DP sharding across attn_tp_size
        # (`run_dp_sharded_mrope_vision_model`), while mm_projector runs replicated post-gather.
        self.vision_dp_size = (
            float(max(1, self.topology.attn_tp_size)) if self.is_kimi_k3_family else 1.0
        )

    def _accumulate_vision(
        self,
        est: PerfEstimate,
        batch: Any,
        prefix_lens: Iterable[int],
        extend_lens: Iterable[int],
    ) -> None:
        if not self.vision_enabled:
            return
        mm_inputs_list = getattr(batch, "multimodal_inputs", None)
        if not mm_inputs_list:
            mm_inputs_list = getattr(batch, "mm_inputs", None)
        if not mm_inputs_list:
            reqs = getattr(batch, "reqs", None)
            if reqs:
                mm_inputs_list = [getattr(r, "multimodal_inputs", None) for r in reqs]
        if not mm_inputs_list:
            return

        seen_identities: set = set()
        tower_flops = 0.0
        proj_flops = 0.0
        total_patches = 0.0
        total_merged = 0.0

        for mm_input, p, e in zip(mm_inputs_list, prefix_lens, extend_lens):
            if mm_input is None or e <= 0:
                continue
            ext_start = int(p)
            ext_end = ext_start + int(e)
            mm_items = getattr(mm_input, "mm_items", None)
            if not mm_items:
                continue
            for item in mm_items:
                if item is None:
                    continue
                # Precomputed embeddings (e.g. EPD encoder transfer or cache) skip vision_tower
                if getattr(item, "precomputed_embeddings", None) is not None:
                    continue
                modality = getattr(item, "modality", None)
                if modality is not None:
                    mod_str = str(modality).lower()
                    if "audio" in mod_str:
                        continue
                offsets = getattr(item, "offsets", None)
                if offsets:
                    if not any(
                        min(int(end) + 1, ext_end) > max(int(start), ext_start)
                        for start, end in offsets
                    ):
                        continue
                identity = getattr(item, "identity", None)
                if identity is not None:
                    if identity in seen_identities:
                        continue
                    seen_identities.add(identity)
                for t, h, w in _extract_grid_thw_rows(item):
                    n_patch = float(t * h * w)
                    n_merged = (
                        float(h * w) / self.vision_merge_area
                        if self.vision_pool_temporal
                        else n_patch / self.vision_merge_area
                    )
                    tower_flops += (
                        n_patch * self.vision_patch_linear_flops_per_patch
                        + (n_patch * n_patch) * self.vision_attn_dot_coeff
                    )
                    proj_flops += n_merged * self.vision_proj_flops_per_merged_tok
                    total_patches += n_patch
                    total_merged += n_merged

        if total_patches <= 0:
            return

        per_gpu_flops = tower_flops / self.vision_dp_size + proj_flops
        per_gpu_act_bytes = (
            (total_patches / self.vision_dp_size) * self.vision_act_bytes_per_patch
            + total_merged * self.hidden_size * self.act_bytes
        )
        self._add_dense_component(
            est,
            "vision",
            flops=per_gpu_flops,
            read_bytes=self.vision_weight_bytes + per_gpu_act_bytes,
            write_bytes=per_gpu_act_bytes,
        )

    def estimate_prefill(self, batch: Any) -> PerfEstimate:
        est = PerfEstimate(components={} if self.track_components else None)
        if not self.supported or batch is None:
            return est
        extend_lens = getattr(batch, "extend_lens", None)
        prefix_lens = getattr(batch, "prefix_lens", None)
        if not extend_lens:
            return est
        if prefix_lens is None:
            prefix_lens = [0] * len(extend_lens)

        tokens = float(max(0, sum(extend_lens)))
        if tokens <= 0:
            return est
        num_seqs = float(sum(1 for e in extend_lens if e > 0))
        prefix_tokens = float(
            sum(max(0, p) for p, e in zip(prefix_lens, extend_lens) if e > 0)
        )

        self._accumulate_vision(est, batch, prefix_lens, extend_lens)
        self._accumulate_layers(
            est=est,
            num_tokens=tokens,
            num_seqs=num_seqs,
            prefix_tokens=prefix_tokens,
            prefix_lens=prefix_lens,
            extend_lens=extend_lens,
            is_prefill=True,
            accepted_tokens=tokens,
        )
        # Prefill computes lm_head logits only for the last token of each sequence
        if self.lm_head_flops_per_logit_row > 0:
            self._add_dense_component(
                est,
                "unembed",
                flops=num_seqs * self.lm_head_flops_per_logit_row,
                read_bytes=self.lm_head_weight_bytes
                + num_seqs * self.hidden_size * self.act_bytes,
                write_bytes=num_seqs
                * (self.vocab_size / float(self.topology.lm_head_tp_size))
                * self.act_bytes,
            )
        est.scheduled_flops_total = est.total_flops
        return est

    def estimate_decode(
        self,
        batch: Any,
        num_accepted_tokens: int,
        verify_tokens_per_req: Optional[int] = None,
    ) -> PerfEstimate:
        est = PerfEstimate(components={} if self.track_components else None)
        if not self.supported or batch is None:
            return est
        accepted = float(max(0, int(num_accepted_tokens)))
        if accepted <= 0:
            return est

        seq_lens = self._extract_decode_seq_lens(batch)
        num_seqs = float(len(seq_lens)) if seq_lens else accepted
        if not seq_lens:
            seq_lens = [1] * int(num_seqs)

        # Determine scheduled tokens in this decode / spec-verify step
        spec_algo = getattr(batch, "spec_algorithm", None)
        is_spec = spec_algo is not None and not spec_algo.is_none()
        eff_verify_width = (
            max(1, int(verify_tokens_per_req))
            if verify_tokens_per_req is not None and verify_tokens_per_req > 0
            else self._spec_verify_tokens_per_req
        )
        if is_spec and eff_verify_width > 1:
            tokens_per_req = float(eff_verify_width)
            scheduled_tokens = max(accepted, num_seqs * tokens_per_req)
        else:
            tokens_per_req = max(1.0, accepted / max(1.0, num_seqs))
            scheduled_tokens = max(accepted, num_seqs * tokens_per_req)

        # 1. Compute full scheduled forward pass first so rejection waste is observable
        sched_est = PerfEstimate(components={} if self.track_components else None)
        verify_width = max(1, int(round(scheduled_tokens / max(1.0, num_seqs))))
        decode_prefix_lens = [max(0, s - verify_width) for s in seq_lens]
        decode_extend_lens = [verify_width for _ in seq_lens]

        self._accumulate_layers(
            est=sched_est,
            num_tokens=scheduled_tokens,
            num_seqs=num_seqs,
            prefix_tokens=float(sum(decode_prefix_lens)),
            prefix_lens=decode_prefix_lens,
            extend_lens=decode_extend_lens,
            is_prefill=False,
            accepted_tokens=accepted,
        )
        if self.lm_head_flops_per_logit_row > 0:
            self._add_dense_component(
                sched_est,
                "unembed",
                flops=scheduled_tokens * self.lm_head_flops_per_logit_row,
                read_bytes=self.lm_head_weight_bytes
                + scheduled_tokens * self.hidden_size * self.act_bytes,
                write_bytes=scheduled_tokens
                * (self.vocab_size / float(self.topology.lm_head_tp_size))
                * self.act_bytes,
            )

        # Draft model forward pass during speculative decoding
        is_dflash_fn = getattr(spec_algo, "is_dflash_family", None)
        is_dflash = bool(is_dflash_fn()) if callable(is_dflash_fn) else False
        # DFLASH drafts a parallel block of width `verify_width`; autoregressive
        # drafters (EAGLE / MTP) execute `verify_width - 1` steps per verify round.
        draft_steps_per_req = (
            verify_width
            if (is_dflash and verify_width > 1)
            else max(0, verify_width - 1)
        )
        if is_spec and self._draft_estimator is not None and draft_steps_per_req > 0:
            draft_tokens = num_seqs * float(draft_steps_per_req)
            draft_sub = PerfEstimate()
            self._draft_estimator._accumulate_layers(
                est=draft_sub,
                num_tokens=draft_tokens,
                num_seqs=num_seqs,
                prefix_tokens=float(sum(seq_lens)),
                prefix_lens=seq_lens,
                extend_lens=[draft_steps_per_req for _ in seq_lens],
                is_prefill=False,
                accepted_tokens=max(0.0, accepted - num_seqs),
            )
            sched_est.add_component(
                "draft",
                flops_bf16=draft_sub.flops_bf16,
                flops_fp8=draft_sub.flops_fp8,
                flops_mxfp4=draft_sub.flops_mxfp4,
                read_bytes=draft_sub.read_bytes,
                write_bytes=draft_sub.write_bytes,
            )

        est.scheduled_flops_total = sched_est.total_flops

        # 2. Bill effective MFU FLOPs proportionally to accepted tokens (eliminating
        #    the speculative-verify inflation bug while preserving real memory reads).
        accept_ratio = min(1.0, accepted / max(1.0, scheduled_tokens))
        est.flops_bf16 = sched_est.flops_bf16 * accept_ratio
        est.flops_fp8 = sched_est.flops_fp8 * accept_ratio
        est.flops_mxfp4 = sched_est.flops_mxfp4 * accept_ratio
        est.read_bytes = sched_est.read_bytes
        est.write_bytes = sched_est.write_bytes
        if est.components is not None and sched_est.components is not None:
            for name, comp in sched_est.components.items():
                est.components[name] = ComponentPerf(
                    flops_bf16=comp.flops_bf16 * accept_ratio,
                    flops_fp8=comp.flops_fp8 * accept_ratio,
                    flops_mxfp4=comp.flops_mxfp4 * accept_ratio,
                    read_bytes=comp.read_bytes,
                    write_bytes=comp.write_bytes,
                )
        return est

    @staticmethod
    def _extract_decode_seq_lens(batch: Any) -> List[int]:
        seq_lens_cpu = getattr(batch, "seq_lens_cpu", None)
        if seq_lens_cpu is not None:
            tolist = getattr(seq_lens_cpu, "tolist", None)
            if callable(tolist):
                return [int(x) for x in tolist()]
            return [int(x) for x in seq_lens_cpu]
        reqs = getattr(batch, "reqs", None)
        if reqs:
            return [int(getattr(r, "seqlen", 1)) for r in reqs]
        return []

    def _add_dense_component(
        self,
        est: PerfEstimate,
        name: str,
        *,
        flops: float,
        read_bytes: float,
        write_bytes: float,
    ) -> None:
        if self.dense_precision == "fp8":
            est.add_component(
                name, flops_fp8=flops, read_bytes=read_bytes, write_bytes=write_bytes
            )
        else:
            est.add_component(
                name, flops_bf16=flops, read_bytes=read_bytes, write_bytes=write_bytes
            )

    def _accumulate_layers(
        self,
        *,
        est: PerfEstimate,
        num_tokens: float,
        num_seqs: float,
        prefix_tokens: float,
        prefix_lens: Iterable[int],
        extend_lens: Iterable[int],
        is_prefill: bool,
        accepted_tokens: float,
    ) -> None:
        topo = self.topology
        dcp_div = float(max(1, topo.attn_dcp_size))
        cp_div = float(max(1, topo.attn_cp_size))

        # --- KDA Linear Attention ---
        if self.kda_linear_flops_per_tok > 0 or self.kda_recur_flops_per_tok > 0:
            kda_flops = num_tokens * (
                self.kda_linear_flops_per_tok + self.kda_recur_flops_per_tok
            )
            # Weight read 1x per batch + FP32 recurrent state R/W per sequence
            kda_read = (
                self.kda_weight_bytes
                + num_seqs * self.kda_state_rw_bytes_per_seq
                + num_tokens * self.kda_act_read_bytes_per_tok
            )
            kda_write = (
                num_seqs * self.kda_state_rw_bytes_per_seq
                + num_tokens * self.kda_act_write_bytes_per_tok
            )
            self._add_dense_component(
                est,
                "kda",
                flops=kda_flops,
                read_bytes=kda_read,
                write_bytes=kda_write,
            )

        # --- DSA / MLA Sparse Attention ---
        if self.dsa_layers_count > 0:
            prefix_lens_list = list(prefix_lens)
            extend_lens_list = list(extend_lens)
            dense_pairs = (
                float(_causal_pairs_range(prefix_lens_list, extend_lens_list)) / cp_div
            )
            if self.dsa_index_topk is not None:
                sparse_pairs = (
                    float(
                        _sparse_causal_pairs_range(
                            prefix_lens_list, extend_lens_list, self.dsa_index_topk
                        )
                    )
                    / cp_div
                )
            else:
                sparse_pairs = dense_pairs

            # Under PCP (attn_cp_size > 1), prefill sequence tokens are sliced across CP
            # ranks so each rank runs attention/indexer projections on `num_tokens / cp_div`.
            cp_prefill_tokens = (num_tokens / cp_div) if is_prefill else num_tokens
            max_kv_len = (
                max(
                    (
                        int(p) + int(e)
                        for p, e in zip(prefix_lens_list, extend_lens_list)
                        if e > 0
                    ),
                    default=0,
                )
                if is_prefill
                else 0
            )

            # 1) DSA Indexer: dense-precision projections (BF16 on K3.1) + FP8 MQA scoring.
            #    - Prefill fast path (dsa_indexer.py:964-974, 2309-2327): when
            #      max_kv_len <= index_topk and CP == 1, only K projection runs (no Q/W/scoring).
            #    - Prefill TP split on K3.1 (dsa_indexer.py:1755-1758, 1953-1988): when
            #      num_tokens >= max(attn_tp_size, 1024) and CP == 1, scoring rows split over attn_tp.
            #    - Decode/Verify DCP sharding (dsa_indexer.py:273-279): K3.1 shards index-K by
            #      token across attn_dcp_size so scoring & reads divide by attn_dcp_size.
            if self.dsa_idx_proj_flops_per_tok > 0 and self.dsa_idx_layers_count > 0:
                idx_dcp_div = dcp_div if self.dsa_shards_index_k else 1.0
                idx_k_write_tokens = (
                    num_tokens if is_prefill else accepted_tokens
                ) / idx_dcp_div
                idx_write = idx_k_write_tokens * self.dsa_idx_k_bytes_per_tok_all_layers
                is_prefill_k_only = (
                    is_prefill
                    and self.dsa_index_topk is not None
                    and topo.attn_cp_size == 1
                    and max_kv_len <= self.dsa_index_topk
                )
                if is_prefill_k_only:
                    idx_proj_flops = (
                        cp_prefill_tokens * self.dsa_idx_k_proj_flops_per_tok
                    )
                    idx_score_flops = 0.0
                    idx_read = self.dsa_idx_k_weight_bytes
                else:
                    if is_prefill:
                        idx_tp_div = (
                            float(topo.attn_tp_size)
                            if (
                                self.is_kimi_k3_family
                                and topo.attn_cp_size == 1
                                and topo.attn_tp_size > 1
                                and num_tokens
                                >= max(topo.attn_tp_size, _INDEXER_TP_SPLIT_MIN_ROWS)
                            )
                            else 1.0
                        )
                        idx_score_pairs = dense_pairs / idx_tp_div
                        idx_k_read_tokens = prefix_tokens / idx_dcp_div
                    else:
                        idx_score_pairs = dense_pairs / idx_dcp_div
                        idx_k_read_tokens = dense_pairs / idx_dcp_div
                    idx_proj_flops = cp_prefill_tokens * self.dsa_idx_proj_flops_per_tok
                    idx_score_flops = (
                        float(self.dsa_idx_layers_count)
                        * 2.0
                        * self.dsa_index_n_heads
                        * self.dsa_index_head_dim
                        * idx_score_pairs
                    )
                    idx_read = (
                        self.dsa_idx_weight_bytes
                        + idx_k_read_tokens * self.dsa_idx_k_bytes_per_tok_all_layers
                    )
                if self.dense_precision == "fp8":
                    est.add_component(
                        "dsa_indexer",
                        flops_fp8=idx_proj_flops + idx_score_flops,
                        read_bytes=idx_read,
                        write_bytes=idx_write,
                    )
                else:
                    est.add_component(
                        "dsa_indexer",
                        flops_bf16=idx_proj_flops,
                        flops_fp8=idx_score_flops,
                        read_bytes=idx_read,
                        write_bytes=idx_write,
                    )

            # 2) MLA Projections + Sparse Core Attention
            if is_prefill:
                proj_flops = cp_prefill_tokens * (
                    self.dsa_mla_replicated_proj_flops_per_tok
                    + self.dsa_mla_head_q_b_flops_per_tok
                    + self.dsa_mla_head_other_proj_flops_per_tok
                )
                # DSA prefill uses unabsorbed MHA one-shot only when dcp==1, cp==1,
                # max_kv_len <= threshold (default 2048), and SM90/SM100/gfx95x
                # (dsa_backend.py:789-791, 4870-4895). Otherwise it runs absorbed MLA.
                if self.dsa_index_topk is not None:
                    use_mha_prefill = (
                        self.dsa_prefill_device_supports_mha
                        and topo.attn_dcp_size == 1
                        and topo.attn_cp_size == 1
                        and max_kv_len <= self.dsa_prefill_mha_kv_threshold
                    )
                else:
                    use_mha_prefill = True

                if use_mha_prefill:
                    # Unabsorbed prefill: kv_b_proj expands attended keys + sparse QK & AV
                    attended_kv = (
                        float(
                            sum(
                                min(p + e, self.dsa_index_topk)
                                if self.dsa_index_topk is not None
                                else (p + e)
                                for p, e in zip(prefix_lens_list, extend_lens_list)
                                if e > 0
                            )
                        )
                        / cp_div
                    )
                    kv_b_flops = (
                        float(self.dsa_layers_count)
                        * 2.0
                        * attended_kv
                        * self.dsa_kv_lora_rank
                        * self.dsa_local_q_heads
                        * (self.dsa_qk_nope_dim + self.dsa_v_head_dim)
                    )
                    core_flops = (
                        float(self.dsa_layers_count)
                        * 2.0
                        * self.dsa_local_q_heads
                        * sparse_pairs
                        * (
                            self.dsa_qk_nope_dim
                            + self.dsa_qk_rope_dim
                            + self.dsa_v_head_dim
                        )
                    )
                    kv_read_tokens = prefix_tokens / dcp_div
                else:
                    # Absorbed MLA prefill: w_kc / w_uv BMMs + latent-space core attention
                    # + per-query gathered sparse top-k KV rows.
                    kv_b_flops = cp_prefill_tokens * (
                        self.dsa_mla_decode_w_kc_flops_per_tok
                        + self.dsa_mla_decode_w_uv_flops_per_tok
                    )
                    core_flops = (
                        float(self.dsa_layers_count)
                        * 2.0
                        * self.dsa_local_q_heads
                        * sparse_pairs
                        * (2.0 * self.dsa_kv_lora_rank + self.dsa_qk_rope_dim)
                    )
                    kv_read_tokens = sparse_pairs / dcp_div
                extra_qrep_weight_bytes = 0.0
            else:
                # Absorbed decode:
                # - enable_cp_decode_attn_tp slices replicated head-dim linears & core
                #   attention across attn_cp_size during decode.
                # - dcp_replicate_q_proj computes full-head q_b_proj & w_kc absorb locally
                #   across attn_dcp_size to eliminate the per-layer Q all-gather.
                cp_dec_div = (
                    cp_div
                    if (topo.enable_cp_decode_attn_tp and topo.attn_cp_size > 1)
                    else 1.0
                )
                q_rep_mult = (
                    dcp_div
                    if (topo.dcp_replicate_q_proj and topo.attn_dcp_size > 1)
                    else 1.0
                )
                proj_flops = num_tokens * (
                    self.dsa_mla_replicated_proj_flops_per_tok
                    + (
                        self.dsa_mla_head_q_b_flops_per_tok * q_rep_mult
                        + self.dsa_mla_head_other_proj_flops_per_tok
                    )
                    / cp_dec_div
                )
                # Absorbed w_kc (q_nope -> kv_lora) and w_uv (kv_lora -> v_dim) BMMs
                kv_b_flops = (
                    num_tokens
                    * (
                        self.dsa_mla_decode_w_kc_flops_per_tok * q_rep_mult
                        + self.dsa_mla_decode_w_uv_flops_per_tok
                    )
                    / cp_dec_div
                )
                core_flops = (
                    float(self.dsa_layers_count)
                    * 2.0
                    * self.dsa_local_q_heads
                    * sparse_pairs
                    * (2.0 * self.dsa_kv_lora_rank + self.dsa_qk_rope_dim)
                    / cp_dec_div
                )
                kv_read_tokens = sparse_pairs / dcp_div
                extra_qrep_weight_bytes = (
                    (q_rep_mult - 1.0) * self.dsa_mla_q_b_w_kc_weight_bytes / cp_dec_div
                    if q_rep_mult > 1.0
                    else 0.0
                )

            kv_write_tokens = (num_tokens if is_prefill else accepted_tokens) / dcp_div
            dsa_read = (
                self.dsa_weight_bytes
                + extra_qrep_weight_bytes
                + kv_read_tokens * self.dsa_kv_bytes_per_tok_all_layers
                + num_tokens * self.dsa_act_read_bytes_per_tok
            )
            dsa_write = (
                kv_write_tokens * self.dsa_kv_bytes_per_tok_all_layers
                + num_tokens * self.dsa_act_write_bytes_per_tok
            )
            self._add_dense_component(
                est,
                "dsa_mla",
                flops=proj_flops + kv_b_flops + core_flops,
                read_bytes=dsa_read,
                write_bytes=dsa_write,
            )

        # --- Generic MHA / GQA Attention (non-K3/MLA models) ---
        if self.generic_attn_proj_flops_per_tok > 0 or self.generic_attn_dot_coeff > 0:
            dense_pairs = float(_causal_pairs_range(prefix_lens, extend_lens)) / cp_div
            cp_dec_div = (
                cp_div
                if (
                    not is_prefill
                    and topo.enable_cp_decode_attn_tp
                    and topo.attn_cp_size > 1
                )
                else 1.0
            )
            attn_flops = (
                num_tokens * self.generic_attn_proj_flops_per_tok
                + self.generic_attn_dot_coeff * dense_pairs
            ) / cp_dec_div
            kv_read_tokens = (prefix_tokens if is_prefill else dense_pairs) / dcp_div
            kv_write_tokens = (num_tokens if is_prefill else accepted_tokens) / dcp_div
            self._add_dense_component(
                est,
                "attn_generic",
                flops=attn_flops,
                read_bytes=(
                    self.generic_attn_weight_bytes
                    + kv_read_tokens * self.generic_kv_bytes_per_tok
                    + num_tokens * self.generic_attn_act_read_per_tok
                ),
                write_bytes=(
                    kv_write_tokens * self.generic_kv_bytes_per_tok
                    + num_tokens * self.generic_attn_act_write_per_tok
                ),
            )

        # --- Dense MLP Layers ---
        if self.dense_mlp_flops_per_tok > 0:
            self._add_dense_component(
                est,
                "dense_mlp",
                flops=num_tokens * self.dense_mlp_flops_per_tok,
                read_bytes=(
                    self.dense_mlp_weight_bytes
                    + num_tokens * self.dense_mlp_act_bytes_per_tok
                ),
                write_bytes=num_tokens * self.dense_mlp_act_bytes_per_tok,
            )

        # --- Latent MoE / Standard MoE Layers ---
        if self.moe_layers_count > 0:
            t_moe = (
                num_tokens / float(self.moe_row_shard_div)
                if self.moe_shards_rows
                else num_tokens
            )
            # 1) Router + Latent Down/Up Projections
            self._add_dense_component(
                est,
                "moe_proj",
                flops=t_moe * self.moe_proj_flops_per_moe_tok,
                read_bytes=self.moe_proj_weight_bytes,
                write_bytes=0.0,
            )
            # 2) Shared Experts
            if self.moe_shared_flops_per_moe_tok > 0:
                self._add_dense_component(
                    est,
                    "moe_shared",
                    flops=t_moe * self.moe_shared_flops_per_moe_tok,
                    read_bytes=self.moe_shared_weight_bytes,
                    write_bytes=0.0,
                )
            # 3) Routed Experts
            # Global tokens in the TP group (`num_tokens * attn_dp_size`) are split
            # across `moe_dp_size` MoE DP replicas and `moe_ep_size` EP ranks.
            t_routed = (
                num_tokens
                * float(topo.attn_dp_size)
                / float(max(1, topo.moe_ep_size * topo.moe_dp_size))
            )
            routed_flops = t_routed * self.moe_routed_flops_per_moe_tok
            pairs_per_layer = t_routed * float(self.moe_top_k)
            if is_prefill:
                active_experts = min(float(self.moe_local_experts), pairs_per_layer)
            else:
                active_experts = _expected_distinct_experts(
                    self.moe_local_experts, pairs_per_layer
                )
            routed_read = (
                float(self.moe_layers_count)
                * active_experts
                * self.moe_single_expert_weight_bytes
                + t_routed * self.moe_act_bytes_per_moe_tok
            )
            routed_write = t_routed * self.moe_act_bytes_per_moe_tok
            est.add_component(
                "moe_routed",
                flops_bf16=routed_flops if self.expert_precision == "bf16" else 0.0,
                flops_fp8=routed_flops if self.expert_precision == "fp8" else 0.0,
                flops_mxfp4=routed_flops if self.expert_precision == "mxfp4" else 0.0,
                read_bytes=routed_read,
                write_bytes=routed_write,
            )


def format_perf_log_breakdown(
    est: PerfEstimate,
    elapsed_s: float,
    *,
    fwd_gpu_s: Optional[float] = None,
    include_components: bool = False,
) -> str:
    """Format wall-clock, precision breakdown, and optional forward-active TFLOPS/s."""
    if elapsed_s <= 0:
        return ""
    wall_tflops = est.total_flops / elapsed_s / 1e12
    bf16_tflops = est.flops_bf16 / elapsed_s / 1e12
    fp8_tflops = est.flops_fp8 / elapsed_s / 1e12
    mxfp4_tflops = est.flops_mxfp4 / elapsed_s / 1e12
    read_gb_s = est.read_bytes / elapsed_s / 1e9
    write_gb_s = est.write_bytes / elapsed_s / 1e9

    parts = [
        f"est. TFLOPS/s (per GPU): {wall_tflops:.2f} "
        f"(bf16: {bf16_tflops:.2f}, fp8: {fp8_tflops:.2f}, mxfp4: {mxfp4_tflops:.2f})",
        f"est. read BW (GB/s per GPU): {read_gb_s:.2f}",
        f"est. write BW (GB/s per GPU): {write_gb_s:.2f}",
    ]
    if fwd_gpu_s is not None and fwd_gpu_s > 0:
        fwd_tflops = est.total_flops / fwd_gpu_s / 1e12
        parts.append(f"fwd-active TFLOPS/s (per GPU): {fwd_tflops:.2f}")

    if include_components and est.components:
        comp_strs = []
        for name in COMPONENT_NAMES:
            comp = est.components.get(name)
            if comp is not None and (comp.total_flops > 0 or comp.read_bytes > 0):
                c_tf = comp.total_flops / elapsed_s / 1e12
                c_mb = (comp.read_bytes + comp.write_bytes) / 1e6
                comp_strs.append(f"{name}={c_tf:.2f}TF/{c_mb:.1f}MB")
        if comp_strs:
            parts.append("breakdown=[{}]".format(", ".join(comp_strs)))

    return ", " + ", ".join(parts)
