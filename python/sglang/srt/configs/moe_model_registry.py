"""Model eligibility, precision and prefill sizing for the DeepEP v2 adapter.

External model packages register architecture names before server-argument
validation, without adding private architecture names to SGLang core.
Only the primary architecture selects the model policy.
"""

from __future__ import annotations

from typing import Any, Callable

import msgspec


class _DeepEPv2ModelPolicy(msgspec.Struct, frozen=True):
    silu_mul_keep_fp32: bool = False
    prefill_dispatch_tokens: Callable[[Any, int], int] | None = None
    # True when MoE layers scatter decode/verify rows across the attention-TP
    # group (tp_size // attn_dp_size) before EP dispatch (e.g. Kimi-K3 SP-MoE).
    decode_scatter_across_attn_tp: bool = False


_DEEPEP_V2_MODELS: dict[str, _DeepEPv2ModelPolicy] = {
    "DeepseekV3ForCausalLM": _DeepEPv2ModelPolicy(),
    "DeepseekV4ForCausalLM": _DeepEPv2ModelPolicy(),
    "Qwen3MoeForCausalLM": _DeepEPv2ModelPolicy(),
    "Glm5NextForConditionalGeneration": _DeepEPv2ModelPolicy(),
    "GlmMoeDsaForCausalLM": _DeepEPv2ModelPolicy(),
    "MiMoV2ForCausalLM": _DeepEPv2ModelPolicy(),
    "MiMoV2FlashForCausalLM": _DeepEPv2ModelPolicy(),
    "KimiK3ForConditionalGeneration": _DeepEPv2ModelPolicy(
        decode_scatter_across_attn_tp=True
    ),
    "KimiK3LinearForCausalLM": _DeepEPv2ModelPolicy(
        decode_scatter_across_attn_tp=True
    ),
}


def register_deepep_v2_model(
    architecture: str,
    *,
    silu_mul_keep_fp32: bool = False,
    prefill_dispatch_tokens: Callable[[Any, int], int] | None = None,
    decode_scatter_across_attn_tp: bool = False,
) -> None:
    """Register a model architecture with validated DeepEP v2 semantics.

    ``prefill_dispatch_tokens(cfg, tokens)`` receives a read-only resolved
    configuration and the prefill-buffer ceiling. It returns the maximum
    tokens one rank dispatches, without changing scheduler/buffer settings.
    Omitting it keeps the default: the ceiling split across the ranks each
    per-DP chunk is scattered over before dispatch.
    """

    policy = _DeepEPv2ModelPolicy(
        silu_mul_keep_fp32=silu_mul_keep_fp32,
        prefill_dispatch_tokens=prefill_dispatch_tokens,
        decode_scatter_across_attn_tp=decode_scatter_across_attn_tp,
    )
    if architecture in _DEEPEP_V2_MODELS and _DEEPEP_V2_MODELS[architecture] != policy:
        raise ValueError(f"Conflicting DeepEP v2 model policy for {architecture}")
    _DEEPEP_V2_MODELS[architecture] = policy


def _policy_of(hf_config: Any) -> _DeepEPv2ModelPolicy | None:
    architectures = getattr(hf_config, "architectures", None) or ()
    if not architectures:
        return None
    return _DEEPEP_V2_MODELS.get(architectures[0])


def model_supports_deepep_v2(hf_config: Any) -> bool:
    """Check model eligibility, independently of runtime layout and topology."""

    return _policy_of(hf_config) is not None


def model_requires_fp32_silu_mul(hf_config: Any) -> bool:
    """Whether this model opts into FP32 intermediates for DeepEP v2 MXFP8."""

    policy = _policy_of(hf_config)
    return policy is not None and policy.silu_mul_keep_fp32


def model_deepep_v2_prefill_dispatch_tokens(
    hf_config: Any, cfg: Any, *, ceiling: int, default_tokens: int
) -> int:
    """Apply the primary model's dispatch sizing to the prefill-buffer ceiling,
    or return default_tokens when the model registers none."""

    policy = _policy_of(hf_config)
    if policy is None or policy.prefill_dispatch_tokens is None:
        return default_tokens
    return policy.prefill_dispatch_tokens(cfg, ceiling)


def model_deepep_v2_decode_scatter_ranks(hf_config: Any, cfg: Any) -> int:
    """Number of attention-TP ranks across which decode/verify tokens are
    scattered prior to DeepEP v2 dispatch (1 unless the model uses SP-MoE)."""

    policy = _policy_of(hf_config)
    if policy is None or not policy.decode_scatter_across_attn_tp:
        return 1
    return max(1, cfg.tp_size // cfg.attn_dp_size)
