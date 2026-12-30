from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any

from sglang.srt.arg_groups.arg_utils import record_fields
from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    model_config_of,
    resolved_view,
    resolving_view,
)
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.environ import envs
from sglang.srt.runtime_context import attn_dp_enabled_of, num_dp_ranks_of

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


def validate_dcp_kv_layout(server_args: ServerArgs) -> None:
    """Validate the resolved page DCP layout configuration."""

    cfg = resolved_view(server_args)
    if cfg.dcp_kv_layout != "page":
        return

    if cfg.dcp_size <= 1:
        raise ValueError("--dcp-kv-layout page requires --dcp-size > 1.")

    if cfg.disaggregation_mode != "decode":
        raise ValueError(
            "--dcp-kv-layout page requires a PD decode server. "
            "Prefill servers do not need this option; they send KV "
            "according to the decode layout."
        )
    # Fake moves no KV, so page layout only affects the decode-side pool and
    # attention kernels; Mooncake is the only real backend with page relayout.
    if cfg.disaggregation_transfer_backend not in ("mooncake", "fake"):
        raise ValueError(
            "--dcp-kv-layout page requires --disaggregation-transfer-backend "
            "mooncake, or fake for synthetic benchmarking."
        )
    # DSPARK verifies on the target's decode kernel and transfers its
    # replicated draft KV alongside the target pages.
    if cfg.speculative_algorithm not in (None, "DSPARK"):
        raise ValueError(
            "--dcp-kv-layout page supports speculative decoding with DSPARK only "
            f"(got --speculative-algorithm {cfg.speculative_algorithm!r})."
        )

    _, decode_backend = attention_backends_of(cfg)
    if decode_backend != "cutedsl_mla":
        raise ValueError(
            "--dcp-kv-layout page requires the resolved decode attention "
            "backend to be 'cutedsl_mla', got "
            f"{decode_backend!r}."
        )


def handle_pd_disaggregation(server_args: ServerArgs) -> None:
    """Validate and normalize PD-disaggregation server args."""
    cfg = resolving_view(server_args)
    validate_prefill_pull(cfg)

    # "mooncake_tcp" is mooncake with the TCP transport forced: set MC_FORCE_TCP
    # so mooncake installs TcpTransport instead of RDMA, rewrite the backend to
    # mooncake, and skip RDMA HCA selection. Must run before backend-name checks.
    if cfg.disaggregation_transfer_backend == "mooncake_tcp":
        os.environ.setdefault("MC_FORCE_TCP", "1")
        declare_resolution(
            server_args,
            "handle_pd_disaggregation",
            disaggregation_transfer_backend="mooncake",
        )
        declare_resolution(
            server_args,
            "handle_pd_disaggregation",
            disaggregation_ib_device=None,
        )
        logger.info(
            "disaggregation transfer backend 'mooncake_tcp' -> mooncake "
            "with MC_FORCE_TCP=1 (TCP transport, no RDMA)"
        )

    if cfg.disaggregation_decode_allocation_policy == "prefill_complete":
        _validate_prefill_complete(server_args)
        if (
            cfg.disaggregation_mode == "prefill"
            and cfg.optimistic_prefill_attempts == 0
        ):
            declare_resolution(
                server_args, "handle_pd_disaggregation", optimistic_prefill_attempts=1
            )

    if cfg.disaggregation_mode == "prefill" and cfg.dcp_size > 1:
        logger.warning(
            "DCP on a PD prefill server is supported when prefill and decode "
            "use the same DCP layout, but it usually adds communication "
            "overhead without improving prefill performance."
        )

    if not 0 <= cfg.disaggregation_decode_host_receive_threshold <= 1:
        raise ValueError(
            "--disaggregation-decode-host-receive-threshold must be between 0 and 1"
        )
    if cfg.disaggregation_decode_host_receive_threshold < 1:
        if cfg.enable_hisparse or cfg.enable_pd_role_switch:
            raise ValueError(
                "Decode host receive does not yet support HiSparse or role switching"
            )

        if cfg.disaggregation_decode_retraction_backup == "cpu_tensor":
            raise ValueError("Decode host KV buffering requires host_pool retraction")
        declare_resolution(
            server_args,
            "handle_pd_disaggregation",
            disaggregation_decode_retraction_backup="host_pool",
        )

    if cfg.disaggregation_mode == "decode" and cfg.dcp_size > 1:
        # Fake transfer moves no KV and is only used for synthetic decode
        # benchmarks, so it does not need the DCP relayout from Mooncake/NIXL.
        if cfg.disaggregation_transfer_backend not in (
            "mooncake",
            "nixl",
            "mori",
            "ascend",
            "fake",
        ):
            raise ValueError(
                "PD decode DCP requires --disaggregation-transfer-backend "
                "mooncake, nixl, mori, ascend, or fake for synthetic benchmarking, got "
                f"{cfg.disaggregation_transfer_backend!r}."
            )

    if cfg.disaggregation_mode == "decode":
        if cfg.disaggregation_decode_enable_radix_cache:
            if cfg.enable_hisparse:
                raise ValueError(
                    "--disaggregation-decode-enable-radix-cache is incompatible "
                    "with --enable-hisparse"
                )
            if cfg.disaggregation_transfer_backend == "fake":
                raise ValueError(
                    "--disaggregation-decode-enable-radix-cache is incompatible "
                    "with --disaggregation-transfer-backend fake"
                )
            if attn_dp_enabled_of(resolved_view(server_args)):
                logger.warning(
                    "EXPERIMENTAL: Decode radix cache with DP attention. "
                    "Requires prefix-aware DP rank routing for optimal cache hits."
                )
            declare_resolution(
                server_args,
                "handle_pd_disaggregation",
                disable_radix_cache=False,
            )
            logger.warning("EXPERIMENTAL: Radix cache is enabled for decode server")
        else:
            declare_resolution(
                server_args,
                "handle_pd_disaggregation",
                disable_radix_cache=True,
            )
            logger.warning("Radix cache is disabled for decode server")

        # Default the number of *extra* decode req_to_token slots reserved for
        # in-transfer (being-received-from-prefill) requests, on top of the
        # max_running_requests-derived pool. Large batches get none; small
        # per-worker batches reserve 2x the batch as cheap overlap headroom.
        if cfg.disaggregation_decode_extra_slots is None:
            extra_slots = 0
            if cfg.max_running_requests is not None:
                per_worker = max(1, cfg.max_running_requests // num_dp_ranks_of(cfg))
                if per_worker <= 32:
                    extra_slots = per_worker * 2
            declare_resolution(
                server_args,
                "handle_pd_disaggregation",
                disaggregation_decode_extra_slots=extra_slots,
            )

    elif cfg.disaggregation_mode == "prefill":
        assert cfg.disaggregation_transfer_backend != "fake", (
            "Prefill server does not support 'fake' as the transfer backend"
        )

        if envs.SGLANG_RUST_SERVER.get():
            _alias_bootstrap_port_to_api_port(server_args)

    if cfg.disaggregation_mode in ("prefill", "decode"):
        if (
            envs.SGLANG_DISAGG_STAGING_BUFFER.get()
            and cfg.disaggregation_transfer_backend not in ("mooncake", "nixl")
        ):
            raise ValueError(
                f"SGLANG_DISAGG_STAGING_BUFFER requires "
                f"disaggregation_transfer_backend='mooncake' or 'nixl', "
                f"got '{cfg.disaggregation_transfer_backend}'."
            )

        if cfg.disaggregation_enable_kv_checksum:
            from sglang.srt.configs.model_config import is_deepseek_v4

            if is_deepseek_v4(model_config_of(server_args).hf_config):
                raise ValueError(
                    "--disaggregation-enable-kv-checksum does not support "
                    "DeepSeek-V4 yet: the checksum has no per-request state "
                    "indices for its KV pool."
                )

        # Reject features whose role-specific state is not rebuilt on a flip.
        if cfg.enable_pd_role_switch:
            view = resolved_view(server_args)
            unsupported = []
            if view.ep_size > 1:
                unsupported.append(f"expert parallelism (--ep-size {view.ep_size})")
            if view.moe_a2a_backend != "none":
                unsupported.append(
                    f"MoE all-to-all (--moe-a2a-backend {view.moe_a2a_backend})"
                )
            if view.pp_size > 1:
                unsupported.append(f"pipeline parallelism (--pp-size {view.pp_size})")
            if (
                attn_dp_enabled_of(view)
                and view.enable_dp_attention_local_control_broadcast
            ):
                unsupported.append("DP attention local control broadcast")
            if view.dcp_size > 1:
                unsupported.append(
                    f"decode context parallelism (--dcp-size {view.dcp_size})"
                )
            if view.speculative_algorithm is not None:
                unsupported.append(
                    "speculative decoding "
                    f"(--speculative-algorithm {view.speculative_algorithm})"
                )
            if unsupported:
                raise ValueError(
                    "--enable-pd-role-switch does not rebuild role-specific "
                    "state for the following features: "
                    + ", ".join(unsupported)
                    + ". Remove these options or drop --enable-pd-role-switch."
                )


def _validate_prefill_complete(server_args: ServerArgs) -> None:
    cfg = resolving_view(server_args)
    unsupported = []
    if cfg.disaggregation_mode not in ("prefill", "decode"):
        unsupported.append("aggregated serving")
    if cfg.disaggregation_transfer_backend != "mooncake":
        unsupported.append("transfer backends other than Mooncake")
    if cfg.pp_size != 1 or cfg.attn_cp_size != 1 or cfg.dcp_size != 1:
        unsupported.append("pipeline or attention context parallelism")
    attn_dp_size = cfg.dp_size if cfg.enable_dp_attention else 1
    if cfg.tp_size != attn_dp_size:
        unsupported.append("attention tensor parallelism greater than one")
    if cfg.decoupled_spec_role != "null":
        unsupported.append("decoupled speculation")
    if cfg.enable_pd_role_switch:
        unsupported.append("runtime PD role switching")
    if cfg.encoder_only or cfg.language_only:
        unsupported.append("encoder disaggregation")
    if cfg.enable_hisparse:
        unsupported.append("HiSparse")
    if cfg.disaggregation_decode_host_receive_threshold < 1:
        unsupported.append("decode host KV buffering")
    if cfg.disaggregation_mode == "decode" and (
        cfg.disaggregation_decode_enable_radix_cache or cfg.enable_hierarchical_cache
    ):
        unsupported.append("decode radix cache or decode HiCache")
    if (
        cfg.disaggregation_mode == "prefill"
        and cfg.enable_hierarchical_cache
        and (
            cfg.hicache_storage_backend is not None
            or cfg.hicache_write_policy != "write_back"
        )
    ):
        unsupported.append("prefill HiCache other than L2 write_back")
    if envs.SGLANG_DISAGG_STAGING_BUFFER.get():
        unsupported.append("staging buffers")
    if envs.SGLANG_RUST_SERVER.get():
        unsupported.append("the Rust bootstrap registry")
    if unsupported:
        raise ValueError(
            "--disaggregation-decode-allocation-policy prefill_complete does not "
            "yet support " + ", ".join(unsupported)
        )


def validate_prefill_pull(cfg) -> None:
    """Fail unsupported request-pull topologies before starting workers."""
    if cfg.prefill_pull_router is None:
        return
    from urllib.parse import urlparse

    key = cfg.prefill_pull_router_api_key
    if not key or any(not 0x21 <= ord(char) <= 0x7E for char in key):
        raise ValueError(
            "--prefill-pull-router-api-key must be explicitly set to a nonempty ASCII key without whitespace"
        )

    urls = [
        ("prefill_pull_router", url.strip())
        for url in cfg.prefill_pull_router.split(",")
    ] + [("prefill_pull_worker_url", cfg.prefill_pull_worker_url)]
    for name, value in urls:
        parsed = urlparse(value or "")
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                f"--{name.replace('_', '-')} must be HTTP(S) URLs without credentials, query or fragment"
            )
    for name in ("prefill_pull_max_tokens", "prefill_pull_max_requests"):
        value = getattr(cfg, name)
        if value is None or value <= 0:
            raise ValueError(
                f"--{name.replace('_', '-')} must be explicitly set to a positive integer"
            )
    if cfg.prefill_pull_safety_margin_tokens < 0:
        raise ValueError("--prefill-pull-safety-margin-tokens must be nonnegative")
    if not 1 <= cfg.prefill_pull_concurrent_claims <= 16:
        raise ValueError("--prefill-pull-concurrent-claims must be within 1..16")
    if not 0 <= cfg.prefill_pull_poll_wait_ms <= 30000:
        raise ValueError("--prefill-pull-poll-wait-ms must be within 0..30000")
    unsupported = []
    if cfg.disaggregation_mode != "prefill":
        unsupported.append("modes other than prefill")
    if cfg.disaggregation_decode_allocation_policy != "early":
        unsupported.append("decode allocation other than early")
    if cfg.optimistic_prefill_attempts != 0:
        unsupported.append("optimistic prefill")
    if cfg.dp_size != 1 or cfg.attn_dp_size != 1:
        unsupported.append("DP > 1")
    # DCP shards KV within the TP group, which already agrees on every grant;
    # PP stages and attention CP each own separate rank groups.
    if cfg.pp_size != 1 or cfg.attn_cp_size != 1:
        unsupported.append("PP/CP > 1")
    if cfg.tokenizer_worker_num != 1:
        unsupported.append("multiple tokenizer workers")
    if (
        cfg.grpc_mode
        or cfg.smg_grpc_mode
        or cfg.grpc_port is not None
        or envs.SGLANG_RUST_SERVER.get()
    ):
        unsupported.append("non-Python HTTP frontends")
    if cfg.enable_pd_role_switch or cfg.elastic_ep_backend is not None:
        unsupported.append("runtime topology/role changes")
    if cfg.encoder_only or cfg.language_only:
        unsupported.append("encoder disaggregation")
    # DFLASH draft KV lives in the target's token pages or a per-row ring, so
    # the token and request-row budgets already cover it.
    if (
        cfg.speculative_algorithm not in (None, "DFLASH")
        or cfg.decoupled_spec_role != "null"
    ):
        unsupported.append("speculative decoding other than DFLASH")
    if cfg.dllm_algorithm is not None or cfg.is_embedding:
        unsupported.append("diffusion or embedding models")
    if cfg.enable_hisparse:
        unsupported.append("HiSparse")
    if cfg.warmups is not None:
        unsupported_warmups = set(cfg.warmups.split(",")) - {"prefill_shapes"}
        if unsupported_warmups:
            unsupported.append("custom warmup functions other than prefill_shapes")
    if unsupported:
        raise ValueError(
            "--prefill-pull-router does not yet support " + ", ".join(unsupported)
        )


def validate_final_prefill_pull(server_args: ServerArgs) -> None:
    """Re-check request pull once later hooks have set the final topology.

    DWDP sets `attn_dp_size` and DeepSeek-V4 prefill CP sets `attn_cp_size`
    after `handle_pd_disaggregation` runs its early check.
    """
    validate_prefill_pull(resolving_view(server_args))


def _alias_bootstrap_port_to_api_port(server_args: ServerArgs) -> None:
    """Rust-server prefill serves the KV bootstrap registry on the api listener
    itself, so the resolved bootstrap port must BE the api port — every internal
    consumer (KVManager registration, PrefillBootstrapQueue) reads the resolved
    field and agrees automatically. Decode is untouched: there the field names
    the PREFILL side's bootstrap port and must stay as the operator set it.
    A transfer backend that brings its own bootstrap server keeps the port as
    configured: that server, not the Rust registry, listens there.
    """
    # Lazy: disagg_service pulls in the disaggregation package. Its helper calls
    # disagg_service.get_kv_class, which a transfer backend registered at
    # runtime may rebind.
    from sglang.srt.managers.disagg_service import rust_server_serves_kv_bootstrap

    cfg = resolving_view(server_args)
    if not rust_server_serves_kv_bootstrap(cfg.disaggregation_transfer_backend):
        logger.info(
            "SGLANG_RUST_SERVER: transfer backend %s runs its own KV bootstrap "
            "server; keeping disaggregation_bootstrap_port %d",
            cfg.disaggregation_transfer_backend,
            cfg.disaggregation_bootstrap_port,
        )
        return
    default_port = next(
        f.default
        for f in record_fields(type(server_args))
        if f.name == "disaggregation_bootstrap_port"
    )
    if cfg.disaggregation_bootstrap_port not in (
        default_port,
        cfg.port,
    ):
        raise ValueError(
            "SGLANG_RUST_SERVER serves the PD KV bootstrap registry on the api "
            "port itself; --disaggregation-bootstrap-port "
            f"{cfg.disaggregation_bootstrap_port} conflicts with --port "
            f"{cfg.port}. Drop --disaggregation-bootstrap-port (decode "
            "nodes and the PD router must then target the prefill api port)."
        )
    if cfg.disaggregation_bootstrap_port != cfg.port:
        logger.info(
            "SGLANG_RUST_SERVER: KV bootstrap registry is served on the api "
            "port; disaggregation_bootstrap_port %d -> %d",
            cfg.disaggregation_bootstrap_port,
            cfg.port,
        )
        declare_resolution(
            server_args,
            "_alias_bootstrap_port_to_api_port",
            disaggregation_bootstrap_port=cfg.port,
        )


def handle_encoder_disaggregation(server_args: Any):
    from sglang.srt.arg_groups.model_hook import handle_language_model_only
    from sglang.srt.arg_groups.validation_hook import validate_ib_devices
    from sglang.srt.server_args import resolve_encoder_transfer_backend

    cfg = resolving_view(server_args)
    handle_language_model_only(server_args)
    if cfg.enable_prefix_mm_cache and not cfg.encoder_only:
        raise ValueError(
            "--enable-prefix-mm-cache requires --encoder-only to be enabled"
        )
    if cfg.encoder_only and cfg.language_only:
        raise ValueError("Cannot set --encoder-only and --language-only together")
    if cfg.encoder_only and not cfg.disaggregation_mode == "null":
        raise ValueError(
            "Cannot set --encoder-only and --disaggregation-mode prefill/decode together"
        )

    if cfg.encoder_router_url:
        if not cfg.language_only:
            raise ValueError(
                "--encoder-router-url is only used by --language-only prefill "
                "workers; encoders register with the router via "
                "--encoder-register-urls."
            )
        if len(cfg.encoder_urls) == 0:
            logger.warning(
                "--encoder-router-url is set without --encoder-urls: prefill has "
                "no static encoders to fall back to while the router is unreachable."
            )
    elif cfg.language_only and len(cfg.encoder_urls) == 0:
        logger.info(
            "--language-only is set without --encoder-urls. Encoders are "
            "expected to register dynamically via the "
            "EncoderBootstrapServer."
        )

    # Validate IB devices when mooncake backend is used
    if (
        cfg.disaggregation_transfer_backend == "mooncake"
        and cfg.disaggregation_mode in ("prefill", "decode")
    ) or cfg.encoder_transfer_backend == "mooncake":
        declare_resolution(
            server_args,
            "_handle_encoder_disaggregation",
            disaggregation_ib_device=validate_ib_devices(cfg.disaggregation_ib_device),
        )

    # Validate model type for encoder disaggregation
    hf_config = model_config_of(server_args).hf_config
    model_arch = hf_config.architectures[0]
    if cfg.encoder_transfer_backend == "auto":
        declare_resolution(
            server_args,
            "_handle_encoder_disaggregation",
            encoder_transfer_backend=resolve_encoder_transfer_backend(
                cfg.encoder_transfer_backend, model_arch, cfg.tp_size
            ),
        )
        if cfg.encoder_only or cfg.language_only:
            logger.info(
                "Encoder transfer backend auto-resolved to %s for %s at TP%d.",
                cfg.encoder_transfer_backend,
                model_arch,
                cfg.tp_size,
            )
    if cfg.encoder_router_url and cfg.encoder_transfer_backend != "zmq_to_tokenizer":
        raise ValueError(
            "--encoder-router-url requires --encoder-transfer-backend "
            f"zmq_to_tokenizer, got {cfg.encoder_transfer_backend}."
        )
    if (cfg.encoder_only or cfg.language_only) and model_arch not in [
        "Qwen2VLForConditionalGeneration",
        "Qwen3VLForConditionalGeneration",
        "Qwen2_5_VLForConditionalGeneration",
        "Qwen3VLMoeForConditionalGeneration",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "InternS2PreviewForConditionalGeneration",
        "Qwen3OmniMoeForConditionalGeneration",
        "Qwen2AudioForConditionalGeneration",
        "Qwen2_5OmniForConditionalGeneration",
        "Dots3NoteForCausalLM",
        "KimiVLForConditionalGeneration",
        "KimiK25ForConditionalGeneration",
        "KimiK3ForConditionalGeneration",
        "KimiK31ForConditionalGeneration",
        "MiMoV2ForCausalLM",
        "Glm5NextForConditionalGeneration",
        "MiniMaxM3SparseForConditionalGeneration",
        "MuseSparkForConditionalGeneration",
    ]:
        raise ValueError(
            f"Model type {model_arch} is not supported for encoder disaggregation. "
            f"Supported architectures: Qwen2VL, Qwen3VL, Qwen3.5, InternS2, "
            f"Qwen2Audio, Qwen2.5Omni, Dots3-Note, Kimi, MiMoV2, GLM5Next, MiniMax-M3, MuseSpark."
        )

    from sglang.srt.environ import envs

    epd_local_fallback = bool(
        cfg.epd_enable_local_fallback or envs.SGLANG_EPD_ENABLE_LOCAL_FALLBACK.get()
    )
    if epd_local_fallback and cfg.language_only and not cfg.epd_enable_local_fallback:
        declare_resolution(
            server_args,
            "_handle_encoder_disaggregation",
            epd_enable_local_fallback=True,
        )
    if epd_local_fallback and not cfg.language_only:
        logger.info(
            "--epd-enable-local-fallback / SGLANG_EPD_ENABLE_LOCAL_FALLBACK is ignored "
            "because --language-only is not enabled."
        )

    if (
        model_arch in ("KimiK3ForConditionalGeneration", "KimiK31ForConditionalGeneration")
        and cfg.language_only
        and cfg.enable_adaptive_dispatch_to_encoder
        and not epd_local_fallback
    ):
        raise ValueError(
            "Kimi-K3/K3.1 --language-only omits local vision weights by default; "
            "--enable-adaptive-dispatch-to-encoder requires --epd-enable-local-fallback "
            "(or SGLANG_EPD_ENABLE_LOCAL_FALLBACK=1)."
        )

    if (
        model_arch == "MuseSparkForConditionalGeneration"
        and cfg.language_only
        and cfg.enable_adaptive_dispatch_to_encoder
    ):
        raise ValueError(
            "Muse language-only servers do not load local encoders; "
            "--enable-adaptive-dispatch-to-encoder is not supported."
        )
