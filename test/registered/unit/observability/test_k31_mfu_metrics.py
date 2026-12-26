from __future__ import annotations

import os
import types
import unittest
from unittest import mock

from sglang.srt.observability.perf_metrics import (
    ModelPerfEstimator,
    ParallelTopology,
    PerfEstimate,
    _expected_distinct_experts,
    _sparse_causal_pairs_range,
    format_perf_log_breakdown,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_k31_text_config(
    num_hidden_layers: int = 93,
    kda_layers: list[int] | None = None,
    dsa_layers: list[int] | None = None,
    moe_intermediate_size: int = 2048,
):
    if kda_layers is None or dsa_layers is None:
        if num_hidden_layers == 93:
            # 69 KDA layers + 24 DSA layers (every 4th layer 4..92 plus final layer 93, 1-indexed)
            dsa_layers = [4 * i for i in range(1, 24)] + [93]
            dsa_set = set(dsa_layers)
            kda_layers = [i for i in range(1, 94) if i not in dsa_set]
        else:
            # Truncated config (e.g., 4 layers for 4090 smoke verification:
            # layer 1 & 3 KDA, layer 2 & 4 DSA; layer 0 dense MLP, layers 1..3 MoE)
            dsa_layers = [i for i in range(2, num_hidden_layers + 1, 2)]
            dsa_set = set(dsa_layers)
            kda_layers = [
                i for i in range(1, num_hidden_layers + 1) if i not in dsa_set
            ]

    return types.SimpleNamespace(
        hidden_size=7168,
        intermediate_size=33792,
        vocab_size=163840,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=96,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        mla_use_output_gate=True,
        routed_expert_hidden_size=3584,
        num_experts=896,
        n_routed_experts=896,
        num_experts_per_token=16,
        moe_intermediate_size=moe_intermediate_size,
        num_shared_experts=2,
        first_k_dense_replace=1,
        moe_layer_freq=1,
        linear_attn_config={
            "num_heads": 96,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "use_full_rank_gate": True,
            "kda_layers": kda_layers,
            "full_attn_layers": dsa_layers,
        },
        dsa_config={
            "dsa_layers": dsa_layers,
            "index_topk": 2048,
            "index_num_heads": 32,
            "index_head_dim": 128,
        },
        index_topk=2048,
        index_n_heads=32,
        index_head_dim=128,
    )


def _make_k31_model_config(
    num_hidden_layers: int = 93,
    moe_intermediate_size: int = 2048,
    is_fp4_experts: bool = True,
    quantization: str | None = "compressed-tensors",
    hf_quant_config: dict | None = None,
):
    tc = _make_k31_text_config(
        num_hidden_layers=num_hidden_layers,
        moe_intermediate_size=moe_intermediate_size,
    )
    if hf_quant_config is None and is_fp4_experts:
        hf_quant_config = {
            "quant_method": "compressed-tensors",
            "routed_experts_quant_method": "mxfp4",
        }
    return types.SimpleNamespace(
        hf_config=types.SimpleNamespace(
            architectures=["KimiK31ForConditionalGeneration"],
            text_config=tc,
        ),
        hf_text_config=tc,
        dtype="bfloat16",
        kv_cache_dtype="fp8_e4m3",
        quantization=quantization,
        hf_quant_config=hf_quant_config or {},
        quant_config=None,
        is_fp4_experts=is_fp4_experts,
    )


class TestK31PerfEstimator(CustomTestCase):
    def test_sparse_causal_pairs_exact_piecewise(self):
        # Single sequence starting at prefix=0, extend=10, topk=4:
        # positions 1..4 attend to 1,2,3,4 (sum=10); positions 5..10 attend to 4 each (6*4=24) -> 34
        self.assertEqual(_sparse_causal_pairs_range([0], [10], topk=4), 34)
        # Prefix already >= topk: every query attends to topk keys
        self.assertEqual(
            _sparse_causal_pairs_range([5000], [128], topk=2048), 128 * 2048
        )
        # End <= topk: matches dense causal pairs
        self.assertEqual(
            _sparse_causal_pairs_range([100], [64], topk=2048),
            64 * 100 + 64 * 65 // 2,
        )

    def test_expected_distinct_experts_bounds(self):
        # 1 token * top_k=16 over 112 local experts -> close to 16 (specifically ~14.97)
        val_single = _expected_distinct_experts(112, 16)
        self.assertGreater(val_single, 14.5)
        self.assertLessEqual(val_single, 16.0)
        # Large batch saturates all 112 local experts
        val_large = _expected_distinct_experts(112, 16 * 128)
        self.assertAlmostEqual(val_large, 112.0, places=3)

    def test_full_k31_93_layers_tep8_dcp8_prefill_and_decode(self):
        model_cfg = _make_k31_model_config(
            num_hidden_layers=93, moe_intermediate_size=2048
        )
        topo = ParallelTopology(
            tp_size=8,
            pp_size=1,
            pp_rank=0,
            attn_tp_size=8,
            attn_dp_size=1,
            attn_cp_size=1,
            attn_dcp_size=8,
            moe_ep_size=8,
            moe_tp_size=1,
            kda_head_tp_size=8,
            shared_experts_tp_size=1,
            dense_mlp_tp_size=8,
        )
        est_engine = ModelPerfEstimator(model_cfg, topology=topo, track_components=True)
        self.assertTrue(est_engine.supported)

        # Prefill: 1 sequence of length 8192 (prefix=0)
        batch = types.SimpleNamespace(extend_lens=[8192], prefix_lens=[0])
        prefill = est_engine.estimate_prefill(batch)

        # Multi-precision separation: BF16 (KDA, DSA MLA, dense MLP, MoE proj/shared, unembed),
        # FP8 (DSA Indexer), MXFP4 (92 layers of routed experts).
        self.assertGreater(prefill.flops_bf16, 0.0)
        self.assertGreater(prefill.flops_fp8, 0.0)
        self.assertGreater(prefill.flops_mxfp4, 0.0)
        self.assertAlmostEqual(
            prefill.total_flops,
            prefill.flops_bf16 + prefill.flops_fp8 + prefill.flops_mxfp4,
        )

        # Verify routed MoE MXFP4 FLOPs per GPU on 92 MoE layers:
        # SP-MoE shards rows across attn_tp=8 -> t_moe = 8192 / 8 = 1024 rows/GPU
        # 92 layers * 6 * (1024 * 16) * 3584 * 2048
        expected_routed_flops = 92 * 6.0 * (1024.0 * 16.0) * 3584.0 * 2048.0
        self.assertAlmostEqual(prefill.flops_mxfp4, expected_routed_flops, delta=1.0)

        # Verify weight read bytes are charged 1x per batch (NOT multiplied by 8192 tokens!)
        # K3.1 (~1.1T params across EP8) has ~153 GB weights/GPU + ~48 GB activations +
        # ~27 GB gathered top-k absorbed MLA KV reads = ~228 GB (< 300 GB; old bug > 1,180 TB).
        self.assertLess(prefill.read_bytes, 300e9)
        self.assertGreater(prefill.read_bytes, 140e9)

        # Decode: bs=32 sequences at seq_len=8192, 1 accepted token per sequence
        decode_batch = types.SimpleNamespace(
            seq_lens_cpu=[8192] * 32,
            spec_algorithm=types.SimpleNamespace(is_none=lambda: True),
        )
        decode = est_engine.estimate_decode(decode_batch, num_accepted_tokens=32)
        self.assertGreater(decode.flops_bf16, 0.0)
        self.assertGreater(decode.flops_fp8, 0.0)
        self.assertGreater(decode.flops_mxfp4, 0.0)
        # With 32 tokens / 8 = 4 rows per rank -> 4 * 16 = 64 expert draws over 112 local experts:
        # expected distinct experts ~ 112 * (1 - (111/112)^64) ~ 48.95 (< 64 upper bound, < 112 all experts)
        expected_hits = _expected_distinct_experts(112, 64)
        single_expert_bytes = 3.0 * 3584.0 * 2048.0 * (0.5 + 1.0 / 32.0)
        self.assertAlmostEqual(
            decode.components["moe_routed"].read_bytes,
            92 * expected_hits * single_expert_bytes
            + decode.components["moe_routed"].write_bytes,
            delta=1.0,
        )

    def test_dp_attention_does_not_double_divide_local_tokens(self):
        # Compare TEP8 (attn_dp=1, attn_tp=8, ep=8) vs DEP8 (attn_dp=8, attn_tp=1, ep=8)
        # when each rank has 256 local tokens.
        # In TEP8: SP-MoE shards 256 tokens by attn_tp=8 -> 32 MoE rows/GPU.
        # In DEP8: each DP rank already holds its own 256 local tokens -> 256 MoE rows/GPU.
        model_cfg = _make_k31_model_config(num_hidden_layers=4)
        topo_tep8 = ParallelTopology(
            tp_size=8, attn_tp_size=8, attn_dp_size=1, moe_ep_size=8, kda_head_tp_size=8
        )
        topo_dep8 = ParallelTopology(
            tp_size=8, attn_tp_size=1, attn_dp_size=8, moe_ep_size=8, kda_head_tp_size=1
        )
        est_tep8 = ModelPerfEstimator(
            model_cfg, topology=topo_tep8, track_components=True
        )
        est_dep8 = ModelPerfEstimator(
            model_cfg, topology=topo_dep8, track_components=True
        )

        batch = types.SimpleNamespace(extend_lens=[256], prefix_lens=[0])
        res_tep8 = est_tep8.estimate_prefill(batch)
        res_dep8 = est_dep8.estimate_prefill(batch)

        self.assertAlmostEqual(
            res_dep8.components["moe_routed"].total_flops,
            8.0 * res_tep8.components["moe_routed"].total_flops,
            delta=1.0,
        )

    def test_speculative_decoding_effective_vs_scheduled_flops(self):
        model_cfg = _make_k31_model_config(num_hidden_layers=4)
        topo = ParallelTopology(tp_size=1)
        est = ModelPerfEstimator(
            model_cfg,
            topology=topo,
            track_components=True,
            spec_num_steps=4,  # 1 target + 3 draft = 4 verify tokens/req
        )
        # 2 requests, verify width = 4 -> 8 scheduled tokens, but only 4 accepted tokens (50% accept)
        batch = types.SimpleNamespace(
            seq_lens_cpu=[1024, 1024],
            spec_algorithm=types.SimpleNamespace(is_none=lambda: False),
        )
        res = est.estimate_decode(batch, num_accepted_tokens=4)
        self.assertAlmostEqual(
            res.total_flops, 0.5 * res.scheduled_flops_total, delta=1.0
        )
        # Memory reads still reflect the full 8-token verify forward pass
        res_full_accept = est.estimate_decode(batch, num_accepted_tokens=8)
        self.assertAlmostEqual(res.read_bytes, res_full_accept.read_bytes, delta=1.0)

    def test_unsupported_quantization_disables_cleanly(self):
        bad_cfg = _make_k31_model_config(
            num_hidden_layers=4,
            is_fp4_experts=False,
            quantization="exl2_custom_unknown",
            hf_quant_config={"quant_method": "exl2_custom_unknown"},
        )
        with self.assertLogs(
            "sglang.srt.observability.perf_metrics", level="WARNING"
        ) as cm:
            est = ModelPerfEstimator(bad_cfg, topology=ParallelTopology(tp_size=1))
        self.assertFalse(est.supported)
        self.assertTrue(
            any("Disabling MFU performance estimation" in m for m in cm.output)
        )
        out = est.estimate_prefill(
            types.SimpleNamespace(extend_lens=[128], prefix_lens=[0])
        )
        self.assertEqual(out.total_flops, 0.0)

    def test_format_perf_log_breakdown_includes_precision_and_fwd_active(self):
        est = PerfEstimate(
            flops_bf16=2e12,
            flops_fp8=1e12,
            flops_mxfp4=5e12,
            read_bytes=4e9,
            write_bytes=1e9,
            components={},
        )
        est.add_component("kda", flops_bf16=1e12, read_bytes=1e9, write_bytes=0.5e9)
        line = format_perf_log_breakdown(
            est, elapsed_s=0.1, fwd_gpu_s=0.05, include_components=True
        )
        self.assertIn("est. TFLOPS/s (per GPU): 90.00", line)
        self.assertIn("bf16: 30.00, fp8: 10.00, mxfp4: 50.00", line)
        self.assertIn("fwd-active TFLOPS/s (per GPU): 180.00", line)
        self.assertIn("breakdown=[kda=", line)

    def test_truncated_4_layer_k31_4090_smoke_config(self):
        # 4-layer K3.1 dummy config for single-GPU RTX 4090 verification:
        # layer 0: KDA + Dense MLP; layer 1: DSA + MoE; layer 2: KDA + MoE; layer 3: DSA + MoE
        model_cfg = _make_k31_model_config(
            num_hidden_layers=4, moe_intermediate_size=2048
        )
        topo = ParallelTopology(tp_size=1)
        est = ModelPerfEstimator(model_cfg, topology=topo, track_components=True)
        self.assertTrue(est.supported)

        # 4096-token prefill (> index_topk=2048) exercises FP8 indexer scoring as well as BF16 & MXFP4
        prefill = est.estimate_prefill(
            types.SimpleNamespace(extend_lens=[4096], prefix_lens=[0])
        )
        self.assertGreater(prefill.flops_bf16, 0.0)
        self.assertGreater(prefill.flops_fp8, 0.0)
        self.assertGreater(prefill.flops_mxfp4, 0.0)
        self.assertEqual(
            set(k for k, v in prefill.components.items() if v.total_flops > 0),
            {
                "kda",
                "dsa_mla",
                "dsa_indexer",
                "dense_mlp",
                "moe_proj",
                "moe_shared",
                "moe_routed",
                "unembed",
            },
        )

    def test_parallel_tuning_flags_dcp_qrep_dp_lm_head_cp_decode_and_dense_tp(self):
        model_cfg = _make_k31_model_config(
            num_hidden_layers=4, moe_intermediate_size=2048
        )

        # 1) dcp_replicate_q_proj: increases decode dsa_mla FLOPs (q_b + w_kc replicated across DCP),
        #    while leaving prefill FLOPs unchanged.
        topo_dcp_base = ParallelTopology(
            tp_size=8,
            attn_tp_size=8,
            attn_dcp_size=8,
            moe_ep_size=8,
            kda_head_tp_size=8,
            dcp_replicate_q_proj=False,
        )
        topo_dcp_qrep = ParallelTopology(
            tp_size=8,
            attn_tp_size=8,
            attn_dcp_size=8,
            moe_ep_size=8,
            kda_head_tp_size=8,
            dcp_replicate_q_proj=True,
        )
        est_base = ModelPerfEstimator(
            model_cfg, topology=topo_dcp_base, track_components=True
        )
        est_qrep = ModelPerfEstimator(
            model_cfg, topology=topo_dcp_qrep, track_components=True
        )

        pf_batch = types.SimpleNamespace(extend_lens=[512], prefix_lens=[0])
        self.assertAlmostEqual(
            est_base.estimate_prefill(pf_batch).components["dsa_mla"].total_flops,
            est_qrep.estimate_prefill(pf_batch).components["dsa_mla"].total_flops,
            delta=1.0,
        )
        dec_batch = types.SimpleNamespace(
            seq_lens_cpu=[2048] * 4,
            spec_algorithm=types.SimpleNamespace(is_none=lambda: True),
        )
        dec_base = est_base.estimate_decode(dec_batch, num_accepted_tokens=4)
        dec_qrep = est_qrep.estimate_decode(dec_batch, num_accepted_tokens=4)
        # 2 DSA layers in 4-layer config, 4 tokens, local_q_heads = 96/8 = 12, extra_mult = (8 - 1) = 7:
        # extra q_b: 2 * 1536 * (12 * 7) * (128 + 64) per layer per tok
        # extra w_kc: 2 * 512 * (12 * 7) * 128 per layer per tok
        expected_extra_qrep = (
            2
            * 4
            * (2.0 * 1536.0 * 12.0 * 7.0 * 192.0 + 2.0 * 512.0 * 12.0 * 7.0 * 128.0)
        )
        self.assertAlmostEqual(
            dec_qrep.components["dsa_mla"].total_flops
            - dec_base.components["dsa_mla"].total_flops,
            expected_extra_qrep,
            delta=1.0,
        )

        # 2) enable_dp_lm_head (K3.1-Pro prod Decode: TP32, DPA4 -> attn_tp=8):
        #    Per-GPU unembed FLOPs are conserved (enable_dp_lm_head=False gathers across
        #    4 DP groups against V/32 weights; enable_dp_lm_head=True runs local rows
        #    against V/8 weights), while weight read bytes are ~4x larger with dp_lm_head.
        topo_lm_tp = ParallelTopology(
            tp_size=32,
            attn_tp_size=8,
            attn_dp_size=4,
            attn_dcp_size=8,
            moe_ep_size=32,
            kda_head_tp_size=8,
            enable_dp_lm_head=False,
        )
        topo_lm_dp = ParallelTopology(
            tp_size=32,
            attn_tp_size=8,
            attn_dp_size=4,
            attn_dcp_size=8,
            moe_ep_size=32,
            kda_head_tp_size=8,
            enable_dp_lm_head=True,
        )
        est_lm_tp = ModelPerfEstimator(
            model_cfg, topology=topo_lm_tp, track_components=True
        )
        est_lm_dp = ModelPerfEstimator(
            model_cfg, topology=topo_lm_dp, track_components=True
        )
        dec_lm_tp = est_lm_tp.estimate_decode(dec_batch, 4).components["unembed"]
        dec_lm_dp = est_lm_dp.estimate_decode(dec_batch, 4).components["unembed"]
        self.assertAlmostEqual(dec_lm_dp.total_flops, dec_lm_tp.total_flops, delta=1.0)
        self.assertGreater(dec_lm_dp.read_bytes, 3.9 * dec_lm_tp.read_bytes)

        # 3) enable_cp_decode_attn_tp: slices head-sharded linears & core attention in decode,
        #    while keeping prefill unchanged.
        topo_cp_off = ParallelTopology(
            tp_size=4,
            attn_tp_size=1,
            attn_cp_size=4,
            moe_ep_size=4,
            kda_head_tp_size=4,
            enable_cp_decode_attn_tp=False,
        )
        topo_cp_on = ParallelTopology(
            tp_size=4,
            attn_tp_size=1,
            attn_cp_size=4,
            moe_ep_size=4,
            kda_head_tp_size=4,
            enable_cp_decode_attn_tp=True,
        )
        est_cp_off = ModelPerfEstimator(
            model_cfg, topology=topo_cp_off, track_components=True
        )
        est_cp_on = ModelPerfEstimator(
            model_cfg, topology=topo_cp_on, track_components=True
        )
        self.assertAlmostEqual(
            est_cp_off.estimate_prefill(pf_batch).components["dsa_mla"].total_flops,
            est_cp_on.estimate_prefill(pf_batch).components["dsa_mla"].total_flops,
            delta=1.0,
        )
        self.assertLess(
            est_cp_on.estimate_decode(dec_batch, 4).components["dsa_mla"].total_flops,
            est_cp_off.estimate_decode(dec_batch, 4).components["dsa_mla"].total_flops,
        )

        # 4) moe_dense_tp_size overrides Layer 0 dense_mlp TP width.
        topo_dense_tp8 = ParallelTopology(
            tp_size=8, dense_mlp_tp_size=8, moe_dense_tp_size=None
        )
        topo_dense_tp2 = ParallelTopology(
            tp_size=8, dense_mlp_tp_size=8, moe_dense_tp_size=2
        )
        est_d8 = ModelPerfEstimator(
            model_cfg, topology=topo_dense_tp8, track_components=True
        )
        est_d2 = ModelPerfEstimator(
            model_cfg, topology=topo_dense_tp2, track_components=True
        )
        self.assertAlmostEqual(
            est_d2.estimate_prefill(pf_batch).components["dense_mlp"].total_flops,
            4.0 * est_d8.estimate_prefill(pf_batch).components["dense_mlp"].total_flops,
            delta=1.0,
        )

    def test_mamba_ssm_dtype_from_runtime_exec_and_skip_topk_indexer(self):
        model_cfg = _make_k31_model_config(num_hidden_layers=4)
        topo = ParallelTopology(tp_size=1)

        with get_context().override_server_args(mamba_ssm_dtype="bfloat16"):
            est_bf16 = ModelPerfEstimator(
                model_cfg, topology=topo, track_components=True
            )
        with get_context().override_server_args(mamba_ssm_dtype="float32"):
            est_fp32 = ModelPerfEstimator(
                model_cfg, topology=topo, track_components=True
            )

        self.assertEqual(est_bf16.mamba_ssm_dtype, "bfloat16")
        self.assertEqual(est_bf16.mamba_ssm_bytes, 2.0)
        self.assertEqual(est_fp32.mamba_ssm_dtype, "float32")
        self.assertEqual(est_fp32.mamba_ssm_bytes, 4.0)

        # KDA theoretical FLOPs are invariant to SSM storage dtype, while state R/W bytes halve
        pf_batch = types.SimpleNamespace(extend_lens=[128], prefix_lens=[0])
        res_bf16 = est_bf16.estimate_prefill(pf_batch)
        res_fp32 = est_fp32.estimate_prefill(pf_batch)
        self.assertAlmostEqual(
            res_bf16.components["kda"].total_flops,
            res_fp32.components["kda"].total_flops,
            delta=1.0,
        )
        self.assertLess(
            res_bf16.components["kda"].write_bytes,
            res_fp32.components["kda"].write_bytes,
        )

        # Shared / skip_topk DSA indexer layer skips FP8 indexer FLOPs cleanly
        skip_cfg = _make_k31_model_config(num_hidden_layers=4)
        # In 4-layer config, layer_idx=1 and layer_idx=3 are DSA; mark layer_idx=3 as 'S' (skip_topk)
        skip_cfg.hf_text_config.index_topk_pattern = "NNNS"
        est_skip = ModelPerfEstimator(skip_cfg, topology=topo, track_components=True)
        self.assertEqual(est_skip.dsa_layers_count, 2)
        self.assertEqual(est_skip.dsa_idx_layers_count, 1)
        res_skip = est_skip.estimate_prefill(pf_batch)
        self.assertAlmostEqual(
            res_skip.components["dsa_indexer"].total_flops,
            0.5 * res_fp32.components["dsa_indexer"].total_flops,
            delta=1.0,
        )

    def test_nested_text_config_mxfp4_pack_quantized_detection(self):
        # Matches real Kimi-K3.1-Pro/config.json where quantization_config lives
        # under text_config and declares format="mxfp4-pack-quantized".
        tc = _make_k31_text_config(num_hidden_layers=4, moe_intermediate_size=3072)
        tc.quantization_config = {
            "quant_method": "compressed-tensors",
            "format": "mxfp4-pack-quantized",
        }
        mc = types.SimpleNamespace(
            hf_config=types.SimpleNamespace(
                architectures=["KimiK31ForConditionalGeneration"],
                text_config=tc,
            ),
            hf_text_config=tc,
            dtype="bfloat16",
            kv_cache_dtype="fp8_e4m3",
            quantization=None,
            hf_quant_config={},
            quant_config=None,
            is_fp4_experts=False,
        )
        est = ModelPerfEstimator(
            mc,
            topology=ParallelTopology(
                tp_size=8, attn_tp_size=8, moe_ep_size=8, kda_head_tp_size=8
            ),
            track_components=True,
        )
        self.assertTrue(est.supported)
        self.assertEqual(est.expert_precision, "mxfp4")
        self.assertAlmostEqual(est.expert_weight_bytes, 0.5 + 1.0 / 32.0)
        pf = est.estimate_prefill(
            types.SimpleNamespace(extend_lens=[128], prefix_lens=[0])
        )
        self.assertGreater(pf.flops_mxfp4, 0.0)

    def test_moonvit3d_vision_component_pd_multimodal_and_precomputed_skip(self):
        mc = _make_k31_model_config(num_hidden_layers=93, moe_intermediate_size=3072)
        mc.hf_config.vision_config = types.SimpleNamespace(
            vt_num_hidden_layers=27,
            vt_hidden_size=1152,
            vt_intermediate_size=4304,
            vt_num_attention_heads=16,
            patch_size=14,
            merge_kernel_size=(2, 2),
            merge_type="sd2_tpool",
            text_hidden_size=7168,
        )
        topo = ParallelTopology(
            tp_size=8,
            pp_size=1,
            pp_rank=0,
            attn_tp_size=8,
            moe_ep_size=8,
            kda_head_tp_size=8,
        )
        est = ModelPerfEstimator(mc, topology=topo, track_components=True)
        self.assertTrue(est.vision_enabled)

        # 1. Pure text batch -> zero vision FLOPs
        text_only = est.estimate_prefill(
            types.SimpleNamespace(
                extend_lens=[512], prefix_lens=[0], multimodal_inputs=[None]
            )
        )
        self.assertNotIn("vision", text_only.components)

        # 2. Multi-frame video item (t=8, h=32, w=32 -> 8192 patches, 256 merged tokens)
        #    active in chunk [0, 512)
        vid_item = types.SimpleNamespace(
            modality="Modality.VIDEO",
            offsets=[(10, 265)],
            precomputed_embeddings=None,
            identity=b"vid-1",
            model_specific_data={"image_grid_thw": [[8, 32, 32]]},
        )
        mm_batch = types.SimpleNamespace(
            extend_lens=[512],
            prefix_lens=[0],
            multimodal_inputs=[types.SimpleNamespace(mm_items=[vid_item])],
        )
        mm_pf = est.estimate_prefill(mm_batch)
        self.assertIn("vision", mm_pf.components)
        vis_flops = mm_pf.components["vision"].total_flops
        # Exact manual check:
        # patch_embed=3*196*1152, enc_lin=27*(4*1152^2 + 2*1152*4304)
        # tower = 8192*2*(patch_embed+enc_lin) + 27*4*8192^2*1152; vision-DP8 -> /8
        # projector (replicated) = 256*2*(4608^2 + 4608*7168)
        patch_embed = 3 * 14 * 14 * 1152
        enc_lin = 27 * (4 * 1152 * 1152 + 2 * 1152 * 4304)
        expected_tower = 8192 * 2 * (patch_embed + enc_lin) + 27 * 4 * (8192**2) * 1152
        expected_proj = 256 * 2 * (4608 * 4608 + 4608 * 7168)
        expected_vis = expected_tower / 8.0 + expected_proj
        self.assertAlmostEqual(vis_flops, expected_vis, delta=1.0)
        self.assertAlmostEqual(
            mm_pf.total_flops - text_only.total_flops, expected_vis, delta=1.0
        )

        # 3. Second chunk [512, 1024) does not overlap offsets (10, 265) -> vision skipped
        chunk2 = est.estimate_prefill(
            types.SimpleNamespace(
                extend_lens=[512],
                prefix_lens=[512],
                multimodal_inputs=[types.SimpleNamespace(mm_items=[vid_item])],
            )
        )
        self.assertNotIn("vision", chunk2.components)

        # 4. Precomputed embeddings (EPD Encoder transfer) -> vision skipped
        precomp_item = types.SimpleNamespace(
            modality="Modality.IMAGE",
            offsets=[(10, 265)],
            precomputed_embeddings=object(),
            identity=b"img-precomp",
            model_specific_data={"image_grid_thw": [[1, 32, 32]]},
        )
        precomp_pf = est.estimate_prefill(
            types.SimpleNamespace(
                extend_lens=[512],
                prefix_lens=[0],
                multimodal_inputs=[types.SimpleNamespace(mm_items=[precomp_item])],
            )
        )
        self.assertNotIn("vision", precomp_pf.components)

        # 5. Identical identity duplicated in same batch -> counted once (batch dedup)
        dedup_pf = est.estimate_prefill(
            types.SimpleNamespace(
                extend_lens=[512, 512],
                prefix_lens=[0, 0],
                multimodal_inputs=[
                    types.SimpleNamespace(mm_items=[vid_item]),
                    types.SimpleNamespace(mm_items=[vid_item]),
                ],
            )
        )
        self.assertAlmostEqual(
            dedup_pf.components["vision"].total_flops, expected_vis, delta=1.0
        )

    def test_prod_topologies_pcp8_dpa4_dep64_and_encoder_only(self):
        mc = _make_k31_model_config(num_hidden_layers=93, moe_intermediate_size=3072)
        mc.hf_config.vision_config = types.SimpleNamespace(
            vt_num_hidden_layers=27,
            vt_hidden_size=1152,
            vt_intermediate_size=4304,
            vt_num_attention_heads=16,
            patch_size=14,
            merge_kernel_size=(2, 2),
            merge_type="sd2_tpool",
            text_hidden_size=7168,
        )
        pf_batch = types.SimpleNamespace(extend_lens=[4096], prefix_lens=[0])
        dec_batch = types.SimpleNamespace(
            seq_lens_cpu=[4096] * 4,
            spec_algorithm=types.SimpleNamespace(is_none=lambda: True),
        )

        # 1) PCP8 (TP8, EP8, PCP8, attn_tp=1) vs TP8 (TP8, EP8, DCP8, attn_tp=8):
        #    On full un-CP-sliced extend_lens=[4096], KDA, Dense MLP, MoE, and DSA core
        #    attention must conserve identical per-GPU FLOPs (no 8x CP overcount);
        #    DSA replicated q_a/kv_a & indexer projections are 8x smaller per GPU under PCP8.
        topo_tp8 = ParallelTopology(
            tp_size=8,
            attn_tp_size=8,
            attn_dp_size=1,
            attn_cp_size=1,
            attn_dcp_size=8,
            moe_ep_size=8,
            kda_head_tp_size=8,
            dense_mlp_tp_size=8,
        )
        topo_pcp8 = ParallelTopology(
            tp_size=8,
            attn_tp_size=1,
            attn_dp_size=1,
            attn_cp_size=8,
            attn_dcp_size=1,
            moe_ep_size=8,
            kda_head_tp_size=8,
            dense_mlp_tp_size=8,
        )
        pf_tp8 = ModelPerfEstimator(
            mc, topology=topo_tp8, track_components=True
        ).estimate_prefill(pf_batch)
        pf_pcp8 = ModelPerfEstimator(
            mc, topology=topo_pcp8, track_components=True
        ).estimate_prefill(pf_batch)
        for comp in ("kda", "dense_mlp", "moe_proj", "moe_shared", "moe_routed"):
            self.assertAlmostEqual(
                pf_pcp8.components[comp].total_flops,
                pf_tp8.components[comp].total_flops,
                delta=1.0,
                msg=f"PCP8 vs TP8 mismatch on {comp}",
            )
        # Under PCP8, q_a/kv_a and indexer projections are sharded over 8 CP ranks instead of replicated
        self.assertLess(
            pf_pcp8.components["dsa_mla"].total_flops,
            pf_tp8.components["dsa_mla"].total_flops,
        )
        self.assertLess(
            pf_pcp8.components["dsa_indexer"].total_flops,
            pf_tp8.components["dsa_indexer"].total_flops,
        )

        # 2) GB300 Prod D (TP32, EP32, DPA4, attn_tp=8) & DEP64 (TP64, EP64, DP64, attn_tp=1):
        #    Layer 0 Dense MLP gathers across DP groups when dense_mlp_tp_size == tp_size,
        #    conserving per-GPU FLOPs identically to single-DP TP8 / TP1!
        topo_gb300_d = ParallelTopology(
            tp_size=32,
            attn_tp_size=8,
            attn_dp_size=4,
            attn_dcp_size=8,
            moe_ep_size=32,
            kda_head_tp_size=8,
            dense_mlp_tp_size=32,
            enable_dp_lm_head=True,
        )
        topo_dep64 = ParallelTopology(
            tp_size=64,
            attn_tp_size=1,
            attn_dp_size=64,
            attn_dcp_size=1,
            moe_ep_size=64,
            kda_head_tp_size=1,
            dense_mlp_tp_size=64,
            enable_dp_lm_head=False,
        )
        dec_tp8 = ModelPerfEstimator(
            mc, topology=topo_tp8, track_components=True
        ).estimate_decode(dec_batch, 4)
        dec_gb300 = ModelPerfEstimator(
            mc, topology=topo_gb300_d, track_components=True
        ).estimate_decode(dec_batch, 4)
        dec_dep64 = ModelPerfEstimator(
            mc, topology=topo_dep64, track_components=True
        ).estimate_decode(dec_batch, 4)
        # GB300 D has same attn_tp=8 as TP8 -> identical per-GPU Dense MLP & Unembed FLOPs!
        self.assertAlmostEqual(
            dec_gb300.components["dense_mlp"].total_flops,
            dec_tp8.components["dense_mlp"].total_flops,
            delta=1.0,
        )
        self.assertAlmostEqual(
            dec_gb300.components["unembed"].total_flops,
            dec_tp8.components["unembed"].total_flops,
            delta=1.0,
        )
        # DEP64 has attn_tp=1 (each GPU serves 4 full tokens) -> 8x per-GPU Dense MLP & Unembed FLOPs vs attn_tp=8
        self.assertAlmostEqual(
            dec_dep64.components["dense_mlp"].total_flops,
            8.0 * dec_tp8.components["dense_mlp"].total_flops,
            delta=1.0,
        )
        self.assertAlmostEqual(
            dec_dep64.components["unembed"].total_flops,
            8.0 * dec_tp8.components["unembed"].total_flops,
            delta=1.0,
        )

        # 3) EPD standalone Encoder (--encoder-only --tp-size 1 --dp-size 8):
        #    Skips all language layers, emits only `vision` component FLOPs.
        mc_enc = _make_k31_model_config(
            num_hidden_layers=93, moe_intermediate_size=3072
        )
        mc_enc.hf_config.encoder_only = True
        mc_enc.hf_config.vision_config = mc.hf_config.vision_config
        est_enc = ModelPerfEstimator(
            mc_enc,
            topology=ParallelTopology(tp_size=1, attn_tp_size=1, attn_dp_size=8),
            track_components=True,
        )
        self.assertTrue(est_enc.supported)
        self.assertTrue(est_enc.is_encoder_only)
        self.assertEqual(est_enc.moe_layers_count, 0)
        self.assertEqual(est_enc.dsa_layers_count, 0)
        img_item = types.SimpleNamespace(
            modality="Modality.IMAGE",
            offsets=[(0, 255)],
            precomputed_embeddings=None,
            identity=b"enc-img-1",
            model_specific_data={"image_grid_thw": [[1, 32, 32]]},
        )
        enc_pf = est_enc.estimate_prefill(
            types.SimpleNamespace(
                extend_lens=[256],
                prefix_lens=[0],
                multimodal_inputs=[types.SimpleNamespace(mm_items=[img_item])],
            )
        )
        self.assertEqual(set(enc_pf.components.keys()), {"vision"})
        self.assertGreater(enc_pf.components["vision"].total_flops, 0.0)

    def test_dsa_prefill_mha_vs_absorbed_mla_dispatch(self):
        mc = _make_k31_model_config(num_hidden_layers=4, moe_intermediate_size=2048)
        topo_mha = ParallelTopology(
            tp_size=1, attn_tp_size=1, attn_cp_size=1, attn_dcp_size=1, moe_ep_size=1
        )
        # 1) Short context (L=1024 <= 2048), dcp=1, cp=1, SM90/SM100 -> unabsorbed MHA
        #    Same batch on SM89 (device_supports_mha=False) -> absorbed MLA (~3.4x core attn)
        est_sm100 = ModelPerfEstimator(
            mc,
            topology=topo_mha,
            track_components=True,
            dsa_prefill_device_supports_mha=True,
            dsa_prefill_mha_kv_threshold=2048,
        )
        est_sm89 = ModelPerfEstimator(
            mc,
            topology=topo_mha,
            track_components=True,
            dsa_prefill_device_supports_mha=False,
            dsa_prefill_mha_kv_threshold=2048,
        )
        short_batch = types.SimpleNamespace(extend_lens=[1024], prefix_lens=[0])
        pf_mha = (
            est_sm100.estimate_prefill(short_batch).components["dsa_mla"].total_flops
        )
        pf_mla = (
            est_sm89.estimate_prefill(short_batch).components["dsa_mla"].total_flops
        )
        # Both share identical proj_flops; difference is (absorbed MLA kv_b + core) - (MHA kv_b + core).
        # Here attended_kv == 1024 == num_tokens, so kv_b_flops are identical and delta is purely core:
        # 2 DSA layers * 2 * 96 heads * (1024*1025/2) pairs * ((2*512+64) - (128+64+128))
        pairs_1024 = 1024 * 1025 // 2
        expected_core_delta = 2 * 2.0 * 96.0 * pairs_1024 * (1088.0 - 320.0)
        self.assertAlmostEqual(pf_mla - pf_mha, expected_core_delta, delta=1.0)

        # 2) Long context (L=4096 > 2048) forces absorbed MLA even on SM100
        long_batch = types.SimpleNamespace(extend_lens=[4096], prefix_lens=[0])
        self.assertAlmostEqual(
            est_sm100.estimate_prefill(long_batch).components["dsa_mla"].total_flops,
            est_sm89.estimate_prefill(long_batch).components["dsa_mla"].total_flops,
            delta=1.0,
        )

        # 3) DCP > 1 forces absorbed MLA even for short sequences (L=512 <= 2048)
        topo_dcp8 = ParallelTopology(
            tp_size=8,
            attn_tp_size=8,
            attn_dcp_size=8,
            moe_ep_size=8,
            kda_head_tp_size=8,
        )
        est_dcp8_sm100 = ModelPerfEstimator(
            mc,
            topology=topo_dcp8,
            track_components=True,
            dsa_prefill_device_supports_mha=True,
        )
        est_dcp8_sm89 = ModelPerfEstimator(
            mc,
            topology=topo_dcp8,
            track_components=True,
            dsa_prefill_device_supports_mha=False,
        )
        tiny_batch = types.SimpleNamespace(extend_lens=[512], prefix_lens=[0])
        self.assertAlmostEqual(
            est_dcp8_sm100.estimate_prefill(tiny_batch)
            .components["dsa_mla"]
            .total_flops,
            est_dcp8_sm89.estimate_prefill(tiny_batch)
            .components["dsa_mla"]
            .total_flops,
            delta=1.0,
        )

    def test_decode_dsa_indexer_precision_dcp_sharding_and_full_context_bandwidth(self):
        mc = _make_k31_model_config(num_hidden_layers=93, moe_intermediate_size=2048)
        topo_dcp1 = ParallelTopology(
            tp_size=8,
            attn_tp_size=8,
            attn_dcp_size=1,
            moe_ep_size=8,
            kda_head_tp_size=8,
        )
        topo_dcp8 = ParallelTopology(
            tp_size=8,
            attn_tp_size=8,
            attn_dcp_size=8,
            moe_ep_size=8,
            kda_head_tp_size=8,
        )
        est_dcp1 = ModelPerfEstimator(mc, topology=topo_dcp1, track_components=True)
        est_dcp8 = ModelPerfEstimator(mc, topology=topo_dcp8, track_components=True)
        self.assertFalse(est_dcp1.dsa_shards_index_k)
        self.assertTrue(est_dcp8.dsa_shards_index_k)

        dec_4k = types.SimpleNamespace(
            seq_lens_cpu=[4096],
            spec_algorithm=types.SimpleNamespace(is_none=lambda: True),
        )
        dec_128k = types.SimpleNamespace(
            seq_lens_cpu=[131072],
            spec_algorithm=types.SimpleNamespace(is_none=lambda: True),
        )
        res_4k_dcp1 = est_dcp1.estimate_decode(dec_4k, num_accepted_tokens=1)
        res_4k_dcp8 = est_dcp8.estimate_decode(dec_4k, num_accepted_tokens=1)
        res_128k_dcp8 = est_dcp8.estimate_decode(dec_128k, num_accepted_tokens=1)

        # 1) Indexer linear projections are billed to BF16, while MQA scoring is billed to FP8
        idx_4k_dcp8 = res_4k_dcp8.components["dsa_indexer"]
        self.assertGreater(idx_4k_dcp8.flops_bf16, 0.0)
        self.assertGreater(idx_4k_dcp8.flops_fp8, 0.0)
        n_idx_layers = est_dcp8.dsa_idx_layers_count
        self.assertEqual(n_idx_layers, 24)
        self.assertEqual(est_dcp8.dsa_layers_count, 24)
        expected_idx_proj = (
            n_idx_layers
            * 2.0
            * (1536.0 * 32.0 * 128.0 + 7168.0 * 128.0 + 7168.0 * 32.0)
        )
        self.assertAlmostEqual(idx_4k_dcp8.flops_bf16, expected_idx_proj, delta=1.0)

        # 2) Under DCP8, K3.1 shards index-K by token -> 8x lower decode FP8 scoring FLOPs vs DCP1
        self.assertAlmostEqual(
            res_4k_dcp1.components["dsa_indexer"].flops_fp8,
            8.0 * idx_4k_dcp8.flops_fp8,
            delta=1.0,
        )

        # 3) Full-context index-K scan (132 B/row = 128 B FP8 + 4 B FP32 scale):
        #    128K decode reads strictly more bytes than 4K decode, while MLA KV reads
        #    (656 B/row = 512 B FP8 NoPE + 16 B scales + 128 B BF16 RoPE) remain constant.
        self.assertAlmostEqual(est_dcp8.dsa_kv_bytes_per_tok_all_layers, 24 * 656.0)
        self.assertAlmostEqual(est_dcp8.dsa_idx_k_bytes_per_tok_all_layers, 24 * 132.0)
        self.assertAlmostEqual(
            res_128k_dcp8.components["dsa_mla"].read_bytes,
            res_4k_dcp8.components["dsa_mla"].read_bytes,
            delta=1.0,
        )
        expected_idx_k_delta = float(n_idx_layers) * float(131072 - 4096) * 132.0 / 8.0
        self.assertAlmostEqual(
            res_128k_dcp8.components["dsa_indexer"].read_bytes - idx_4k_dcp8.read_bytes,
            expected_idx_k_delta,
            delta=1.0,
        )

    def test_mxfp4_equiv_bf16_w4a8_weight_and_e8m0_scale_bytes(self):
        # MXFP4 executes as W4A8 (MXFP8xMXFP4) on Blackwell -> 2x BF16 (0.5 equiv weight)
        est = PerfEstimate(flops_bf16=10.0, flops_fp8=20.0, flops_mxfp4=40.0)
        self.assertAlmostEqual(
            est.equiv_bf16_flops, 10.0 * 1.0 + 20.0 * 0.5 + 40.0 * 0.5
        )

    def test_moe_non_ep_a2a_row_sharding_and_shared_experts_tp(self):
        mc = _make_k31_model_config(num_hidden_layers=4, moe_intermediate_size=2048)
        pf_batch = types.SimpleNamespace(extend_lens=[256], prefix_lens=[0])

        # EP-A2A TEP8 (SP-MoE row-sharded by attn_tp=8, shared_experts replicated TP1)
        topo_a2a = ParallelTopology(
            tp_size=8,
            attn_tp_size=8,
            moe_ep_size=8,
            moe_tp_size=1,
            kda_head_tp_size=8,
            shared_experts_tp_size=1,
            uses_ep_a2a=True,
        )
        # Pure TP8 without EP-A2A (no SP row-sharding; shared_experts sharded by tp=8, routed by moe_tp=8)
        topo_tp8_no_ep = ParallelTopology(
            tp_size=8,
            attn_tp_size=8,
            moe_ep_size=1,
            moe_tp_size=8,
            kda_head_tp_size=8,
            uses_ep_a2a=False,
        )
        # Non-A2A EP8 (no SP row-sharding; shared_experts sharded by tp=8, routed by ep=8)
        topo_ep8_no_a2a = ParallelTopology(
            tp_size=8,
            attn_tp_size=8,
            moe_ep_size=8,
            moe_tp_size=1,
            kda_head_tp_size=8,
            uses_ep_a2a=False,
        )

        est_a2a = ModelPerfEstimator(mc, topology=topo_a2a, track_components=True)
        est_tp8 = ModelPerfEstimator(mc, topology=topo_tp8_no_ep, track_components=True)
        est_ep8_no_a2a = ModelPerfEstimator(
            mc, topology=topo_ep8_no_a2a, track_components=True
        )

        self.assertTrue(est_a2a.moe_shards_rows)
        self.assertFalse(est_tp8.moe_shards_rows)
        self.assertFalse(est_ep8_no_a2a.moe_shards_rows)

        res_a2a = est_a2a.estimate_prefill(pf_batch)
        res_tp8 = est_tp8.estimate_prefill(pf_batch)
        res_ep8_no_a2a = est_ep8_no_a2a.estimate_prefill(pf_batch)

        # Shared experts & routed experts conserve identical per-GPU FLOPs across all 3 TP=8 configs
        for other in (res_tp8, res_ep8_no_a2a):
            self.assertAlmostEqual(
                other.components["moe_shared"].total_flops,
                res_a2a.components["moe_shared"].total_flops,
                delta=1.0,
            )
            self.assertAlmostEqual(
                other.components["moe_routed"].total_flops,
                res_a2a.components["moe_routed"].total_flops,
                delta=1.0,
            )
            # Replicated moe_proj runs on all 256 rows without SP row-sharding (8x per-GPU vs SP-MoE)
            self.assertAlmostEqual(
                other.components["moe_proj"].total_flops,
                8.0 * res_a2a.components["moe_proj"].total_flops,
                delta=1.0,
            )

    def test_pp_layer_range_matches_sglang_get_pp_indices(self):
        # 93 layers with PP2: remainder goes to LAST rank -> [0, 46) and [46, 93)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_PP_LAYER_PARTITION", None)
            self.assertEqual(
                ModelPerfEstimator._infer_pp_layer_range(93, 2, 0), (0, 46)
            )
            self.assertEqual(
                ModelPerfEstimator._infer_pp_layer_range(93, 2, 1), (46, 93)
            )
            # PP4: [0, 23), [23, 46), [46, 69), [69, 93)
            self.assertEqual(
                ModelPerfEstimator._infer_pp_layer_range(93, 4, 0), (0, 23)
            )
            self.assertEqual(
                ModelPerfEstimator._infer_pp_layer_range(93, 4, 1), (23, 46)
            )
            self.assertEqual(
                ModelPerfEstimator._infer_pp_layer_range(93, 4, 2), (46, 69)
            )
            self.assertEqual(
                ModelPerfEstimator._infer_pp_layer_range(93, 4, 3), (69, 93)
            )

        # Custom SGLANG_PP_LAYER_PARTITION override
        with mock.patch.dict(os.environ, {"SGLANG_PP_LAYER_PARTITION": "20,30,43"}):
            self.assertEqual(
                ModelPerfEstimator._infer_pp_layer_range(93, 3, 0), (0, 20)
            )
            self.assertEqual(
                ModelPerfEstimator._infer_pp_layer_range(93, 3, 1), (20, 50)
            )
            self.assertEqual(
                ModelPerfEstimator._infer_pp_layer_range(93, 3, 2), (50, 93)
            )

    def test_prefill_indexer_k_only_fast_path_and_k31_tp_row_split(self):
        mc = _make_k31_model_config(num_hidden_layers=4, moe_intermediate_size=2048)
        topo_tp8 = ParallelTopology(
            tp_size=8,
            attn_tp_size=8,
            attn_cp_size=1,
            attn_dcp_size=8,
            moe_ep_size=8,
            kda_head_tp_size=8,
        )
        topo_tp1 = ParallelTopology(
            tp_size=1,
            attn_tp_size=1,
            attn_cp_size=1,
            attn_dcp_size=1,
            moe_ep_size=1,
            kda_head_tp_size=1,
        )
        est_tp8 = ModelPerfEstimator(mc, topology=topo_tp8, track_components=True)
        est_tp1 = ModelPerfEstimator(mc, topology=topo_tp1, track_components=True)

        # 1) max_kv_len <= index_topk (2048) with CP==1 takes K-only fast path:
        #    0 FP8 scoring FLOPs, only wk BF16 projection (2 * H * idx_dim per layer).
        short_pf = est_tp8.estimate_prefill(
            types.SimpleNamespace(extend_lens=[1024], prefix_lens=[0])
        )
        idx_short = short_pf.components["dsa_indexer"]
        self.assertEqual(idx_short.flops_fp8, 0.0)
        self.assertAlmostEqual(
            idx_short.flops_bf16, 2 * 1024 * 2.0 * 7168.0 * 128.0, delta=1.0
        )

        # 2) Long prefill (> topk=2048, >= 1024 rows) splits FP8 scoring across attn_tp=8 on K3.1
        long_batch = types.SimpleNamespace(extend_lens=[4096], prefix_lens=[0])
        idx_tp8 = est_tp8.estimate_prefill(long_batch).components["dsa_indexer"]
        idx_tp1 = est_tp1.estimate_prefill(long_batch).components["dsa_indexer"]
        self.assertGreater(idx_tp8.flops_fp8, 0.0)
        self.assertAlmostEqual(idx_tp1.flops_fp8, 8.0 * idx_tp8.flops_fp8, delta=1.0)

        # 3) Absorbed sparse MLA prefill gathers sparse_pairs / dcp_div KV rows (656 B/row)
        mla_long = est_tp8.estimate_prefill(long_batch).components["dsa_mla"]
        sparse_4k = _sparse_causal_pairs_range([0], [4096], 2048)
        expected_kv_read = (sparse_4k / 8.0) * (2 * 656.0)
        self.assertGreater(mla_long.read_bytes, expected_kv_read)

    def test_moe_dp_size_conservation_and_vision_reqs_fallback_for_overlap(self):
        mc = _make_k31_model_config(num_hidden_layers=4, moe_intermediate_size=2048)
        mc.hf_config.vision_config = types.SimpleNamespace(
            vt_num_hidden_layers=27,
            vt_hidden_size=1152,
            vt_intermediate_size=4304,
            vt_num_attention_heads=16,
            patch_size=14,
            merge_kernel_size=(2, 2),
            merge_type="sd2_tpool",
            text_hidden_size=7168,
        )
        # 1) moe_dp_size=2 halves per-GPU routed tokens vs moe_dp_size=1 at same ep/dp
        topo_mdp1 = ParallelTopology(
            tp_size=8,
            attn_tp_size=4,
            attn_dp_size=2,
            moe_ep_size=4,
            moe_dp_size=1,
            moe_tp_size=2,
            kda_head_tp_size=4,
        )
        topo_mdp2 = ParallelTopology(
            tp_size=8,
            attn_tp_size=4,
            attn_dp_size=2,
            moe_ep_size=4,
            moe_dp_size=2,
            moe_tp_size=1,
            kda_head_tp_size=4,
        )
        pf_batch = types.SimpleNamespace(extend_lens=[256], prefix_lens=[0])
        r1 = ModelPerfEstimator(
            mc, topology=topo_mdp1, track_components=True
        ).estimate_prefill(pf_batch)
        r2 = ModelPerfEstimator(
            mc, topology=topo_mdp2, track_components=True
        ).estimate_prefill(pf_batch)
        # moe_dp=2, moe_tp=1 has 2x moe_inter per rank and 0.5x t_routed -> identical total routed FLOPs
        self.assertAlmostEqual(
            r1.components["moe_routed"].total_flops,
            r2.components["moe_routed"].total_flops,
            delta=1.0,
        )

        # 2) Overlap batch.copy() without multimodal_inputs falls back to batch.reqs[*].multimodal_inputs
        vid_item = types.SimpleNamespace(
            modality="Modality.VIDEO",
            offsets=[(0, 255)],
            precomputed_embeddings=None,
            identity=b"overlap-vid-1",
            model_specific_data={"image_grid_thw": [[8, 32, 32]]},
        )
        mm_in = types.SimpleNamespace(mm_items=[vid_item])
        batch_direct = types.SimpleNamespace(
            extend_lens=[512], prefix_lens=[0], multimodal_inputs=[mm_in]
        )
        batch_overlap_copy = types.SimpleNamespace(
            extend_lens=[512],
            prefix_lens=[0],
            multimodal_inputs=None,
            reqs=[types.SimpleNamespace(multimodal_inputs=mm_in)],
        )
        est = ModelPerfEstimator(mc, topology=topo_mdp1, track_components=True)
        v_direct = est.estimate_prefill(batch_direct).components["vision"].total_flops
        v_overlap = (
            est.estimate_prefill(batch_overlap_copy).components["vision"].total_flops
        )
        self.assertGreater(v_overlap, 0.0)
        self.assertAlmostEqual(v_direct, v_overlap, delta=1.0)

    def test_parallel_topology_from_runtime_direct_access(self):
        fake_p = types.SimpleNamespace(
            tp_size=32,
            pp_size=2,
            pp_rank=1,
            attn_tp_size=8,
            attn_dp_size=4,
            attn_cp_size=1,
            attn_dcp_size=8,
            moe_ep_size=16,
            moe_tp_size=1,
            moe_dp_size=2,
            dcp_replicate_q_proj=True,
            enable_dp_lm_head=True,
            enable_cp_decode_attn_tp=False,
            shared_experts_tp_size=4,
            enable_shared_experts_attn_tp=False,
            moe_dense_tp_size=None,
            enable_dense_mlp_attn_tp=True,
        )
        fake_a2a = types.SimpleNamespace(
            is_megamoe=lambda: True,
            is_flashinfer_megamoe=lambda: False,
            is_deepep=lambda: False,
            is_mooncake=lambda: False,
            is_ascend_fuseep=lambda: False,
            is_mori=lambda: False,
        )
        with (
            mock.patch("sglang.srt.runtime_context.get_parallel", return_value=fake_p),
            mock.patch(
                "sglang.srt.runtime_context.linear_attn_tp_size", return_value=8
            ),
            mock.patch(
                "sglang.srt.layers.moe.get_moe_a2a_backend",
                return_value=fake_a2a,
                create=True,
            ),
        ):
            topo = ParallelTopology.from_runtime()
        self.assertEqual(topo.tp_size, 32)
        self.assertEqual(topo.pp_size, 2)
        self.assertEqual(topo.pp_rank, 1)
        self.assertEqual(topo.attn_tp_size, 8)
        self.assertEqual(topo.attn_dp_size, 4)
        self.assertEqual(topo.attn_dcp_size, 8)
        self.assertEqual(topo.moe_ep_size, 16)
        self.assertEqual(topo.moe_dp_size, 2)
        self.assertEqual(topo.shared_experts_tp_size, 4)
        self.assertEqual(topo.dense_mlp_tp_size, 8)
        self.assertTrue(topo.uses_ep_a2a)
        self.assertTrue(topo.dcp_replicate_q_proj)
        self.assertTrue(topo.enable_dp_lm_head)


if __name__ == "__main__":
    unittest.main()
