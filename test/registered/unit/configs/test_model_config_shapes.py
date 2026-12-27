import unittest
from types import SimpleNamespace
from unittest.mock import patch

from transformers import PretrainedConfig

from sglang.srt.configs.model_config import (
    AttentionArch,
    ModelConfig,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_text_config(**overrides):
    defaults = dict(
        architectures=["MixtralForCausalLM"],
        model_type="mixtral",
        hidden_size=4096,
        num_attention_heads=32,
        num_hidden_layers=2,
        vocab_size=32000,
        num_key_value_heads=8,
    )
    defaults.update(overrides)
    config = PretrainedConfig(**defaults)
    config.model_type = defaults["model_type"]
    return config


def _make_external_mla_config(**overrides):
    defaults = dict(
        architectures=["ExternalMLAForCausalLM"],
        model_type="external_mla",
        use_mla=True,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=96,
    )
    defaults.update(overrides)
    return _make_text_config(**defaults)


def _model_config(hf_config, **kwargs):
    with (
        patch("sglang.srt.configs.model_config.get_config", return_value=hf_config),
        patch(
            "sglang.srt.configs.model_config.get_generation_config", return_value=None
        ),
    ):
        return ModelConfig(model_path="dummy", **kwargs)


class TestModelConfigShapes(CustomTestCase):
    def test_external_model_requires_explicit_mla_opt_in(self):
        for use_mla in (False, None):
            with self.subTest(use_mla=use_mla):
                config = _make_external_mla_config(use_mla=use_mla)
                self.assertEqual(
                    _model_config(config).attention_arch, AttentionArch.MHA
                )
        config = _make_external_mla_config()
        del config.use_mla
        self.assertEqual(_model_config(config).attention_arch, AttentionArch.MHA)

    def test_external_model_allocates_compressed_mla_cache(self):
        import torch

        from sglang.test.test_utils import maybe_stub_sgl_kernel

        maybe_stub_sgl_kernel()

        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
        from sglang.srt.model_executor.model_runner_components.layer_setup import (
            ModelLayerInfo,
        )
        from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (
            SpecAuxHiddenStateConfig,
        )
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang.test.test_utils import published_topology

        model_config = _model_config(_make_external_mla_config())
        with published_topology(page_size=1, enable_memory_saver=False) as args:
            configurator = KVCacheConfigurator(
                device="cpu",
                gpu_id=0,
                attn_dp_size=1,
                pp_size=1,
                pp_group=None,
                model=None,
                model_config=model_config,
                server_args=args,
                kv_cache_dtype=torch.float32,
                model_dtype=torch.float32,
                page_size=1,
                sliding_window_size=None,
                spec_algorithm=SpeculativeAlgorithm.NONE,
                is_draft_worker=False,
                post_capture_kv_active=False,
                spec_aux_config=SpecAuxHiddenStateConfig(),
                is_hybrid_swa=False,
                is_hybrid_swa_compress=False,
                use_mla_backend=model_config.attention_arch == AttentionArch.MLA,
                layer_info=ModelLayerInfo(
                    num_effective_layers=2, start_layer=0, end_layer=2
                ),
                forward_stream=None,
                req_to_token_pool=None,
                sampling_params_pool=None,
                token_to_kv_pool_allocator=None,
                memory_pool_config=None,
                kv_cache_dtype_str="auto",
            )
            pool = configurator._build_token_to_kv_pool(
                sizes=SimpleNamespace(max_total_num_tokens=8),
                is_dsa_model=False,
                is_compressed_kv_model=False,
                req_to_token_pool=None,
            )

        self.assertIsInstance(pool, MLATokenToKVPool)
        self.assertEqual(len(pool.kv_buffer), 2)
        for buffer in pool.kv_buffer:
            # One shared latent + RoPE row per token, including a padding slot.
            self.assertEqual(tuple(buffer.shape), (9, 1, 576))

    def test_external_mla_rejects_missing_or_invalid_dimensions(self):
        for name in (
            "kv_lora_rank",
            "qk_nope_head_dim",
            "qk_rope_head_dim",
            "v_head_dim",
        ):
            config = _make_external_mla_config()
            delattr(config, name)
            with self.subTest(name=name, missing=True):
                with self.assertRaisesRegex(ValueError, name):
                    _model_config(config)
            for value in (None, -1, True, 1.5, "64"):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        _model_config(_make_external_mla_config(**{name: value}))
        for name in ("kv_lora_rank", "v_head_dim"):
            with self.subTest(name=name, value=0):
                with self.assertRaisesRegex(ValueError, name):
                    _model_config(_make_external_mla_config(**{name: 0}))
        with self.assertRaisesRegex(ValueError, "qk_nope_head_dim.*qk_rope_head_dim"):
            _model_config(
                _make_external_mla_config(qk_nope_head_dim=0, qk_rope_head_dim=0)
            )

    def test_bailing_nextn_draft_keeps_the_target_attention(self):
        """A Bailing draft is renamed BailingMoeForCausalLMNextN: the V2.5 one is
        MLA, the V2 one keeps the GQA shapes of its target."""
        gqa = _make_text_config(
            architectures=["BailingMoeForCausalLMNextN"], head_dim=128
        )
        self.assertEqual(_model_config(gqa).attention_arch, AttentionArch.MHA)
        mla = _make_text_config(
            architectures=["BailingMoeForCausalLMNextN"],
            head_dim=192,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            rope_scaling=None,
        )
        self.assertEqual(_model_config(mla).attention_arch, AttentionArch.MLA)

    def test_bailing_hybrid_draft_config_describes_one_full_attention_layer(self):
        """The draft's config, not its model constructor, narrows a hybrid
        Bailing NextN draft to its single full-attention layer."""
        from sglang.srt.configs.bailing_hybrid import BailingHybridConfig

        for arch in ("BailingMoeV3ForCausalLM", "BailingMoeForCausalLMNextN"):
            with self.subTest(arch=arch):
                hf_config = BailingHybridConfig(
                    num_hidden_layers=8, layer_group_size=4, architectures=[arch]
                )
                self.assertIn("linear_attention", hf_config.layers_block_type)
                hf_config = _model_config(
                    hf_config, is_draft_model=True, speculative_algorithm="EAGLE"
                ).hf_config
                self.assertEqual(
                    hf_config.architectures[0], "BailingMoeForCausalLMNextN"
                )
                self.assertEqual(hf_config.layers_block_type, ["attention"])
                self.assertEqual(hf_config.full_attention_layer_ids, [0])
                self.assertEqual(hf_config.linear_layer_ids, [])

        # A KDA (Ling-V3) draft: its linear-state cache describes no layers.
        from sglang.srt.runtime_context import get_context

        kda = BailingHybridConfig(
            num_hidden_layers=8,
            layer_group_size=4,
            short_conv_kernel_size=4,
            architectures=["BailingMoeV3ForCausalLM"],
        )
        self.assertTrue(kda.use_kda)
        kda = _model_config(
            kda, is_draft_model=True, speculative_algorithm="EAGLE"
        ).hf_config
        self.assertEqual(kda.linear_layer_ids, [])
        with get_context().override_server_args():
            self.assertEqual(kda.mamba2_cache_params.layers, [])

        target = BailingHybridConfig(
            num_hidden_layers=8,
            layer_group_size=4,
            architectures=["BailingMoeV3ForCausalLM"],
        )
        target = _model_config(
            target, is_draft_model=False, speculative_algorithm="EAGLE"
        ).hf_config
        self.assertIn("linear_attention", target.layers_block_type)


class TestNumKvHeadsUnderDcp(CustomTestCase):
    """KV heads per GPU when DCP replicates KV across ``tp // dcp`` groups."""

    @staticmethod
    def _config(total_kv_heads):
        return _model_config(_make_text_config(num_key_value_heads=total_kv_heads))

    def test_dcp_wider_than_attention_tp_keeps_every_head(self):
        # Prefill CP with DCP builds the KV pool at attention TP 1 under DCP8;
        # the head count must not divide by a zero group count.
        self.assertEqual(self._config(1).get_num_kv_heads(1, 8), 1)
        self.assertEqual(self._config(8).get_num_kv_heads(2, 8), 8)

    def test_dcp_inside_attention_tp_is_unchanged(self):
        for tp, dcp, expected in ((8, 8, 8), (8, 4, 4), (8, 1, 1)):
            with self.subTest(tp=tp, dcp=dcp):
                self.assertEqual(self._config(8).get_num_kv_heads(tp, dcp), expected)


if __name__ == "__main__":
    unittest.main()
