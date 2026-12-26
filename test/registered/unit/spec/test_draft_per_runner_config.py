"""What differs for a draft worker is resolved per runner, not on a config copy.

The v2 spec workers used to write the draft's `context_length` onto the
`ServerArgs` they share with the target, and the scheduler the draft's
`load_format`; then both moved to a published copy of the config. Neither is a
process-wide config change: the draft's context length is the target model's,
its load format is `--speculative-draft-load-format`, and both are consumed by
one constructor each — so they travel as arguments to the runner that owns them.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.configs.model_execution import (
    ModelRole,
    resolve_model_execution_configs,
)
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.layers.moe.utils import initialize_moe_config
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.model_executor.model_runner import (
    ModelRunner,
    resolve_draft_attention_backend,
)
from sglang.srt.model_executor.model_runner_components.attention_backend_setup import (
    resolve_attention_backend_strs,
)
from sglang.srt.runtime_context import (
    get_context,
    get_model,
    get_parallel,
    install_model_execution_configs,
    remote_instance_transfer_engine_enabled,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestDraftPerRunnerConfig(CustomTestCase):
    def _seed(self, **fields):
        override = get_context().override_server_args(**fields)
        server_args = override.install()
        self.addCleanup(override.restore)
        return server_args

    # -- the draft load format is the draft runner's own resolved value --------

    def test_remote_target_draft_loader_and_weight_guard_agree(self):
        """A local draft must not inherit the target's remote weight registration."""
        from transformers import LlamaConfig

        from sglang.srt.kernel_plugins.nvidia.binding import _weight_addresses_published
        from sglang.srt.model_executor.model_runner_components.load_model_utils import (
            build_load_config,
        )

        hf_config = LlamaConfig(architectures=["LlamaForCausalLM"])
        config = SimpleNamespace(
            dtype=torch.bfloat16,
            quantization=None,
            hf_config=hf_config,
            hf_text_config=hf_config,
            linear_attn_registry_result=None,
        )
        for target, draft, seed, expected, protected in (
            ("remote_instance", None, False, "auto", False),
            ("remote_instance", "auto", False, "auto", False),
            ("remote_instance", "safetensors", False, "safetensors", False),
            ("remote_instance", "runai_streamer", False, "runai_streamer", False),
            ("remote_instance", "remote_instance", False, "remote_instance", True),
            ("safetensors", None, False, "safetensors", False),
            ("auto", "remote_instance", False, "remote_instance", True),
            ("remote_instance", None, True, "auto", True),
            ("auto", None, True, "auto", True),
        ):
            with (
                self.subTest(target=target, draft=draft, seed=seed),
                get_context().override_server_args(
                    device="cpu",
                    load_format=target,
                    speculative_draft_load_format=draft,
                    remote_instance_weight_loader_start_seed_via_transfer_engine=seed,
                ) as args,
                mock.patch(
                    "sglang.srt.model_loader.loader.resolve_model_shared_experts",
                    return_value=SharedExpertsConfig(),
                ) as select,
            ):
                initialize_moe_config()
                entries = resolve_model_execution_configs(
                    {ModelRole.TARGET: config, ModelRole.DRAFT: config}
                )
                self.assertEqual(
                    [call.args[1].load_format for call in select.call_args_list],
                    [target, expected],
                )
                install_model_execution_configs(entries)
                runner = self._runner(is_draft_worker=True)
                load = build_load_config(
                    server_args=args,
                    tp_rank=0,
                    load_format=runner._resolve_draft_load_format(),
                    remote_instance_weight_transporter_engine=None,
                    remote_instance_weight_transporter_session_id="",
                    draft_model_idx=None,
                    weight_cache_mode="off",
                    weight_cache_socket=None,
                )
                self.assertEqual(load.load_format, expected)
                with runner.model_context():
                    self.assertEqual(get_model().load_format, expected)
                    self.assertEqual(_weight_addresses_published("draft"), protected)
                self.assertEqual(get_model().load_format, target)
                self.assertEqual(
                    _weight_addresses_published("target"),
                    seed or target == "remote_instance",
                )

    def test_disk_reload_keeps_the_new_target_format_across_model_scopes(self):
        from sglang.srt.configs.model_execution import (
            ModelExecutionConfig,
            model_role_scope,
        )
        from sglang.srt.model_executor.model_runner_components import weight_updater

        self._seed(load_format="auto", device="cpu")
        install_model_execution_configs(
            {
                ModelRole.TARGET: ModelExecutionConfig(load_format="auto"),
                ModelRole.DRAFT: ModelExecutionConfig(load_format="pt"),
            }
        )
        runner = self._runner(is_draft_worker=False)
        runner.model = torch.nn.Linear(2, 2, bias=False)
        runner.model_config = SimpleNamespace(
            model_path="old", dtype=torch.float32, revision=None, hf_config=None
        )
        runner.device, runner.gpu_id = "cpu", 0
        with get_parallel().override(tp_rank=0):
            runner.init_weight_updater()
        loader = mock.Mock(spec=weight_updater.DefaultModelLoader)
        loader._get_weights_iterator.return_value = iter(())
        with model_role_scope(ModelRole.TARGET):
            with (
                mock.patch.object(
                    weight_updater, "get_model_loader", return_value=loader
                ),
                mock.patch.object(
                    weight_updater, "get_available_gpu_memory", return_value=1
                ),
                mock.patch.object(
                    weight_updater, "get_pp_stage_load_group", return_value=None
                ),
            ):
                ok, message = runner.weight_updater.update_weights_from_disk(
                    "new", "safetensors"
                )
                self.assertTrue(ok, message)
                loader._get_weights_iterator.side_effect = OSError(
                    "unreadable checkpoint"
                )
                ok, message = runner.weight_updater.update_weights_from_disk(
                    "bad", "pt"
                )
                self.assertFalse(ok)
                self.assertIn("unreadable checkpoint", message)
            loader.load_weights_and_postprocess.assert_called_once()
            self.assertEqual(runner.load_config.load_format, "safetensors")
            self.assertEqual(
                get_context().resolved_server_args_dict()["load_format"], "safetensors"
            )
            self.assertEqual(get_model().model_path, "new")
            self.assertEqual(get_model().load_format, "safetensors")
            with model_role_scope(ModelRole.DRAFT):
                self.assertEqual(get_model().load_format, "pt")
                with (
                    self.assertRaisesRegex(RuntimeError, "nested"),
                    runner.model_context(),
                ):
                    self.assertEqual(get_model().load_format, "safetensors")
                    raise RuntimeError("nested")
                self.assertEqual(get_model().load_format, "pt")
        self.assertEqual(get_model().load_format, "safetensors")
        with runner.model_context():
            self.assertEqual(get_model().load_format, "safetensors")

    def test_the_draft_format_is_published_while_the_draft_loads(self):
        """Model code reads the load format off the bag as it builds."""
        self._seed(load_format="auto", speculative_draft_load_format="dummy")
        runner = self._runner(is_draft_worker=True)

        with runner._load_format_scope(runner._resolve_draft_load_format()):
            self.assertEqual(get_model().load_format, "dummy")
        self.assertEqual(get_model().load_format, "auto")

    def test_the_target_load_never_shifts_the_published_format(self):
        self._seed(load_format="auto", speculative_draft_load_format="dummy")
        runner = self._runner(is_draft_worker=False)

        with runner._load_format_scope(runner._resolve_draft_load_format()):
            self.assertEqual(get_model().load_format, "auto")

    def test_the_transfer_engine_gate_answers_for_the_runner(self):
        """The engine is initialized at the top of initialize(), long before the
        weights load, so the gate has to see the draft's format."""
        self._seed(
            load_format="auto",
            speculative_draft_load_format="remote_instance",
            remote_instance_weight_loader_backend="transfer_engine",
        )
        self.assertFalse(remote_instance_transfer_engine_enabled())
        self.assertTrue(
            remote_instance_transfer_engine_enabled(load_format="remote_instance")
        )

    # -- the attention backend is per-runner, not a config variant -------------

    def _runner(self, *, is_draft_worker, draft_attention_backend=None):
        runner = ModelRunner.__new__(ModelRunner)
        runner.server_args = get_context().server_args
        runner.is_draft_worker = is_draft_worker
        runner.draft_attention_backend = draft_attention_backend
        return runner

    def test_the_draft_backend_applies_to_the_draft_runner_only(self):
        self._seed(attention_backend="fa3")

        draft = resolve_attention_backend_strs(
            model_runner=self._runner(
                is_draft_worker=True, draft_attention_backend="triton"
            )
        )
        self.assertEqual((draft.prefill, draft.decode), ("triton", "triton"))
        self.assertTrue(draft.is_draft_override)

        target = resolve_attention_backend_strs(
            model_runner=self._runner(is_draft_worker=False)
        )
        self.assertEqual((target.prefill, target.decode), ("fa3", "fa3"))

    def test_an_unresolved_draft_falls_back_to_the_config_field(self):
        """The v2 workers pass no backend: --speculative-draft-attention-backend."""
        self._seed(
            attention_backend="fa3", speculative_draft_attention_backend="triton"
        )

        def effective(*, is_draft_worker, passed=None):
            return resolve_draft_attention_backend(
                draft_attention_backend=passed,
                is_draft_worker=is_draft_worker,
            )

        self.assertEqual(effective(is_draft_worker=True), "triton")
        self.assertEqual(effective(is_draft_worker=True, passed="fa3"), "fa3")
        self.assertIsNone(effective(is_draft_worker=False))

        draft = resolve_attention_backend_strs(
            model_runner=self._runner(
                is_draft_worker=True,
                draft_attention_backend=effective(is_draft_worker=True),
            )
        )
        self.assertEqual((draft.prefill, draft.decode), ("triton", "triton"))

    # -- the scheduler hands over the process's own config ---------------------

    def _scheduler(self, server_args, create_worker):
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.server_args = server_args
        scheduler.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(model_config=SimpleNamespace(context_len=4096))
        )
        scheduler.nccl_port = 0
        scheduler.spec_algorithm = SimpleNamespace(
            is_none=lambda: False,
            is_ngram=lambda: False,
            create_worker=create_worker,
        )
        return scheduler


if __name__ == "__main__":
    unittest.main()
