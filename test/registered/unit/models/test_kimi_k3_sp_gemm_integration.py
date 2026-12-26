"""CPU control-flow checks for K3's optional fused o_proj + RS + prefix and
all-gather + qkv_proj on the layer_boundary decoder.

Execute the production definitions without importing the serving/GPU stack.
Numerical kernel and full-model smoke tests belong to the GPU validation suite.
"""

import ast
import copy
import importlib.util
import sys
import unittest
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

REPO_ROOT = Path(__file__).resolve().parents[4]
MODEL = REPO_ROOT / "python/sglang/srt/models/kimi_k3.py"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


register_cpu_ci = _load_module(
    "k3_sp_gemm_test_ci_register",
    REPO_ROOT / "python/sglang/test/ci/ci_register.py",
).register_cpu_ci
register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _definitions(path, names, namespace, class_name=None):
    """Compile unmodified production function bodies with test dependencies."""
    tree = ast.parse(path.read_text(), filename=str(path))
    body = tree.body
    if class_name is not None:
        body = next(
            node.body
            for node in body
            if isinstance(node, ast.ClassDef) and node.name == class_name
        )
    selected = [
        copy.deepcopy(node)
        for node in body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
    ]
    found = {node.name for node in selected}
    if found != set(names):
        raise AssertionError(f"Missing production definitions: {set(names) - found}")
    future = ast.parse("from __future__ import annotations").body
    module = ast.fix_missing_locations(
        ast.Module(body=future + selected, type_ignores=[])
    )
    exec(compile(module, str(path), "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in names})


def _constructor(class_name, base, namespace):
    tree = ast.parse(MODEL.read_text(), filename=str(MODEL))
    source = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    node = copy.deepcopy(source)
    node.bases = [ast.Name(id="TestBase", ctx=ast.Load())]
    node.body = [
        method
        for method in node.body
        if isinstance(method, ast.FunctionDef) and method.name == "__init__"
    ]
    future = ast.parse("from __future__ import annotations").body
    module = ast.fix_missing_locations(
        ast.Module(body=future + [node], type_ignores=[])
    )
    namespace["TestBase"] = base
    exec(compile(module, str(MODEL), "exec"), namespace)
    return namespace[class_name]


def _forward_batch(*, idle=False, prefill=True):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_idle=lambda: idle,
            is_extend_or_draft_extend_or_mixed=lambda: prefill,
        )
    )


class TestKimiK3DeferredOutputProjection(unittest.TestCase):
    """_run_self_attn hands the next input an unprojected attention output
    only on prefill batches of a layer whose o_proj the fusion covers."""

    def _run(self, *, fusion, prefill=True, idle=False, gather=False):
        attn_tp_context = SimpleNamespace(
            set_attn_inputs=Mock(), clear_attn_inputs=Mock()
        )
        gemm_fusion = SimpleNamespace(clear_fused_qkv_projection=Mock())
        layer = _definitions(
            MODEL,
            ["_run_self_attn", "_attend"],
            {
                "get_forward": lambda: SimpleNamespace(sp_active=False),
                "nullcontext": nullcontext,
                "maybe_prefetch_next_kimi_full_attention_kv": Mock(),
                "k3_sp_gemm_fusion": gemm_fusion,
                "DeferredProjection": lambda **fields: SimpleNamespace(**fields),
            },
            "KimiK3DecoderLayer",
        )
        self_attn = Mock(return_value=("native", None))
        self_attn.defer_cp_decode_attn_tp = False
        self_attn.forward_pre_o_proj = Mock(return_value="pre_o_proj")
        owner = SimpleNamespace(
            self_attn=self_attn,
            next_full_attention_layer_id=None,
            _prefetch_shared_weights=Mock(),
            _output_projection_fusion=object() if fusion else None,
            _output_projection_sum_group="ATTN_CP",
            _project_output=Mock(),
            _fused_attn_input_gather=object() if gather else None,
        )
        owner._attend = partial(layer._attend, owner)
        hidden = torch.ones(4, 2)
        boundary = SimpleNamespace(
            AttentionInputs=Mock(), get_attn_tp_context=lambda: attn_tp_context
        )
        with patch.dict(sys.modules, {"sglang.srt.layers.layer_boundary": boundary}):
            result = layer._run_self_attn(
                owner,
                hidden,
                torch.zeros(4),
                _forward_batch(idle=idle, prefill=prefill),
                object(),
            )
        return SimpleNamespace(
            result=result, owner=owner, hidden=hidden, gemm_fusion=gemm_fusion
        )

    def test_a_covered_prefill_defers_its_projection(self):
        run = self._run(fusion=True)
        run.owner.self_attn.assert_not_called()
        run.owner.self_attn.forward_pre_o_proj.assert_called_once()
        self.assertEqual(run.result.projection_input, "pre_o_proj")
        self.assertIs(run.result.project, run.owner._project_output)
        self.assertEqual(run.result.sum_group, "ATTN_CP")

    def test_decode_or_an_uncovered_layer_projects_in_attention(self):
        for kwargs in (dict(fusion=True, prefill=False), dict(fusion=False)):
            with self.subTest(**kwargs):
                run = self._run(**kwargs)
                self.assertEqual(run.result, "native")
                run.owner.self_attn.forward_pre_o_proj.assert_not_called()

    def test_the_fused_qkv_projection_does_not_outlive_its_layer(self):
        for gather in (False, True):
            with self.subTest(gather=gather):
                run = self._run(fusion=True, gather=gather)
                self.assertEqual(
                    run.gemm_fusion.clear_fused_qkv_projection.call_count, int(gather)
                )

    def test_an_idle_rank_does_not_enter_attention(self):
        run = self._run(fusion=True, idle=True, gather=True)
        self.assertIs(run.result, run.hidden)
        run.owner.self_attn.forward_pre_o_proj.assert_not_called()
        run.gemm_fusion.clear_fused_qkv_projection.assert_called_once_with()


class TestKimiK3MlaOutputGateOrdering(unittest.TestCase):
    """The SP o_proj output routing sits inside the output gate: a deferred
    projection stops at the gate, and its unfused projection is the routed
    o_proj without a second gate."""

    def _attention(self, events):
        class Linear:
            def __init__(self, *args, **kwargs):
                self.output_size = 8
                self.forward = Mock(
                    side_effect=lambda x, *a, **k: (
                        events.append(("native", x)) or ("native_out", None)
                    )
                )

            def __call__(self, *args, **kwargs):
                return self.forward(*args, **kwargs)

        class BaseMLA:
            def __init__(self, **kwargs):
                self.o_proj = Linear()

        def route(o_proj):
            inner = o_proj.forward

            def routed(x, *args, **kwargs):
                events.append(("routed", x))
                return inner(x, *args, **kwargs)

            o_proj.forward = routed

        namespace = {
            "_uses_split_gguf_kv_b": lambda quant_config: False,
            "_o_proj_takes_output": lambda o_proj: True,
            "_k3_side_stream_max_tokens": lambda: 0,
            "is_kimi_k31": lambda config: False,
            "_route_sp_o_proj_output": route,
            "get_parallel": lambda: SimpleNamespace(attn_dcp_size=1),
            "set_dsa_shards_index_k": Mock(),
            "ColumnParallelLinear": Linear,
        }
        config = SimpleNamespace(
            hidden_size=8,
            num_attention_heads=4,
            qk_nope_head_dim=2,
            qk_rope_head_dim=2,
            v_head_dim=2,
            q_lora_rank=2,
            kv_lora_rank=2,
            mla_use_output_gate=True,
        )
        attention = _constructor("KimiK3MLAAttention", BaseMLA, namespace)(
            config, 0, sp_moe=True
        )
        attention._compute_output_gate = Mock(return_value="gate")
        return attention

    def _gate_module(self, events):
        def apply_gate(x, gate):
            events.append(("gate", x))
            return f"gated({x})"

        return SimpleNamespace(
            covered=lambda x, gate: True,
            kimi_k3_mla_output_gate=Mock(side_effect=apply_gate),
        )

    def _o_proj(self, attention, events, *, pre_o_proj):
        attention._gate_hidden_states = "gate_input"
        attention._return_pre_o_proj = pre_o_proj
        gate = SimpleNamespace(mla_output_gate=self._gate_module(events))
        with patch.dict(sys.modules, {"sglang.kernels.ops.elementwise": gate}):
            return attention.o_proj("attention_out")

    def test_the_gate_runs_before_the_routed_o_proj(self):
        events = []
        attention = self._attention(events)
        self._o_proj(attention, events, pre_o_proj=False)
        self.assertEqual(
            events,
            [
                ("gate", "attention_out"),
                ("routed", "gated(attention_out)"),
                ("native", "gated(attention_out)"),
            ],
        )

    def test_a_deferred_projection_stops_at_the_gate_and_projects_once(self):
        events = []
        attention = self._attention(events)
        output = self._o_proj(attention, events, pre_o_proj=True)
        self.assertEqual(output, ("gated(attention_out)", None))
        self.assertEqual(events, [("gate", "attention_out")])
        events.clear()
        attention._o_proj_after_gate("gated(attention_out)")
        self.assertEqual(
            events,
            [("routed", "gated(attention_out)"), ("native", "gated(attention_out)")],
        )


class TestKimiK3KdaRankMajorProjections(unittest.TestCase):
    """Under prefill CP a fused all-gather + qkv_proj hands KDA its input in
    the gather's rank-major order. Projections are row-wise, so reordering
    their outputs gives what reordering the input did."""

    def setUp(self):
        generator = torch.Generator().manual_seed(0)
        self.hidden = torch.randn(6, 4, generator=generator)
        self.qkvg_weight = torch.randn(8, 4, generator=generator)
        self.bfa_weight = torch.randn(5, 4, generator=generator)
        self.f_b_weight = torch.randn(4, 3, generator=generator)
        # Rank-major rows of two CP ranks back to token order.
        self.order = torch.tensor([0, 3, 1, 4, 2, 5])

    def _forward_qkvbfg_fused(self):
        namespace = {
            "_is_hip": False,
            "get_is_capture_mode": lambda: False,
            "torch": torch,
        }
        _definitions(MODEL, ["_qkvg_forward"], namespace)
        return _definitions(
            MODEL,
            ["forward_qkvbfg_fused"],
            namespace,
            "KimiK3DeltaAttention",
        ).forward_qkvbfg_fused

    def _attention(self):
        return SimpleNamespace(
            use_full_rank_gate=True,
            _qkvg_gate_float_shard=False,
            _bfa_w=self.bfa_weight,
            _bfa_fa_size=3,
            _bfa_b_size=2,
            _bfa_f_b_w=self.f_b_weight,
            _bfa_alt_stream=None,
            split_sizes=[6, 2],
            fused_qkvg_proj=lambda x: (x @ self.qkvg_weight.t(), None),
        )

    def test_reordered_outputs_match_the_reordered_input(self):
        forward = self._forward_qkvbfg_fused()
        gemm = SimpleNamespace(kimi_k3_tiny_gemm=lambda x, w: x @ w.t())
        with patch.dict(sys.modules, {"sglang.kernels.ops.gemm": gemm}):
            expected = forward(self._attention(), self.hidden[self.order])
            reorder = Mock(side_effect=lambda rows: rows[self.order])
            got = forward(
                self._attention(), self.hidden, rows_to_sequence_order=reorder
            )
        for got_part, expected_part in zip(got, expected):
            torch.testing.assert_close(got_part, expected_part)
        # The wide projection and the [f_a | b] tail, once each.
        self.assertEqual(reorder.call_count, 2)

    def test_paths_without_rank_major_support_refuse_it(self):
        forward = self._forward_qkvbfg_fused()
        attention = self._attention()
        attention.use_full_rank_gate = False
        with self.assertRaisesRegex(RuntimeError, "rank-major"):
            forward(attention, self.hidden, rows_to_sequence_order=lambda r: r)

    def test_the_input_is_reordered_only_without_a_fused_projection(self):
        class StopAfterProjection(Exception):
            pass

        to_sequence_order = Mock(side_effect=lambda h, forward_batch: h[:1])
        for holds in (False, True):
            with self.subTest(fused_qkv_projection=holds):
                to_sequence_order.reset_mock()
                attention = SimpleNamespace(
                    _kda_hip_fused_decode_ready=False,
                    do_fuse_qkvbfg=False,
                    use_full_rank_gate=True,
                    forward_qkvbfg_fused=Mock(side_effect=StopAfterProjection),
                )
                forward_pre_o_proj = _definitions(
                    MODEL,
                    ["forward_pre_o_proj"],
                    {
                        "cp_interleave_to_sequence_order": to_sequence_order,
                        "partial": partial,
                        "k3_sp_gemm_fusion": SimpleNamespace(
                            holds_fused_qkv_projection=lambda h: holds
                        ),
                    },
                    "KimiK3DeltaAttention",
                ).forward_pre_o_proj
                batch = SimpleNamespace(
                    forward_mode=SimpleNamespace(is_decode=lambda: False)
                )
                with self.assertRaises(StopAfterProjection):
                    forward_pre_o_proj(
                        attention,
                        hidden_states=self.hidden,
                        positions=None,
                        forward_batch=batch,
                        zero_allocator=None,
                    )
                call = attention.forward_qkvbfg_fused.call_args
                reorder = call.kwargs["rows_to_sequence_order"]
                if holds:
                    to_sequence_order.assert_not_called()
                    self.assertIs(call.args[0], self.hidden)
                    self.assertIs(reorder.keywords["forward_batch"], batch)
                else:
                    to_sequence_order.assert_called_once_with(self.hidden, batch)
                    self.assertIsNone(reorder)


class TestKimiK3GemmFusionPreparation(unittest.TestCase):
    def test_language_model_hook_only_prepares_attention_residual_models(self):
        prepare = Mock()
        hook = _definitions(
            MODEL,
            ["prepare_before_cuda_graph_capture"],
            {"k3_sp_gemm_fusion": SimpleNamespace(prepare_gemm_fusion=prepare)},
            "KimiK3LinearForCausalLM",
        ).prepare_before_cuda_graph_capture
        hook(
            SimpleNamespace(config=SimpleNamespace(attn_res_block_size=None)), object()
        )
        prepare.assert_not_called()
        hook(SimpleNamespace(config=SimpleNamespace(attn_res_block_size=4)), object())
        prepare.assert_called_once_with()

    def test_multimodal_hook_delegates_to_the_language_model(self):
        hook = _definitions(
            MODEL,
            ["prepare_before_cuda_graph_capture"],
            {},
            "KimiK3ForConditionalGeneration",
        ).prepare_before_cuda_graph_capture
        language_model = SimpleNamespace(prepare_before_cuda_graph_capture=Mock())
        runner = object()
        hook(SimpleNamespace(language_model=language_model), runner)
        language_model.prepare_before_cuda_graph_capture.assert_called_once_with(runner)
        hook(SimpleNamespace(language_model=None), runner)


if __name__ == "__main__":
    unittest.main()
