"""CPU-only tests for B200 Kimi-K3 shared-expert overlap and side-stream tuning."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.parallel_hook import handle_shared_experts_tp
from sglang.srt.environ import envs
from sglang.srt.models import kimi_k3
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class _FakeStream:
    def __init__(self, name: str, log: list):
        self.name = name
        self.log = log

    def wait_stream(self, other):
        self.log.append((self.name, "wait_stream", other.name))

    def wait_event(self, event):
        self.log.append((self.name, "wait_event", event))

    def record_event(self):
        ev = f"ev:{self.name}:{len(self.log)}"
        self.log.append((self.name, "record_event", ev))
        return ev


class TestSharedExpertsTpHook(CustomTestCase):
    def _args(self, *, arch: str, backend: str, shared_tp: int):
        return SimpleNamespace(
            shared_experts_tp_size=shared_tp,
            tp_size=16,
            attn_dp_size=2,
            attn_cp_size=1,
            model_path="/models/Kimi-K3",
            moe_a2a_backend=backend,
            _model_config=SimpleNamespace(
                hf_config=SimpleNamespace(architectures=[arch])
            ),
            _resolved_overrides=[],
        )

    def test_shared_experts_tp_size_accepts_deepep_v2_for_k3(self):
        for arch in ("KimiK3ForConditionalGeneration", "KimiK3LinearForCausalLM"):
            with self.subTest(arch=arch):
                handle_shared_experts_tp(
                    self._args(arch=arch, backend="deepep_v2", shared_tp=4)
                )

    def test_shared_experts_tp_size_rejects_invalid_divisor_or_backend(self):
        with self.assertRaisesRegex(ValueError, "positive divisor"):
            handle_shared_experts_tp(
                self._args(
                    arch="KimiK3ForConditionalGeneration",
                    backend="deepep_v2",
                    shared_tp=3,
                )
            )
        with self.assertRaisesRegex(ValueError, "expert-parallel all-to-all"):
            handle_shared_experts_tp(
                self._args(
                    arch="KimiK3ForConditionalGeneration",
                    backend="none",
                    shared_tp=4,
                )
            )


class TestKimiK3SharedExpertsFullSideOverlap(CustomTestCase):
    def _build_moe_stub(self, *, full_overlap: bool, use_mega_moe: bool = False):
        log = []
        main_stream = _FakeStream("main", log)
        alt_stream = _FakeStream("alt", log)
        active_stream = [main_stream]

        @contextmanager
        def fake_stream_ctx(s):
            prev = active_stream[0]
            active_stream[0] = s
            try:
                yield s
            finally:
                active_stream[0] = prev

        moe = object.__new__(kimi_k3.KimiK3MoE)
        moe.tp_size = 16
        moe.layer_idx = 1
        moe.alt_stream = alt_stream
        moe.use_latent_moe = True
        moe.moe_hidden_size = 4
        moe._ep_a2a = True
        moe._use_mega_moe = use_mega_moe
        moe._sbo_shared_overlap = True
        moe._shared_experts_tp1 = False
        moe._shared_experts_tp_comm = True
        moe._shared_experts_side_comm = True
        moe._shared_experts_full_side_overlap = full_overlap and not use_mega_moe
        moe._shared_weight_stream = None
        moe._shared_weight_slot = None
        moe._shared_weight_stream_min_rows = 1024
        moe._ep_front = lambda x: None
        moe._ep_front_overlap = lambda x: None
        moe._can_overlap_shared_experts_npu = lambda x: False
        moe._alloc_shared_gather_output = lambda x: torch.zeros(
            (x.shape[0] * 4, x.shape[1]), dtype=x.dtype
        )

        def fake_gather(gathered, x):
            log.append((active_stream[0].name, "shared_ag"))
            gathered[: x.shape[0]].copy_(x)
            return gathered

        def fake_shared_mlp(x):
            log.append((active_stream[0].name, "shared_mlp"))
            return x * 2.0

        def fake_rs(shared_out, x, local_out=None):
            log.append((active_stream[0].name, "shared_rs"))
            out = torch.empty_like(x) if local_out is None else local_out
            out.copy_(shared_out[: x.shape[0]])
            return out

        def fake_gate(x):
            log.append((active_stream[0].name, "gate"))
            return torch.zeros((x.shape[0], 2))

        def fake_topk(x, logits):
            log.append((active_stream[0].name, "topk"))
            return SimpleNamespace()

        def fake_down(x):
            log.append((active_stream[0].name, "down_proj"))
            return x[:, :4], None

        def fake_experts(x, topk_out):
            log.append((active_stream[0].name, "routed_experts"))
            return x * 3.0

        def fake_mega_experts(x, topk_out, valid_token_count=None):
            log.append((active_stream[0].name, "mega_experts"))
            return x * 3.0

        def fake_reduce_latent(x):
            log.append((active_stream[0].name, "reduce_latent"))
            return x

        def fake_up(x):
            log.append((active_stream[0].name, "up_proj"))
            return torch.cat([x, x], dim=-1), None

        moe._gather_shared_expert_inputs_into = fake_gather
        moe.shared_experts = fake_shared_mlp
        moe._reduce_scatter_shared_experts = fake_rs
        moe.gate = fake_gate
        moe.topk = fake_topk
        moe.routed_expert_down_proj = fake_down
        moe.experts = fake_experts
        moe._forward_mega_experts = fake_mega_experts
        moe._reduce_latent = fake_reduce_latent
        moe.routed_expert_up_proj = fake_up
        return moe, log, main_stream, fake_stream_ctx

    def test_full_side_overlap_runs_ag_mlp_rs_chain_without_pre_expert_fence(self):
        moe, log, main_stream, fake_stream_ctx = self._build_moe_stub(
            full_overlap=True, use_mega_moe=False
        )
        x = torch.ones((2, 8), dtype=torch.float32)
        with (
            patch.object(torch.cuda, "current_stream", return_value=main_stream),
            patch.object(torch.cuda, "stream", side_effect=fake_stream_ctx),
            patch.object(kimi_k3, "_add3", side_effect=lambda a, b, c: a + b),
        ):
            out = moe._forward_unfused(x, prefix_sum=None)

        # Numerical check: routed = 3*x[:,:4] cat -> 3, shared = 2*x -> 2, sum = 5.
        self.assertTrue(torch.allclose(out, torch.full_like(x, 5.0)))

        # Entire AG -> MLP -> RS chain ran on alt stream BEFORE routed_experts
        # was enqueued on main stream, with NO main.wait_event before routed_experts
        # and only ONE shared_rs call total.
        rs_calls = [e for e in log if e[1] == "shared_rs"]
        self.assertEqual(rs_calls, [("alt", "shared_rs")])

        experts_idx = log.index(("main", "routed_experts"))
        pre_expert_waits = [
            e for e in log[:experts_idx] if e[0] == "main" and e[1] == "wait_event"
        ]
        self.assertEqual(pre_expert_waits, [])

        # Tail join happens after up_proj on main stream.
        up_idx = log.index(("main", "up_proj"))
        tail_waits = [
            e for e in log[up_idx:] if e[0] == "main" and e[1] == "wait_event"
        ]
        self.assertEqual(len(tail_waits), 1)

    def test_legacy_fenced_side_comm_waits_for_ag_before_experts_and_delays_rs(self):
        moe, log, main_stream, fake_stream_ctx = self._build_moe_stub(
            full_overlap=False, use_mega_moe=False
        )
        x = torch.ones((2, 8), dtype=torch.float32)
        with (
            patch.object(torch.cuda, "current_stream", return_value=main_stream),
            patch.object(torch.cuda, "stream", side_effect=fake_stream_ctx),
            patch.object(kimi_k3, "_add3", side_effect=lambda a, b, c: a + b),
        ):
            out = moe._forward_unfused(x, prefix_sum=None)

        self.assertTrue(torch.allclose(out, torch.full_like(x, 5.0)))
        experts_idx = log.index(("main", "routed_experts"))
        rs_idx = log.index(("alt", "shared_rs"))
        pre_expert_waits = [
            e for e in log[:experts_idx] if e[0] == "main" and e[1] == "wait_event"
        ]
        self.assertEqual(len(pre_expert_waits), 1)
        self.assertGreater(rs_idx, experts_idx)

    def test_mega_moe_keeps_fenced_path_even_when_full_overlap_requested(self):
        moe, log, main_stream, fake_stream_ctx = self._build_moe_stub(
            full_overlap=True, use_mega_moe=True
        )
        self.assertFalse(moe._shared_experts_full_side_overlap)
        x = torch.ones((2, 8), dtype=torch.float32)
        with (
            patch.object(torch.cuda, "current_stream", return_value=main_stream),
            patch.object(torch.cuda, "stream", side_effect=fake_stream_ctx),
            patch.object(kimi_k3, "_add3", side_effect=lambda a, b, c: a + b),
        ):
            out = moe._forward_unfused(x, prefix_sum=None)

        self.assertTrue(torch.allclose(out, torch.full_like(x, 5.0)))
        experts_idx = log.index(("main", "mega_experts"))
        rs_idx = log.index(("alt", "shared_rs"))
        pre_expert_waits = [
            e for e in log[:experts_idx] if e[0] == "main" and e[1] == "wait_event"
        ]
        self.assertEqual(len(pre_expert_waits), 1)
        self.assertGreater(rs_idx, experts_idx)


class TestKimiK3SideStreamMaxTokens(CustomTestCase):
    def test_default_and_env_override(self):
        cfg = SimpleNamespace()
        with (
            patch.object(
                kimi_k3, "get_platform", return_value=SimpleNamespace(is_blackwell=True)
            ),
            patch.object(kimi_k3, "_k31_gb300_tuning", return_value=False),
        ):
            with envs.SGLANG_K3_SIDE_STREAM_MAX_TOKENS.override(0):
                self.assertEqual(kimi_k3._k3_side_stream_max_tokens(cfg), 128)
            with envs.SGLANG_K3_SIDE_STREAM_MAX_TOKENS.override(512):
                self.assertEqual(kimi_k3._k3_side_stream_max_tokens(cfg), 512)

        with (
            patch.object(
                kimi_k3, "get_platform", return_value=SimpleNamespace(is_blackwell=True)
            ),
            patch.object(kimi_k3, "_k31_gb300_tuning", return_value=True),
            envs.SGLANG_K3_SIDE_STREAM_MAX_TOKENS.override(0),
        ):
            self.assertEqual(kimi_k3._k3_side_stream_max_tokens(cfg), 288)

        with (
            patch.object(
                kimi_k3,
                "get_platform",
                return_value=SimpleNamespace(is_blackwell=False),
            ),
            envs.SGLANG_K3_SIDE_STREAM_MAX_TOKENS.override(0),
        ):
            self.assertEqual(kimi_k3._k3_side_stream_max_tokens(cfg), 64)


if __name__ == "__main__":
    unittest.main()
