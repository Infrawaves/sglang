"""K3.1 prefill-only DWDP. Exercise real model loading and CP batch switching."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch
from torch import nn

from sglang.srt.environ import envs
from sglang.srt.layers.communication import k31_dsa_weight_stream as dwdp
from sglang.srt.layers.cp import cp_decode_attn_tp as cp
from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.models import kimi_k3
from sglang.srt.runtime_context import get_context, get_parallel, override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class TestDsaWeightStreamPolicy(CustomTestCase):
    def test_only_explicit_pd_prefill_may_enable(self):
        for enabled, role in ((False, "prefill"), (True, "decode"), (True, "null")):
            with (
                self.subTest(enabled=enabled, role=role),
                envs.SGLANG_K31_DSA_DWDP.override(enabled),
                patch.object(
                    dwdp,
                    "get_disagg",
                    return_value=SimpleNamespace(disaggregation_mode=role),
                ),
                patch.object(dwdp, "get_parallel") as parallel,
            ):
                self.assertIsNone(dwdp.create_dsa_weight_stream(None))
                parallel.assert_not_called()

    def _create(self, **overrides):
        args = dict(
            tp_size=8,
            attn_cp_size=8,
            dcp_size=8,
            device="cuda",
            disaggregation_mode="prefill",
            enable_prefill_cp=True,
            cp_strategy="interleave",
            enable_cp_decode_attn_tp=True,
        )
        args.update(overrides)
        group = SimpleNamespace(world_size=8, rank_in_group=0, ranks=list(range(8)))
        with (
            envs.SGLANG_K31_DSA_DWDP.override(True),
            get_context().override_server_args(**args),
            override_platform(is_cuda=True, is_hip=False),
            get_parallel().override(tp_group=group, attn_cp_group=group),
        ):
            return dwdp.create_dsa_weight_stream(SimpleNamespace(dsa_config={}))

    def test_dsa_opt_in_is_independent_of_shared_expert_tp(self):
        for shared in (False, True):
            with envs.SGLANG_K3_SHARED_EXPERTS_WEIGHT_STREAM.override(shared):
                stream = self._create(shared_experts_tp_size=4 if shared else None)
                self.assertEqual(stream.group.world_size, 8)

    def test_invalid_prefill_settings_fail_before_weight_loading(self):
        for fields in (
            dict(dcp_size=1),
            dict(enable_prefill_cp=False),
            dict(enable_cp_decode_attn_tp=False),
            dict(cp_strategy="zigzag"),
            dict(load_format="remote_instance"),
            dict(startup_weight_load_mode="overlap"),
            dict(weight_cache_mode="daemon"),
            dict(enable_memory_saver=True),
        ):
            with (
                self.subTest(**fields),
                self.assertRaisesRegex(ValueError, "SGLANG_K31_DSA_DWDP"),
            ):
                self._create(**fields)


# Small, non-square tensors. Rows in KV-B alternate K and V per head.
_HEADS = 8
_SHAPES = {
    "q_b_proj": (_HEADS * 6, 12),
    "kv_b_proj": (_HEADS * 7, 8),
    "g_proj": (_HEADS * 3, 16),
    "o_proj": (16, _HEADS * 3),
}
_LAYERS = (1, 4, 7)


def _module(cls):
    obj = cls.__new__(cls)
    nn.Module.__init__(obj)
    return obj


def _make_model(stream, *, device="cpu", gate=True):
    # Keep the real Kimi weight loader, KV absorption and maybe_use_decode_attn_tp.
    # Omit unrelated modules and kernels.
    model = _module(kimi_k3.KimiK3LinearForCausalLM)
    model.model = nn.Module()
    model.model._dsa_weight_stream = stream
    model.model.layers = nn.ModuleList()
    model.model.start_layer = 0
    model.model.end_layer = _LAYERS[-1] + 1
    model.config = SimpleNamespace(
        linear_attn_config={"use_full_rank_gate": True},
        is_moe=False,
        num_hidden_layers=model.model.end_layer,
        full_attention_layer_ids=_LAYERS,
        is_kda_layer=lambda i: i not in _LAYERS,
        dsa_config=None,
    )
    model._setup_shared_weight_stream = Mock()
    for i in range(model.model.end_layer):
        layer = nn.Module()
        model.model.layers.append(layer)
        layer.use_attn_residuals = False
        layer.mlp = nn.Identity()
        if i not in _LAYERS:
            layer.self_attn = nn.Identity()
            continue
        attn = layer.self_attn = _module(kimi_k3.KimiK3MLAAttention)
        attn.layer_id = i
        attn.use_dsa = attn.defer_cp_decode_attn_tp = True
        attn.num_heads = attn.num_local_heads = _HEADS
        attn.qk_nope_head_dim, attn.v_head_dim, attn.q_lora_rank = 4, 3, 12
        attn.use_output_gate = gate
        attn.indexer = None
        # These projections are already replicated with normal TP.
        attn.fused_qkv_a_proj_with_mqa = nn.Linear(16, 24, bias=False, device=device)
        attn.attn_mqa = SimpleNamespace(tp_q_head_num=_HEADS)
        for name, shape in _SHAPES.items():
            if not gate and name == "g_proj":
                continue
            row = name == "o_proj"
            proj = _module(RowParallelLinear if row else ColumnParallelLinear)
            proj.input_size_per_partition = shape[1]
            proj.output_size_per_partition = shape[0]
            proj.use_decode_attn_tp = proj.reduce_results = False
            proj.quant_method = UnquantizedLinearMethod()
            proj.weight = nn.Parameter(
                torch.empty(shape, device=device, dtype=torch.bfloat16),
                requires_grad=False,
            )
            setattr(attn, name, proj)
        stream.shard_layer(attn)
    return model


def _ctx(rank, world):
    with patch.object(
        cp,
        "get_parallel",
        return_value=SimpleNamespace(
            enable_cp_decode_attn_tp=True,
            attn_cp_size=world,
            attn_cp_rank=rank,
        ),
    ):
        return cp.CpDecodeAttnTpContext()


def _checkpoint(gate=True):
    gen = torch.Generator().manual_seed(3)
    return {
        f"model.layers.{i}.self_attn.{name}.weight": torch.randn(
            shape, generator=gen, dtype=torch.bfloat16
        )
        for i in _LAYERS
        for name, shape in _SHAPES.items()
        if gate or name != "g_proj"
    }


class _CpuPool:
    def __init__(self, group, nbytes, device_id):
        self.size = nbytes
        self.storage = torch.empty(nbytes, dtype=torch.uint8)

    def connect(self, layout):
        return []


class TestDsaWeightStream(CustomTestCase):
    def _load(self, rank, world, gate, weights):
        stream = dwdp.DsaWeightStream(
            SimpleNamespace(rank_in_group=rank, world_size=world), dummy=False
        )
        ctx = _ctx(rank, world)
        with (
            patch.object(nn.Parameter, "is_cuda", True),
            patch.object(cp, "_global_cp_decode_attn_tp_ctx", ctx),
            patch.object(dwdp, "_PeerPool", _CpuPool),
            patch.object(
                dwdp, "WeightCopyStream", side_effect=lambda **kw: SimpleNamespace(**kw)
            ),
        ):
            model = _make_model(stream, gate=gate)
            for name, p in model.named_parameters():
                if "fused_qkv_a_proj_with_mqa" in name:
                    self.assertEqual(p.shape, (24, 16))
                else:
                    self.assertEqual(p.numel() * world, weights[name].numel())
            model.load_weights(weights.items())
        model._setup_shared_weight_stream.assert_called_once()
        return model, ctx, stream

    def test_full_heads_and_ordinary_batches_share_no_weight_storage(self):
        for world, gate in ((2, False), (4, True), (8, True)):
            weights = _checkpoint(gate)
            ranks = [self._load(rank, world, gate, weights) for rank in range(world)]
            pools = [
                stream._pool.storage.view(torch.bfloat16) for _, _, stream in ranks
            ]
            for rank, (model, ctx, stream) in enumerate(ranks):
                copies = stream._copies
                for slot, i in enumerate(_LAYERS):
                    attn = model.model.layers[i].self_attn
                    with self.subTest(world=world, rank=rank, layer=i):
                        plan = copies.plans[slot]
                        self.assertEqual(plan[-1].src_rank, rank)
                        for op in plan:
                            copies.staging[op.dst].view(-1).narrow(
                                0, op.dst_offset, op.count
                            ).copy_(
                                pools[op.src_rank].narrow(0, op.src_offset, op.count)
                            )
                        prefix = f"model.layers.{i}.self_attn."
                        raw = weights[prefix + "kv_b_proj.weight"]
                        k, v = raw.view(_HEADS, 7, 8).split([4, 3], dim=1)
                        ref = [(attn.w_kc, k, 0), (attn.w_vc, v.transpose(1, 2), 0)]
                        for name in ("q_b_proj", "o_proj", "g_proj"):
                            if hasattr(attn, name):
                                ref.append(
                                    (
                                        getattr(attn, name).weight,
                                        weights[prefix + name + ".weight"],
                                        int(name == "o_proj"),
                                    )
                                )
                        for actual, expected, _ in ref:
                            self.assertTrue(torch.equal(actual, expected))
                        self.assertTrue(
                            torch.equal(attn.kv_b_proj.weight, raw.chunk(world)[rank])
                        )
                        # Overwrite the staging buffer before the first ordinary
                        # batch. Lazily slicing it would cache the wrong layer.
                        for buf in copies.staging.values():
                            buf.fill_(float("nan"))
                        with (
                            patch.object(cp, "_global_cp_decode_attn_tp_ctx", ctx),
                            patch.object(cp, "dsa_use_prefill_cp", return_value=False),
                            attn.maybe_use_decode_attn_tp(
                                SimpleNamespace(cp_active=False)
                            ),
                        ):
                            self.assertEqual(attn.num_local_heads, _HEADS // world)
                            for actual, expected, dim in ref[2:]:
                                self.assertTrue(
                                    torch.equal(
                                        actual, expected.chunk(world, dim)[rank]
                                    )
                                )
                            self.assertTrue(
                                torch.equal(attn.w_kc, k.chunk(world)[rank])
                            )
                            self.assertTrue(
                                torch.equal(
                                    attn.w_vc, v.chunk(world)[rank].transpose(1, 2)
                                )
                            )
                        self.assertEqual(attn.num_local_heads, _HEADS)
                        self.assertTrue(torch.isnan(attn.q_b_proj.weight).all())
                        self.assertTrue(torch.isnan(attn.w_vc).all())
                with self.assertRaisesRegex(RuntimeError, "reload"):
                    model.load_weights([])
                with self.assertRaisesRegex(RuntimeError, "reload"):
                    model.post_load_weights()

    def test_missing_and_wrong_shape_are_rejected(self):
        group = SimpleNamespace(rank_in_group=1, world_size=2)
        with patch.object(nn.Parameter, "is_cuda", True):
            stream = dwdp.DsaWeightStream(group, dummy=False)
            model = _make_model(stream)
        weights = _checkpoint()
        name = next(iter(weights))
        with self.assertRaisesRegex(ValueError, "expected"):
            model.load_weights([(name, weights[name][:1])])
        del weights[name]
        with self.assertRaisesRegex(ValueError, "missing DSA weights"):
            model.load_weights(weights.items())

    def test_prefetch_around_full_head_attention_only(self):
        model, ctx, stream = self._load(0, 2, False, _checkpoint(False))
        events = stream._copies = Mock()
        layers = [model.model.layers[i].self_attn for i in _LAYERS]
        with (
            patch.object(cp, "_global_cp_decode_attn_tp_ctx", ctx),
            patch.object(
                kimi_k3.DeepseekV2AttentionMLA,
                "forward",
                side_effect=lambda *args: events.attention(),
            ),
        ):
            stream.prefetch_first()
            for attn in layers:
                attn(None, torch.empty(2, 16), None, None)
            self.assertEqual(
                events.mock_calls,
                [
                    call.prefetch(0),
                    call.acquire(0),
                    call.attention(),
                    call.prefetch(1),
                    call.acquire(1),
                    call.attention(),
                    call.prefetch(2),
                    call.acquire(2),
                    call.attention(),
                ],
            )
            events.reset_mock()
            layers[0](None, torch.empty(0, 16), None, None)
            ctx.use_decode_attn_tp = True
            layers[0](None, torch.empty(2, 16), None, None)
            self.assertEqual(events.mock_calls, [call.attention(), call.attention()])

    def test_non_dsa_and_quantized_projections_cannot_be_sharded(self):
        group = SimpleNamespace(rank_in_group=0, world_size=2)
        stream = dwdp.DsaWeightStream(group, dummy=True)
        with self.assertRaisesRegex(ValueError, "DSA heads"):
            stream.shard_layer(SimpleNamespace(use_dsa=False))
        attn = SimpleNamespace(
            use_dsa=True,
            defer_cp_decode_attn_tp=True,
            num_heads=8,
            layer_id=1,
            use_output_gate=False,
            q_b_proj=SimpleNamespace(quant_method=object()),
        )
        with self.assertRaisesRegex(ValueError, "q_b_proj"):
            stream.shard_layer(attn)


if __name__ == "__main__":
    unittest.main()
