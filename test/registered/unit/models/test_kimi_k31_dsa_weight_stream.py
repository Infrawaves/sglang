"""K3.1 prefill-only DWDP. Exercise real model loading and CP batch switching."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch
from torch import nn

from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.environ import envs
from sglang.srt.layers.communication import k31_dsa_weight_stream as dwdp
from sglang.srt.layers.cp import cp_decode_attn_tp as cp
from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.model_loader import loader
from sglang.srt.model_loader import remote_instance_weight_loader_utils as remote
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

    def test_transfer_engine_reader_and_seed(self):
        for fmt, seed in (
            ("auto", True),
            ("remote_instance", True),
            ("remote_instance", False),
        ):
            stream = self._create(
                load_format=fmt,
                remote_instance_weight_loader_backend="transfer_engine",
                remote_instance_weight_loader_start_seed_via_transfer_engine=seed,
            )
            self.assertEqual(stream.group.world_size, 8)

    def test_invalid_prefill_settings_fail_before_weight_loading(self):
        for fields in (
            dict(dcp_size=1),
            dict(enable_prefill_cp=False),
            dict(enable_cp_decode_attn_tp=False),
            dict(cp_strategy="zigzag"),
            dict(
                load_format="remote_instance",
                remote_instance_weight_loader_backend="nccl",
            ),
            dict(
                load_format="remote_instance",
                remote_instance_weight_loader_backend="modelexpress",
            ),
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


def _byte_view(tensors, ptr, size):
    for t in tensors:
        offset = ptr - t.data_ptr()
        if 0 <= offset and offset + size <= t.nbytes:
            raw = t.detach().as_strided((t.numel(),), (1,)).view(torch.uint8)
            return raw.narrow(0, offset, size)
    raise AssertionError("Transfer outside the test tensors")


class TestDsaRemoteInstance(CustomTestCase):
    """Use the real manifest, reader, CP binding and KV absorption on CPU."""

    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(nn.Parameter, "is_cuda", True))
        self.enterContext(patch.object(dwdp, "_PeerPool", _CpuPool))
        self.enterContext(
            patch.object(
                dwdp, "WeightCopyStream", side_effect=lambda **kw: SimpleNamespace(**kw)
            )
        )
        self.enterContext(
            patch.object(torch.cuda.memory, "memory_snapshot", return_value=[])
        )
        self.enterContext(
            patch.object(loader, "_get_quantization_config", return_value=None)
        )
        self.enterContext(patch.object(loader, "_process_weights_after_loading"))
        self.enterContext(envs.SGLANG_ENABLE_REMOTE_INSTANCE_MR_RELEASE.override(True))

    def _mark_shared_down(self, down, role, enabled, *, eligible=True):
        moe = kimi_k3.KimiK3MoE.__new__(kimi_k3.KimiK3MoE)
        nn.Module.__init__(moe)
        moe._shared_experts_tp_comm = eligible
        moe._sbo_shared_overlap = True
        moe.shared_experts = SimpleNamespace(
            gate_up_proj=SimpleNamespace(
                weight=torch.empty(6, 16, dtype=torch.bfloat16),
                quant_method=UnquantizedLinearMethod(),
            ),
            down_proj=SimpleNamespace(
                weight=down, quant_method=UnquantizedLinearMethod()
            ),
        )
        env = envs.SGLANG_K3_SHARED_EXPERTS_WEIGHT_STREAM
        with (
            env.override(enabled),
            patch.object(
                kimi_k3,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_mode=role),
            ),
        ):
            if enabled is None:
                env.clear()
            moe._mark_remote_shared_down()

    def test_shared_down_receive_policy(self):
        for role, enabled, eligible, expected in (
            ("null", True, True, True),
            ("null", None, True, False),
            ("prefill", None, True, True),
            ("prefill", True, True, True),
            ("prefill", False, True, False),
            ("decode", True, True, False),
            ("null", True, False, False),
        ):
            with self.subTest(role=role, enabled=enabled, eligible=eligible):
                down = nn.Parameter(torch.empty(16, 3, dtype=torch.bfloat16))
                self._mark_shared_down(down, role, enabled, eligible=eligible)
                self.assertEqual(
                    getattr(down, "_remote_instance_packed_transpose", False), expected
                )

    def _seed(self, rank, world, gate):
        group = SimpleNamespace(rank_in_group=rank, world_size=world)
        stream = dwdp.DsaWeightStream(group, dummy=False)
        with patch.object(cp, "_global_cp_decode_attn_tp_ctx", _ctx(rank, world)):
            model = _make_model(stream, gate=gate)
            model.load_weights(_checkpoint(gate).items())
        for buf in stream._staging.values():
            buf.fill_(float("nan"))
        # Physical layout of one shared-expert down projection in the IPC pool.
        model.down = nn.Parameter(
            torch.arange(48, dtype=torch.bfloat16).view(3, 16).t(), requires_grad=False
        )
        return model

    def _receive(self, seed, rank, world, gate, *, staged, peer_failed=False):
        ctx = _ctx(rank, world)
        stream = dwdp.DsaWeightStream(
            SimpleNamespace(rank_in_group=rank, world_size=world), dummy=False
        )
        dest = _make_model(stream, gate=gate)
        dest.down = nn.Parameter(
            torch.empty(16, 3, dtype=torch.bfloat16), requires_grad=False
        )
        self._mark_shared_down(dest.down, "null", True)
        seed_engine = Mock()
        seed_engine.register_memory.return_value = 0
        manifest, blocks = remote.register_memory_region_v2(
            seed, seed_engine, protocol="rdma"
        )
        self.assertEqual(
            len(
                {
                    manifest[f"model.layers.{i}.self_attn.q_b_proj.weight"][0]
                    for i in _LAYERS
                }
            ),
            len(_LAYERS),
        )
        info = remote.SeedTransferEngineInfo(
            session_id="seed:1234",
            protocol="rdma",
            weights_info_dict=json.loads(json.dumps(manifest)),
        )
        sources = [t for _, t in remote._iter_manifest_parameters(seed)]
        targets = list(dest.parameters())
        engine = Mock()
        engine.register_memory.return_value = (
            engine.batch_unregister_memory.return_value
        ) = 0

        def scatter(session, addresses, sizes, pointers, *args):
            for dst, src, size in zip(addresses, pointers, sizes, strict=True):
                self.assertTrue(
                    any(base <= src and src + size <= base + n for base, n in blocks)
                )
                _byte_view(targets, dst, size).copy_(_byte_view(sources, src, size))
            return SimpleNamespace(
                drained=True, status=SimpleNamespace(name="COMPLETED")
            )

        engine.scatter_transfer_sync_read_with_ticket.side_effect = scatter
        register = remote.try_register_rdma_staging_buffer

        def register_staging(model, engine):
            buffer = register(model, engine)
            targets.append(buffer)
            return buffer

        cfg = LoadConfig(
            load_format="remote_instance",
            tp_rank=rank,
            remote_instance_weight_loader_backend="transfer_engine",
            remote_instance_weight_loader_start_seed_via_transfer_engine=True,
            remote_instance_weight_loader_transfer_engine_protocol="rdma",
            remote_instance_weight_loader_transfer_engine=engine,
        )
        reader = loader.RemoteInstanceModelLoader(cfg)
        group = Mock(world_size=world)
        group.all_gather_object.side_effect = lambda ok: [ok] * world
        if peer_failed:
            group.all_gather_object.side_effect = [[True, False], [True, True]]
        with (
            get_parallel().override(
                world_group=group, tp_size=world, tp_rank=rank, pp_rank=0
            ),
            envs.SGLANG_ENABLE_REMOTE_INSTANCE_RDMA_STAGING.override(staged),
            patch.object(cp, "_global_cp_decode_attn_tp_ctx", ctx),
            patch.object(loader, "_initialize_model", return_value=dest),
            patch.object(
                loader, "try_register_rdma_staging_buffer", side_effect=register_staging
            ),
            patch.object(
                loader,
                "get_remote_instance_transfer_engine_info_per_rank",
                return_value=info,
            ),
            patch.object(reader, "_fallback_to_disk") as disk,
        ):
            result = reader.load_model(
                model_config=Mock(spec=ModelConfig, dtype=torch.bfloat16),
                device_config=DeviceConfig("cuda"),
            )
        engine.batch_unregister_memory.assert_called_once()
        if peer_failed:
            self.assertIs(result, disk.return_value)
            self.assertTrue(stream._missing)
            dest._setup_shared_weight_stream.assert_not_called()
            return
        disk.assert_not_called()
        self.assertIs(result, dest)
        self.assertFalse(stream._missing)
        dest._setup_shared_weight_stream.assert_called_once()
        self.assertTrue(torch.equal(dest.down, seed.down))
        self.assertEqual(dest.down.stride(), seed.down.stride())
        for buf in stream._staging.values():
            buf.fill_(float("nan"))
        return dest, stream

    def test_same_rank_shards_then_republish(self):
        for world, gate in ((2, False), (4, True), (8, True)):
            weights = _checkpoint(gate)
            for rank in range(world):
                with self.subTest(rank=rank, world=world):
                    seed = self._seed(rank, world, gate)
                    relay, first = self._receive(seed, rank, world, gate, staged=True)
                    _, second = self._receive(relay, rank, world, gate, staged=False)
                    # Compare the per-layer O transposes and both absorbed K/V matrices.
                    for stream in (first, second):
                        self.assertTrue(
                            torch.equal(
                                seed.model._dsa_weight_stream._pool.storage,
                                stream._pool.storage,
                            )
                        )
                    for name, tensor in remote._iter_manifest_parameters(relay):
                        if name in weights:
                            dim = int(name.endswith("o_proj.weight"))
                            self.assertTrue(
                                torch.equal(
                                    tensor, weights[name].chunk(world, dim)[rank]
                                )
                            )

    def test_failed_vote_does_not_commit_reader_shards(self):
        seed = self._seed(0, 2, True)
        self._receive(seed, 0, 2, True, staged=False, peer_failed=True)


if __name__ == "__main__":
    unittest.main()
