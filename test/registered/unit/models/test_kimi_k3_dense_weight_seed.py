"""CPU regressions for Kimi-K3 Dense DWDP remote-instance seeds."""

import json
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.environ import envs
from sglang.srt.layers.communication.k3_dense_weight_stream import (
    STAGE_ATTN,
    DenseWeightSpec,
    DenseWeightStream,
    build_dense_layout_plan,
)
from sglang.srt.model_loader import loader as loader_mod
from sglang.srt.model_loader import remote_instance_weight_loader_utils as weight_utils
from sglang.srt.model_loader.remote_instance_weight_loader_utils import (
    SeedTransferEngineInfo,
    UnsupportedWeightLayout,
    register_memory_region_v2,
)
from sglang.srt.runtime_context import get_context, get_model, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from torch import nn

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _projection(index):
    return torch.arange(32, dtype=torch.bfloat16).view(8, 4) + 32 * index


def _cpu_seed(rank=1, *, loaded=True):
    """Three projections share two staging slots and one persistent shard pool."""
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList()
    specs = [DenseWeightSpec(i, STAGE_ATTN, "o_proj", 8, 4, 2) for i in range(3)]
    stream = DenseWeightStream.__new__(DenseWeightStream)
    stream._rank, stream._world_size = rank, 2
    stream._plan = build_dense_layout_plan(specs, rank=rank, world_size=2)
    stream._spec_by_key = {(s.layer_idx, s.stage, s.name): s for s in specs}
    stream._loaded_ranges = {key: [] for key in stream._spec_by_key}
    stream._finalized = False
    stream._pool_slices = {}
    pool = torch.zeros(stream._plan.pool_bytes, dtype=torch.uint8)
    staging = torch.full((2, 8, 4), -1, dtype=torch.bfloat16)
    for key, spec in stream._spec_by_key.items():
        layer = nn.Module()
        model.model.layers.append(layer)
        layer.self_attn = nn.Module()
        proj = layer.self_attn.o_proj = nn.Module()
        proj.weight = nn.Parameter(staging[spec.layer_idx % 2], requires_grad=False)
        offset = stream._plan.pool_offsets[key]
        stream._pool_slices[key] = (
            pool[offset : offset + spec.nbytes // 2].view(torch.bfloat16).view(4, 4)
        )
        stream._install_weight_loader(key, proj)
        if loaded:
            proj.weight.weight_loader(proj.weight, _projection(spec.layer_idx))
    if loaded:
        stream.check_loaded()
        stream._finalized = True
    model.model._dense_weight_stream = stream
    model.model.norm = nn.LayerNorm(8, bias=False)
    return model, pool, stream


class TestDenseWeightSeed(CustomTestCase):
    def test_rdma_registers_persistent_shards_once(self):
        model, pool, stream = _cpu_seed()
        engine = mock.Mock()
        engine.register_memory.return_value = 0
        with mock.patch.object(torch.cuda.memory, "memory_snapshot", return_value=[]):
            manifest, blocks = register_memory_region_v2(model, engine, protocol="rdma")

        norm = model.model.norm.weight
        self.assertEqual(
            manifest["model.norm.weight"],
            (norm.data_ptr(), norm.numel(), norm.element_size()),
        )
        self.assertCountEqual(
            blocks, [(pool.data_ptr(), pool.nbytes), (norm.data_ptr(), norm.nbytes)]
        )
        self.assertCountEqual(
            engine.register_memory.call_args_list, [mock.call(*b) for b in blocks]
        )
        pointers = set()
        for (idx, _, _), shard in stream._pool_slices.items():
            info = manifest[f"model.layers.{idx}.self_attn.o_proj.weight"]
            self.assertEqual(
                info,
                (
                    shard.data_ptr(),
                    shard.numel(),
                    shard.element_size(),
                    None,
                    ["tp_rows_v1", 1, 2, 8, 4, "torch.bfloat16"],
                ),
            )
            pointers.add(info[0])
        self.assertEqual(len(pointers), 3)

    def test_vmm_registration_uses_pool_spans(self):
        model, pool, stream = _cpu_seed()
        del model.model.norm
        engine = mock.Mock()
        engine.register_memory.return_value = 0
        allocation = (pool.data_ptr(), pool.nbytes)
        with (
            mock.patch.object(torch.Tensor, "device", torch.device("cuda")),
            mock.patch(
                "sglang.srt.model_loader.weight_mem_pool.weight_mem_pool_requested",
                return_value=True,
            ),
            mock.patch(
                "sglang.srt.utils.cuda_vmm_utils.is_vmm_pointer", return_value=True
            ),
            mock.patch.object(
                weight_utils, "_unique_allocation_bases", return_value=[allocation]
            ) as bases,
        ):
            manifest, blocks = weight_utils.register_memory_region_vmm(
                model, engine, protocol=weight_utils.MNNVL_PROTOCOL
            )
        shards = list(stream._pool_slices.values())
        bases.assert_called_once_with([(s.data_ptr(), s.nbytes) for s in shards])
        self.assertEqual(
            [info[0] for info in manifest.values()], [s.data_ptr() for s in shards]
        )
        self.assertEqual(blocks, [allocation])
        engine.register_memory.assert_called_once_with(*allocation)

    def test_cuda_ipc_rejected_before_registration(self):
        model, _, _ = _cpu_seed()
        engine = mock.Mock()
        with (
            mock.patch.object(torch.cuda.memory, "memory_snapshot", return_value=[]),
            self.assertRaisesRegex(UnsupportedWeightLayout, "CUDA IPC.*row shard"),
        ):
            register_memory_region_v2(model, engine, protocol="nvlink_intra")
        engine.register_memory.assert_not_called()

    def test_remote_instance_requires_shard_aware_backend(self):
        from sglang.srt.models import kimi_k3

        group = SimpleNamespace(world_size=2)
        parallel = SimpleNamespace(
            attn_tp_size=1, attn_cp_size=1, attn_dp_size=2, tp_group=group
        )
        config = SimpleNamespace(
            load_format="remote_instance",
            remote_instance_weight_loader_backend="transfer_engine",
            remote_instance_weight_loader_start_seed_via_transfer_engine=False,
        )
        with (
            envs.SGLANG_K3_DENSE_DWDP.override("attn"),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(kimi_k3, "get_parallel", return_value=parallel),
            mock.patch.object(kimi_k3, "get_model", return_value=config),
            mock.patch.object(
                kimi_k3,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="prefill"),
            ),
        ):
            expected = (frozenset({STAGE_ATTN}), group)
            for backend in ("nccl", "transfer_engine"):
                config.remote_instance_weight_loader_backend = backend
                with self.subTest(backend=backend):
                    self.assertEqual(kimi_k3._resolve_dense_dwdp_config(), expected)
            config.remote_instance_weight_loader_backend = "modelexpress"
            with self.assertRaises(ValueError):
                kimi_k3._resolve_dense_dwdp_config()

            config.load_format = "safetensors"
            config.remote_instance_weight_loader_backend = "transfer_engine"
            config.remote_instance_weight_loader_start_seed_via_transfer_engine = True
            self.assertEqual(kimi_k3._resolve_dense_dwdp_config(), expected)


class TestDenseWeightReader(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(
            mock.patch.object(torch.cuda.memory, "memory_snapshot", return_value=[])
        )
        self.enterContext(envs.SGLANG_ENABLE_REMOTE_INSTANCE_MR_RELEASE.override(True))
        self.engine = mock.Mock(
            spec=[
                "register_memory",
                "batch_unregister_memory",
                "batch_transfer_sync_read",
            ]
        )
        self.engine.register_memory.return_value = 0
        self.engine.batch_unregister_memory.return_value = 0
        self.source, _, src = _cpu_seed()
        manifest, _ = register_memory_region_v2(
            self.source, self.engine, protocol="rdma"
        )
        self.manifest = json.loads(json.dumps(manifest))
        self.sources = {
            t.data_ptr(): t
            for t in [*src._pool_slices.values(), self.source.model.norm.weight]
        }
        self.reader, _, self.stream = _cpu_seed(loaded=False)
        self.reader.model.norm.weight.data.zero_()
        self.group = mock.Mock(world_size=2, rank_in_group=1)
        self.group.all_gather_object.side_effect = lambda v: (
            [(0, *v[1:]), v] if isinstance(v, tuple) else [v, v]
        )
        self.enterContext(
            get_parallel().override(
                tp_rank=1,
                tp_size=2,
                pp_rank=0,
                world_group=self.group,
                tp_group=self.group,
            )
        )
        self.loader = loader_mod.RemoteInstanceModelLoader(
            LoadConfig(
                load_format=LoadFormat.REMOTE_INSTANCE,
                remote_instance_weight_loader_backend="transfer_engine",
                remote_instance_weight_loader_transfer_engine_protocol="rdma",
                remote_instance_weight_loader_transfer_engine=self.engine,
                tp_rank=1,
            )
        )
        self.disk = self.enterContext(
            mock.patch.object(self.loader, "_fallback_to_disk")
        )

    def _load(self, *, staged=False):
        targets = {}
        for param in self.reader.parameters():
            shard = getattr(param, "_remote_instance_row_shard", None)
            target = shard.tensor if shard else param.detach()
            if not shard and target.ndim == 2:
                target = target.chunk(2)[1]
            targets[target.data_ptr()] = target.view(torch.uint8).flatten()
        buffer = torch.empty(256, dtype=torch.uint8) if staged else None

        def read(session, dst, src, sizes):
            for address, origin, size in zip(dst, src, sizes, strict=True):
                data = self.sources[origin].detach().view(torch.uint8).flatten()
                self.assertEqual(data.numel(), size)
                if buffer is None:
                    targets[address].copy_(data)
                else:
                    offset = address - buffer.data_ptr()
                    buffer[offset : offset + size].copy_(data)
            return 0

        self.engine.batch_transfer_sync_read.side_effect = read
        with (
            envs.SGLANG_ENABLE_REMOTE_INSTANCE_RDMA_STAGING.override(staged),
            mock.patch.object(
                loader_mod, "_get_quantization_config", return_value=None
            ),
            mock.patch.object(
                loader_mod, "_initialize_model", return_value=self.reader
            ),
            mock.patch.object(loader_mod, "_process_weights_after_loading"),
            mock.patch.object(
                loader_mod, "try_register_rdma_staging_buffer", return_value=buffer
            ),
            mock.patch.object(
                loader_mod,
                "get_remote_instance_transfer_engine_info_per_rank",
                return_value=SeedTransferEngineInfo(
                    session_id="seed:1234",
                    weights_info_dict=self.manifest,
                    protocol="rdma",
                ),
            ),
        ):
            return self.loader.load_model(
                model_config=SimpleNamespace(dtype=torch.bfloat16),
                device_config=DeviceConfig("cuda" if staged else "cpu"),
            )

    def test_direct_into_persistent_pool_before_post_load(self):
        self.reader.post_load_weights = mock.Mock(side_effect=self.stream.check_loaded)
        self.assertIs(self._load(), self.reader)
        self.reader.post_load_weights.assert_called_once()
        self.group.all_gather_into_tensor.assert_not_called()
        for (idx, _, _), shard in self.stream._pool_slices.items():
            torch.testing.assert_close(shard, _projection(idx)[4:])
            self.assertTrue(
                (self.reader.model.layers[idx].self_attn.o_proj.weight == -1).all()
            )
        torch.testing.assert_close(
            self.reader.model.norm.weight, self.source.model.norm.weight
        )

    def test_staged_into_replicated_reader_gathers_after_cleanup(self):
        for layer in self.reader.model.layers:
            layer.self_attn.o_proj.weight = nn.Parameter(
                torch.zeros_like(_projection(0))
            )
        self.reader.model._dense_weight_stream = None

        def gather(full, local):
            self.engine.batch_unregister_memory.assert_called_once()
            idx = self.group.all_gather_into_tensor.call_count - 1
            torch.testing.assert_close(local, _projection(idx)[4:])
            self.assertNotEqual(local.data_ptr(), full[4:].data_ptr())
            full[:4].copy_(_projection(idx)[:4])

        self.group.all_gather_into_tensor.side_effect = gather
        self.assertIs(self._load(staged=True), self.reader)
        for idx, layer in enumerate(self.reader.model.layers):
            torch.testing.assert_close(layer.self_attn.o_proj.weight, _projection(idx))

    def test_wrong_rank_or_legacy_staging_falls_back_before_read(self):
        name = "model.layers.2.self_attn.o_proj.weight"
        entry = self.manifest[name]
        entry[4][1] = 0
        for bad in (entry, [entry[0], 32, 2]):
            self.manifest[name] = bad
            self.assertIs(self._load(), self.disk.return_value)
        self.engine.batch_transfer_sync_read.assert_not_called()

    def test_reader_rank_mismatch_falls_back_before_read(self):
        with get_parallel().override(tp_rank=0):
            self.assertIs(self._load(), self.disk.return_value)
        self.engine.batch_transfer_sync_read.assert_not_called()

    def test_inconsistent_peer_plan_never_commits_or_enters_collectives(self):
        self.reader.post_load_weights = mock.Mock()
        for peer in (False, True, (0, 2, b"different plan")):
            self.group.all_gather_object.side_effect = lambda v, peer=peer: (
                [peer, v] if isinstance(v, tuple) else [v, v]
            )
            self.assertIs(self._load(), self.disk.return_value)
        self.assertFalse(any(self.stream._loaded_ranges.values()))
        self.reader.post_load_weights.assert_not_called()
        self.group.all_gather_into_tensor.assert_not_called()

    def test_different_pp_stages_can_have_different_tp_plans(self):
        self.group.world_size = 4
        self.group.all_gather_object.side_effect = None
        self.group.all_gather_object.return_value = [
            (0, 2, b"first"),
            (1, 2, b"first"),
            (0, 2, b"last"),
            (1, 2, b"last"),
        ]
        self.assertTrue(self.loader._all_ranks_succeeded(True))
        self.group.all_gather_object.return_value[-1] = True
        self.assertFalse(self.loader._all_ranks_succeeded(True))


class TestDenseWeightFallback(CustomTestCase):
    def test_dummy_fallback_publishes_format_for_model_construction(self):
        loader = loader_mod.RemoteInstanceModelLoader(
            LoadConfig(load_format=LoadFormat.REMOTE_INSTANCE)
        )
        with (
            get_context().override_server_args(load_format="remote_instance"),
            envs.SGLANG_REMOTE_INSTANCE_FALLBACK_LOAD_FORMAT.override("dummy"),
            mock.patch.object(loader_mod, "get_model_loader") as factory,
            mock.patch.object(torch.cuda, "empty_cache"),
        ):
            factory.return_value.load_model.side_effect = (
                lambda **kw: get_model().load_format
            )
            fmt = loader._fallback_to_disk(
                model_config=mock.Mock(), device_config=DeviceConfig("cpu")
            )
            self.assertEqual(fmt, "dummy")
            self.assertEqual(get_model().load_format, "remote_instance")


class TestDenseWeightBroadcast(CustomTestCase):
    def test_kda_post_load_preserves_broadcast_order(self):
        from sglang.srt.models import kimi_k3

        attn = nn.Module()
        attn.config = SimpleNamespace()
        attn.use_full_rank_gate = True
        attn._bfa_uses_block_fp8 = False
        attn.fused_qkvg_proj = nn.Linear(4, 8, bias=False)
        attn.b_proj = nn.Linear(4, 2, bias=False)
        attn.f_a_proj = nn.Linear(4, 4, bias=False)
        attn.f_b_proj = nn.Linear(4, 6, bias=False)
        before = list(dict(attn.named_parameters()))
        with mock.patch.object(kimi_k3, "_k31_gb300_tuning", return_value=False):
            kimi_k3.KimiK3DeltaAttention._merge_bfa_weights(attn)
        self.assertEqual(list(dict(attn.named_parameters())), before)
        self.assertEqual(attn._bfa_f_b_w.data_ptr(), attn.f_b_proj.weight.data_ptr())

    def test_nccl_materializes_full_weights_and_preserves_reader_rows(self):
        import ctypes

        from sglang.srt.model_executor.model_runner_components import weight_exporter

        _, pool0, _ = _cpu_seed(rank=0)
        seed, pool1, source = _cpu_seed(rank=1)
        seed.model._raw_weight_export_error = "Transient staging"
        source._pool = SimpleNamespace(pool_ptrs=[pool0.data_ptr(), pool1.data_ptr()])
        reader, _, target = _cpu_seed(rank=1, loaded=False)
        reader.model.norm.weight.data.zero_()
        group = object()
        payloads = []

        def memcpy(dst, src, nbytes, kind, stream):
            self.assertEqual(stream, 123)
            self.assertEqual(kind, 4)
            self.assertTrue(
                any(
                    base <= src and src + nbytes <= base + pool0.nbytes
                    for base in source._pool.pool_ptrs
                )
            )
            ctypes.memmove(dst, src, nbytes)
            return 0

        source._memcpy_1d = mock.Mock(side_effect=memcpy)
        exporter = weight_exporter.WeightExporter(
            tp_rank=1,
            tp_size=2,
            gpu_id=1,
            get_model_path=lambda: "",
            get_model=lambda: seed,
            _weights_send_group={"seed_12001_1": group},
        )
        with self.assertRaisesRegex(RuntimeError, "Transient staging"):
            exporter._check_weight_export_supported()

        def send(tensor, *, src, group):
            self.assertEqual(src, 0)
            payloads.append(tensor.detach().clone())

        def receive(tensor, *, src, group):
            self.assertEqual(src, 0)
            tensor.copy_(payloads.pop(0))

        loader = loader_mod.RemoteInstanceModelLoader(
            LoadConfig(
                load_format=LoadFormat.REMOTE_INSTANCE,
                remote_instance_weight_loader_backend="nccl",
                remote_instance_weight_loader_seed_instance_ip="127.0.0.1",
                remote_instance_weight_loader_send_weights_group_ports=[12000, 12001],
                tp_rank=1,
            )
        )
        client = mock.Mock(_model_update_group=group)
        world = mock.Mock(world_size=2)
        world.all_gather_object.return_value = [True, True]

        def post_load():
            world.all_gather_object.assert_called_once_with(True)
            target.check_loaded()

        reader.post_load_weights = mock.Mock(side_effect=post_load)
        with (
            mock.patch.object(weight_exporter, "current_platform"),
            mock.patch.object(loader_mod, "current_platform"),
            mock.patch.object(
                loader_mod.socket, "gethostbyname", return_value="127.0.0.1"
            ),
            mock.patch.object(torch.distributed, "is_initialized", return_value=True),
            mock.patch.object(
                torch.distributed.distributed_c10d, "destroy_process_group"
            ),
            mock.patch.object(
                torch.cuda,
                "current_stream",
                return_value=SimpleNamespace(cuda_stream=123),
            ),
            mock.patch.object(
                torch.distributed, "broadcast", side_effect=send
            ) as broadcast,
            get_parallel().override(world_group=world),
            mock.patch.object(
                loader_mod, "_get_quantization_config", return_value=None
            ),
            mock.patch.object(loader_mod, "_initialize_model", return_value=reader),
            mock.patch.object(loader_mod, "create_remote_connector") as connector,
            mock.patch.object(
                loader_mod,
                "get_connector_type",
                return_value=loader_mod.ConnectorType.INSTANCE,
            ),
        ):
            ok, message = exporter.send_weights_to_remote_instance(
                "127.0.0.1", "12000,12001", "seed"
            )
            self.assertTrue(ok, message)
            self.assertEqual(len(payloads), 4)
            self.assertEqual(source._memcpy_1d.call_count, 6)
            for idx, layer in enumerate(seed.model.layers):
                torch.testing.assert_close(payloads[idx], _projection(idx))
                self.assertTrue((layer.self_attn.o_proj.weight == -1).all())
            torch.testing.assert_close(payloads[-1], seed.model.norm.weight)

            broadcast.side_effect = receive
            connector.return_value.__enter__.return_value = client
            loaded = loader.load_model(
                model_config=SimpleNamespace(dtype=torch.bfloat16),
                device_config=DeviceConfig("cpu"),
            )

        self.assertIs(loaded, reader)
        reader.post_load_weights.assert_called_once()
        self.assertFalse(payloads)
        for (idx, _, _), shard in target._pool_slices.items():
            torch.testing.assert_close(shard, _projection(idx)[4:])
        torch.testing.assert_close(reader.model.norm.weight, seed.model.norm.weight)


if __name__ == "__main__":
    unittest.main()
