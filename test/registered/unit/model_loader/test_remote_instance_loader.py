"""CPU tests for remote-instance loader configuration and weight transfers."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch

import sglang.srt.model_loader.loader as loader_mod
import sglang.srt.model_loader.remote_instance_weight_loader_utils as weight_utils
from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.environ import envs
from sglang.srt.model_executor.model_runner_components.remote_instance_weight_transporter import (
    RemoteInstanceWeightTransporter,
    _TransportEndpoint,
)
from sglang.srt.model_loader.remote_instance_weight_loader_utils import (
    RemoteInstanceWeightLoaderBackend,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

EXTRA_CONFIG = {"enable_multithread_load": True, "num_threads": 64}

# ServerArgs forwards the backend as a plain str, so every case covers both that
# and the enum member; the loader's comparison holds only via the str mixin.
MODELEXPRESS_BACKENDS = (
    RemoteInstanceWeightLoaderBackend.MODELEXPRESS,
    "modelexpress",
)
OTHER_BACKENDS = (
    RemoteInstanceWeightLoaderBackend.NCCL,
    "nccl",
    RemoteInstanceWeightLoaderBackend.TRANSFER_ENGINE,
    "transfer_engine",
)
ALL_BACKENDS = MODELEXPRESS_BACKENDS + OTHER_BACKENDS


def _load_config(backend, extra_config=None):
    return LoadConfig(
        load_format=LoadFormat.REMOTE_INSTANCE,
        model_loader_extra_config=extra_config or {},
        remote_instance_weight_loader_backend=backend,
    )


class TestRemoteInstanceModelLoaderExtraConfig(CustomTestCase):
    def test_modelexpress_backend_rejects_unknown_extra_config_key(self):
        for backend in MODELEXPRESS_BACKENDS:
            with self.subTest(backend=backend):
                with self.assertRaises(ValueError):
                    loader_mod.RemoteInstanceModelLoader(
                        _load_config(backend, {"num_thread": 64})
                    )

    def test_other_backends_reject_extra_config(self):
        for backend in OTHER_BACKENDS:
            with self.subTest(backend=backend):
                with self.assertRaises(ValueError):
                    loader_mod.RemoteInstanceModelLoader(
                        _load_config(backend, EXTRA_CONFIG)
                    )


class TestRemoteInstancePipelineRanks(CustomTestCase):
    def test_stages_sharing_a_tp_rank_keep_distinct_manifests(self):
        """PP1 used to overwrite PP0's embedding with its own output head."""
        stages = (("embed_tokens", "rdma"), ("lm_head", "tcp"))
        manifests = {}

        def publish(url, *, json, timeout):
            info = json["transfer_engine_info"]
            manifests[json["tp_rank"]] = [
                info["session_id"],
                info["weights_info_dict"],
                info["protocol"],
            ]
            return Mock(status_code=200)

        def fetch(url, *, params, headers, timeout):
            self.assertEqual(
                url, "http://127.0.0.1:30000/remote_instance_transfer_engine_info"
            )
            self.assertEqual(headers, {"Authorization": "Bearer test-admin"})
            self.assertTrue(all(0 < seconds <= 10 for seconds in timeout))
            response = Mock(status_code=200)
            response.json.return_value = {
                "remote_instance_transfer_engine_info": manifests[params["rank"]]
            }
            return response

        with (
            get_context().override_server_args(
                tp_size=8,
                pp_size=2,
                admin_api_key="test-admin",
                remote_instance_weight_loader_seed_instance_ip="127.0.0.1",
                remote_instance_weight_loader_seed_instance_service_port=30000,
            ),
            patch("requests.put", side_effect=publish),
            patch("requests.get", side_effect=fetch),
            patch.dict("os.environ", SGLANG_HOST_IP="127.0.0.1"),
        ):
            for pp, (name, protocol) in enumerate(stages):
                with get_parallel().override(pp_rank=pp, tp_rank=3):
                    seed = RemoteInstanceWeightTransporter(get_model=Mock(), gpu_id=3)
                seed.endpoints[protocol] = _TransportEndpoint(
                    protocol=protocol,
                    engine=None,
                    session_id=f"seed:{1000 + pp}",
                    weight_info={name: (1234, 1, 4)},
                )
                seed._register_to_engine_info_bootstrap()
            self.assertEqual(set(manifests), {3, 11})

            for pp, (name, protocol) in enumerate(stages):
                with get_parallel().override(pp_rank=pp, tp_rank=3):
                    model = torch.nn.Module()
                    model.register_parameter(name, torch.nn.Parameter(torch.zeros(1)))
                    client = RemoteInstanceWeightTransporter(
                        get_model=Mock(return_value=model), gpu_id=3
                    )
                    self.assertEqual(client._probe_seed_protocols(), (protocol,))
                    config = LoadConfig(
                        load_format=LoadFormat.REMOTE_INSTANCE,
                        remote_instance_weight_loader_backend="transfer_engine",
                        remote_instance_weight_loader_transfer_engine_protocol=protocol,
                        tp_rank=3,
                    )
                    loader = loader_mod.RemoteInstanceModelLoader(config)
                    engine = Mock(spec=["batch_transfer_sync_read"])
                    engine.batch_transfer_sync_read.return_value = 0
                    self.assertTrue(
                        loader.load_model_from_remote_instance_by_transfer_engine(
                            model, engine, "http://127.0.0.1:30000", config.tp_rank
                        )
                    )


class TestRemoteInstanceFallback(CustomTestCase):
    def test_seed_timeout_disables_transfer(self):
        with (
            get_context().override_server_args(admin_api_key=None),
            patch("requests.get", side_effect=weight_utils.requests.Timeout) as get,
        ):
            self.assertIsNone(
                weight_utils.get_remote_instance_transfer_engine_info_per_rank(
                    "http://seed:30000", 0
                )
            )
        self.assertEqual(get.call_args.kwargs["headers"], {})
        connect, read = get.call_args.kwargs["timeout"]
        self.assertGreater(connect, 0)
        self.assertGreater(read, 0)

    def test_disk_fallback_preserves_load_group(self):
        cfg = _load_config("transfer_engine")
        cfg.load_group = Mock()
        cfg.draft_model_idx = 1
        loader = loader_mod.RemoteInstanceModelLoader(cfg)
        with (
            patch.object(loader_mod, "get_model_loader") as get_loader,
            patch.object(torch.cuda, "empty_cache"),
        ):
            loader._fallback_to_disk(
                model_config=Mock(spec=ModelConfig), device_config=DeviceConfig("cpu")
            )
        self.assertIs(get_loader.call_args.args[0].load_group, cfg.load_group)
        self.assertEqual(get_loader.call_args.args[0].draft_model_idx, 1)

    def test_only_draft_stage_votes_before_disk_fallback(self):
        # Other PP stages never construct the draft, so they cannot join a vote.
        world = Mock(world_size=4)
        stage = Mock(world_size=2)
        cfg = _load_config("transfer_engine")
        cfg.load_group = stage
        stage.all_gather_object.side_effect = lambda ok: [ok, ok]
        world.all_gather_object.side_effect = lambda ok: [ok] * 4
        loader = loader_mod.RemoteInstanceModelLoader(cfg)
        with (
            get_context().override_server_args(tp_size=2, pp_size=2),
            get_parallel().override(world_group=world, tp_rank=0, pp_rank=1),
            patch.object(loader_mod, "_get_quantization_config", return_value=None),
            patch.object(
                loader_mod, "_initialize_model", return_value=torch.nn.Identity()
            ),
            patch.object(loader, "_fallback_to_disk") as fallback,
        ):
            loaded = loader.load_model(
                model_config=Mock(spec=ModelConfig, dtype=torch.float32),
                device_config=DeviceConfig("cpu"),
            )
        self.assertIs(loaded, fallback.return_value)
        world.all_gather_object.assert_not_called()
        self.assertEqual(
            stage.all_gather_object.call_args_list, [call(False), call(True)]
        )

    def test_peer_failure_skips_collective_post_load(self):
        """K3 cannot exchange IPC handles with a peer already loading from disk."""

        class Stage(torch.nn.Module):
            initialized = False

            def post_load_weights(self):
                self.initialized = True

        cfg = _load_config("transfer_engine")
        cfg.tp_rank = 0
        engine = Mock(spec=["batch_transfer_sync_read"])
        engine.batch_transfer_sync_read.return_value = 0
        cfg.remote_instance_weight_loader_transfer_engine = engine
        cfg.remote_instance_weight_loader_transfer_engine_protocol = "rdma"
        response = Mock(status_code=200)
        response.json.return_value = {
            "remote_instance_transfer_engine_info": [
                "seed:1001",
                {"w": (1234, 1, 4)},
                "rdma",
            ]
        }
        loader = loader_mod.RemoteInstanceModelLoader(cfg)
        group = Mock(world_size=2)
        group.all_gather_object.side_effect = lambda result: [result, peer_ok]
        for peer_ok in (True, False):
            model = Stage()
            model.w = torch.nn.Parameter(torch.zeros(1))
            disk = Stage()
            with (
                self.subTest(peer_ok=peer_ok),
                get_context().override_server_args(tp_size=2),
                get_parallel().override(world_group=group, tp_rank=0, pp_rank=0),
                patch.object(loader_mod, "_get_quantization_config", return_value=None),
                patch.object(loader_mod, "_initialize_model", return_value=model),
                patch.object(
                    loader_mod, "register_memory_region", return_value=({}, [])
                ),
                patch("requests.get", return_value=response),
                patch.object(loader, "_fallback_to_disk", return_value=disk),
            ):
                loaded = loader.load_model(
                    model_config=Mock(spec=ModelConfig, dtype=torch.float32),
                    device_config=DeviceConfig("cpu"),
                )
                self.assertIs(loaded, model if peer_ok else disk)
                self.assertEqual(model.initialized, peer_ok)

    def test_drain_precedes_release_and_fallback(self):
        """An expired synchronous wait may leave the device writing to the model."""
        for outcome in ("COMPLETED", "FAILED_DRAINED", "COMPLETION_UNKNOWN", "raised"):
            with self.subTest(outcome=outcome):
                self._check_drain(outcome)

    def _check_drain(self, outcome):
        events = []
        ticket = SimpleNamespace(drained=False)

        def drain(timeout_ms):
            self.assertGreater(timeout_ms, 0)
            events.append("drain")
            if outcome == "raised":
                raise RuntimeError("completion query failed")
            ticket.drained = outcome != "COMPLETION_UNKNOWN"
            ticket.status = SimpleNamespace(name=outcome)

        ticket.drain = drain
        engine = Mock()
        engine.scatter_transfer_sync_read_with_ticket.return_value = ticket
        cfg = _load_config("transfer_engine")
        cfg.tp_rank = 0
        cfg.remote_instance_weight_loader_transfer_engine = engine
        cfg.remote_instance_weight_loader_transfer_engine_protocol = "rdma"
        loader = loader_mod.RemoteInstanceModelLoader(cfg)
        model = torch.nn.Linear(1, 1, bias=False)
        seed = weight_utils.SeedTransferEngineInfo(
            session_id="seed:1234",
            weights_info_dict={"weight": (4096, 1, 4)},
            protocol="rdma",
        )
        with (
            get_parallel().override(
                world_group=Mock(world_size=1), tp_size=1, tp_rank=0, pp_rank=0
            ),
            patch.object(weight_utils, "_undrained_weight_reads", []) as pending,
            patch.object(loader_mod, "_get_quantization_config", return_value=None),
            patch.object(loader_mod, "_initialize_model", return_value=model),
            patch.object(loader_mod, "register_memory_region", return_value=({}, [])),
            patch.object(
                loader_mod,
                "get_remote_instance_transfer_engine_info_per_rank",
                return_value=seed,
            ),
            patch.object(
                loader_mod,
                "post_load_weights",
                side_effect=lambda *_: events.append("post"),
            ),
            patch.object(
                loader_mod,
                "deregister_memory_region",
                side_effect=lambda *a, **kw: events.append("release") or True,
            ),
            patch.object(
                loader,
                "_fallback_to_disk",
                side_effect=lambda **kw: events.append("disk"),
            ),
        ):
            kwargs = {
                "model_config": Mock(spec=ModelConfig, dtype=torch.float32),
                "device_config": DeviceConfig("cpu"),
            }
            if outcome in ("raised", "COMPLETION_UNKNOWN"):
                with self.assertRaisesRegex(RuntimeError, "still be in flight"):
                    loader.load_model(**kwargs)
                self.assertEqual(events, ["drain"])
                self.assertEqual(pending, [(model, engine, ticket)])
            else:
                loader.load_model(**kwargs)
                self.assertEqual(pending, [])
                expected = (
                    ["release", "post"]
                    if outcome == "COMPLETED"
                    else ["release", "disk"]
                )
                self.assertEqual(events, ["drain", *expected])
            engine.batch_transfer_sync_read.assert_not_called()

    def test_peer_with_unfinished_dma_stops_every_rank(self):
        group = Mock(world_size=2)
        group.all_gather_object.return_value = [True, None]
        with (
            get_parallel().override(world_group=group),
            self.assertRaisesRegex(RuntimeError, r"ranks \[1\]"),
        ):
            loader_mod.RemoteInstanceModelLoader(
                _load_config("transfer_engine")
            )._all_ranks_succeeded(True)

    def test_legacy_failure_does_not_assume_dma_finished(self):
        engine = Mock(spec=["batch_transfer_sync_read"])
        engine.batch_transfer_sync_read.return_value = -1
        model = object()
        with patch.object(weight_utils, "_undrained_weight_reads", []) as pending:
            with self.assertRaises(weight_utils.UndrainedWeightRead):
                weight_utils.read_rdma_weight_batch(
                    model, engine, "seed:1", [8], [16], [4]
                )
            self.assertEqual(pending, [(model, engine, None)])


class TestRemoteInstanceRdmaStaging(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.model = torch.nn.Module()
        self.backing = torch.full((40005,), -1, dtype=torch.int32)
        self.model.large = torch.nn.Parameter(self.backing[2:-3], requires_grad=False)
        self.model.empty = torch.nn.Parameter(torch.empty(0))
        self.model.scalar = torch.nn.Parameter(torch.tensor(-1.0))
        self.model.tail = torch.nn.Parameter(torch.zeros(11, dtype=torch.bfloat16))
        self.engine = Mock()
        self.engine.register_memory.return_value = 0
        self.engine.batch_unregister_memory.return_value = 0
        self.cfg = _load_config("transfer_engine")
        self.cfg.remote_instance_weight_loader_transfer_engine_protocol = "rdma"
        self.cfg.remote_instance_weight_loader_transfer_engine = self.engine
        self.cfg.tp_rank = 0
        self.loader = loader_mod.RemoteInstanceModelLoader(self.cfg)
        self.seed = weight_utils.SeedTransferEngineInfo(
            session_id="seed:1234",
            weights_info_dict={
                name: (i << 24, t.numel(), t.element_size())
                for i, (name, t) in enumerate(self.model.named_parameters(), 1)
            },
            protocol="rdma",
        )
        self.enterContext(
            get_parallel().override(
                world_group=Mock(world_size=1),
                tp_size=1,
                tp_rank=0,
                pp_rank=0,
            )
        )
        self.enterContext(
            envs.SGLANG_ENABLE_REMOTE_INSTANCE_RDMA_STAGING.override(True)
        )
        self.enterContext(envs.SGLANG_ENABLE_REMOTE_INSTANCE_MR_RELEASE.override(True))
        # Exercise the CUDA staging selection with CPU-backed test parameters.
        self.enterContext(patch.object(torch.nn.Parameter, "is_cuda", True))
        self.enterContext(patch.object(weight_utils, "_RDMA_BATCH_BYTES", 70001))
        self.enterContext(
            patch.object(loader_mod, "_get_quantization_config", return_value=None)
        )
        self.enterContext(
            patch.object(loader_mod, "_initialize_model", return_value=self.model)
        )
        self.enterContext(
            patch.object(
                loader_mod,
                "get_remote_instance_transfer_engine_info_per_rank",
                return_value=self.seed,
            )
        )
        self.direct = self.enterContext(
            patch.object(loader_mod, "register_memory_region", return_value=({}, []))
        )
        self.disk = self.enterContext(patch.object(self.loader, "_fallback_to_disk"))

    def _load(self):
        # The real loader selects staging for CUDA. The model, storage views
        # and copy operations run on CPU in these tests.
        return self.loader.load_model(
            model_config=Mock(spec=ModelConfig, dtype=torch.float32),
            device_config=DeviceConfig("cuda"),
        )

    def test_byte_exact_across_batches_and_storage_offsets(self):
        payloads = {
            i: torch.arange(t.numel() * t.element_size(), dtype=torch.uint8) + i
            for i, t in enumerate(self.model.parameters(), 1)
        }
        staging = torch.empty(70001, dtype=torch.uint8)
        base = staging.data_ptr()
        reads = []

        def scatter(session, dst, caps, src, *unused):
            reads.append(sum(caps))
            for address, remote, size in zip(dst, src, caps, strict=True):
                index, offset = divmod(remote, 1 << 24)
                pos = address - base
                self.assertGreaterEqual(pos, 0)
                self.assertLessEqual(pos + size, staging.numel())
                staging[pos : pos + size].copy_(payloads[index][offset : offset + size])
            return SimpleNamespace(
                drained=True, status=SimpleNamespace(name="COMPLETED")
            )

        self.engine.scatter_transfer_sync_read_with_ticket.side_effect = scatter
        with patch("torch.empty", return_value=staging):
            self.assertIs(self._load(), self.model)
        self.assertEqual(reads, [65536, 70001, 24489])
        for i, t in enumerate(self.model.parameters(), 1):
            self.assertTrue(
                torch.equal(t.detach().reshape(-1).view(torch.uint8), payloads[i])
            )
        self.assertEqual(self.backing[:2].tolist(), [-1, -1])
        self.assertEqual(self.backing[-3:].tolist(), [-1] * 3)
        self.engine.register_memory.assert_called_once_with(base, 70001)
        self.engine.batch_unregister_memory.assert_called_once_with([base])
        self.assertIsNone(self.loader.remote_instance_transfer_engine_weight_info)
        self.direct.assert_not_called()
        self.disk.assert_not_called()

    def test_rejects_gaps_and_overlap_before_submitting_any_batch(self):
        # The first parameter alone fills multiple batches. Validate the final
        # parameter before writing even the first byte.
        for view in (torch.ones(11, 2)[:, 0], torch.ones(1).expand(11)):
            self.model.tail = torch.nn.Parameter(view, requires_grad=False)
            self.seed.weights_info_dict["tail"] = (4 << 24, 11, view.element_size())
            for staged in (False, True):
                with (
                    self.subTest(stride=view.stride(), staged=staged),
                    envs.SGLANG_ENABLE_REMOTE_INSTANCE_RDMA_STAGING.override(staged),
                ):
                    self.assertIs(self._load(), self.disk.return_value)
                    self.engine.register_memory.assert_not_called()
                    self.engine.scatter_transfer_sync_read_with_ticket.assert_not_called()
                    self.engine.batch_transfer_sync_read.assert_not_called()
                    self.assertIsNone(
                        self.loader.remote_instance_transfer_engine_weight_info
                    )

    def test_missing_engine_votes_for_fallback(self):
        group = Mock(world_size=2)
        group.all_gather_object.side_effect = lambda result: [result, True]
        self.cfg.remote_instance_weight_loader_transfer_engine = None
        with get_parallel().override(world_group=group):
            self.assertIs(self._load(), self.disk.return_value)
        self.assertIs(group.all_gather_object.call_args_list[0].args[0], False)
        self.direct.assert_not_called()

    def test_post_load_error_does_not_enter_another_collective(self):
        group = Mock(world_size=2)
        group.all_gather_object.side_effect = lambda result: [result, True]
        self.engine.scatter_transfer_sync_read_with_ticket.return_value = (
            SimpleNamespace(drained=True, status=SimpleNamespace(name="COMPLETED"))
        )

        def fail_before_gather(model):
            group.all_gather_object.reset_mock()
            raise RuntimeError("failed before IPC gather")

        with (
            get_parallel().override(world_group=group),
            patch.object(loader_mod, "post_load_weights", fail_before_gather),
            self.assertRaisesRegex(RuntimeError, "failed before IPC gather"),
        ):
            self._load()
        group.all_gather_object.assert_not_called()
        self.disk.assert_not_called()

    def test_only_cuda_parameters_can_use_staging(self):
        with patch.object(torch.nn.Parameter, "is_cuda", False):
            self.assertIsNone(
                weight_utils.try_register_rdma_staging_buffer(self.model, self.engine)
            )
        self.engine.register_memory.assert_not_called()

    def test_fabric_weight_pool_skips_staging(self):
        # The staging region is temporary; allocating it inside the fabric weight
        # mem pool would consume cuMemCreate memory for the life of the process.
        self.engine.scatter_transfer_sync_read_with_ticket.return_value = (
            SimpleNamespace(drained=True, status=SimpleNamespace(name="COMPLETED"))
        )
        with envs.SGLANG_REMOTE_INSTANCE_WEIGHT_MEM_POOL.override("NVLINK"):
            self.assertIs(self._load(), self.model)
        self.direct.assert_called_once()
        self.engine.register_memory.assert_not_called()

    def test_invalid_seed_address_skips_entire_read(self):
        self.seed.weights_info_dict["tail"] = (0, 11, 2)
        self.assertIs(self._load(), self.disk.return_value)
        self.engine.scatter_transfer_sync_read_with_ticket.assert_not_called()

    def test_direct_registration_failure_joins_fallback(self):
        self.direct.side_effect = weight_utils.UnsupportedWeightLayout("padded weight")
        with envs.SGLANG_ENABLE_REMOTE_INSTANCE_RDMA_STAGING.override(False):
            self.assertIs(self._load(), self.disk.return_value)
        self.engine.scatter_transfer_sync_read_with_ticket.assert_not_called()
        self.engine.batch_unregister_memory.assert_not_called()

    def test_dense_transpose_requires_matching_physical_order(self):
        import json

        base = torch.arange(12.0).reshape(3, 4)
        self.model.tail = torch.nn.Parameter(torch.empty_like(base.T))
        entry = weight_utils._weight_info("tail", base.T)
        self.seed.weights_info_dict["tail"] = json.loads(json.dumps(entry))
        self.engine.scatter_transfer_sync_read_with_ticket.return_value = (
            SimpleNamespace(drained=True, status=SimpleNamespace(name="COMPLETED"))
        )
        self.assertIs(self._load(), self.model)
        for source, target in (
            (base, base.T),
            (base.T, base),
            (base.T, base.reshape(2, 6).T),
        ):
            with self.subTest(src=source.stride(), dst=target.stride()):
                self.engine.reset_mock()
                self.seed.weights_info_dict["tail"] = weight_utils._weight_info(
                    "tail", source
                )
                self.model.tail = torch.nn.Parameter(target)
                self.assertIs(self._load(), self.disk.return_value)
                self.engine.scatter_transfer_sync_read_with_ticket.assert_not_called()

    def test_singleton_stride_does_not_change_transposed_bytes(self):
        # Both tensors cover a single dense range. The offset and the stride
        # of the size-one dimension can differ between the two hosts.
        src = torch.arange(12.0).as_strided((4, 1, 3), (1, 12, 4))
        storage = torch.full((16,), -1.0)
        model = torch.nn.Module()
        model.w = torch.nn.Parameter(storage.as_strided((4, 1, 3), (1, 0, 4), 2))
        self.seed.weights_info_dict["w"] = (
            src.data_ptr(),
            src.numel(),
            src.element_size(),
            (tuple(src.shape), src.stride()),
        )
        staging = torch.empty(src.nbytes, dtype=torch.uint8)

        def scatter(session, dst, caps, remote, *args):
            self.assertEqual(remote, [src.data_ptr()])
            self.assertEqual(dst, [staging.data_ptr()])
            self.assertEqual(caps, [src.nbytes])
            staging.copy_(torch.arange(12.0).view(torch.uint8))
            return SimpleNamespace(
                drained=True, status=SimpleNamespace(name="COMPLETED")
            )

        self.engine.scatter_transfer_sync_read_with_ticket.side_effect = scatter
        self.assertTrue(
            self.loader.load_model_from_remote_instance_by_transfer_engine(
                model, self.engine, "http://seed:30000", 0, staging=staging
            )
        )
        self.assertTrue(torch.equal(model.w, src))
        self.assertEqual(storage[:2].tolist(), [-1.0, -1.0])
        self.assertEqual(storage[-2:].tolist(), [-1.0, -1.0])
        for strides in ([2, 0, 4], [1, 0], [1, 0, 4, 1]):
            with self.subTest(strides=strides):
                self.seed.weights_info_dict["w"] = (
                    src.data_ptr(),
                    12,
                    4,
                    [[4, 1, 3], strides],
                )
                self.assertFalse(
                    self.loader.load_model_from_remote_instance_by_transfer_engine(
                        model, self.engine, "http://seed:30000", 0, staging=staging
                    )
                )
        self.engine.scatter_transfer_sync_read_with_ticket.assert_called_once()

    def test_staging_uses_resolved_protocol(self):
        self.engine.scatter_transfer_sync_read_with_ticket.return_value = (
            SimpleNamespace(drained=True, status=SimpleNamespace(name="COMPLETED"))
        )
        for configured, local, default in (
            (None, "rdma", "tcp"),
            (None, None, "rdma"),
            ("rdma", "tcp", "tcp"),
        ):
            with (
                self.subTest(configured=configured, local=local),
                envs.SGLANG_REMOTE_INSTANCE_PROTOCOL.override(local),
                envs.MOONCAKE_PROTOCOL.override(default),
            ):
                self.cfg.remote_instance_weight_loader_transfer_engine_protocol = (
                    configured
                )
                self.engine.reset_mock()
                self.assertIs(self._load(), self.model)
                self.direct.assert_not_called()
                self.engine.register_memory.assert_called_once()
                self.engine.scatter_transfer_sync_read_with_ticket.assert_called()

    def test_mixed_devices_explain_direct_registration(self):
        self.model.extra = torch.nn.Parameter(torch.ones(1, device="meta"))
        with self.assertLogs(weight_utils.logger, level="WARNING") as captured:
            self.assertIsNone(
                weight_utils.try_register_rdma_staging_buffer(self.model, self.engine)
            )
        self.assertIn("mixed devices", captured.output[0])
        self.assertIn("extra", captured.output[0])
        self.engine.register_memory.assert_not_called()

    def test_secondary_seed_registers_only_final_weights(self):
        from sglang.srt.model_executor.model_runner_components import (
            remote_instance_weight_transporter as transport,
        )

        disk = torch.nn.Linear(2, 2)
        self.disk.return_value = disk
        old = {"old": (1234, 1, 4)}
        self.direct.return_value = (old, [(1234, 4)])
        self.cfg.remote_instance_weight_loader_start_seed_via_transfer_engine = True
        for staged in (False, True):
            for result in ("COMPLETED", "FAILED_DRAINED"):
                with (
                    self.subTest(staged=staged, result=result),
                    envs.SGLANG_ENABLE_REMOTE_INSTANCE_RDMA_STAGING.override(staged),
                    get_context().override_server_args(
                        load_format="remote_instance",
                        remote_instance_weight_loader_backend="transfer_engine",
                        remote_instance_weight_loader_start_seed_via_transfer_engine=True,
                    ),
                    patch.object(transport.threading, "Thread") as thread,
                ):
                    self.engine.scatter_transfer_sync_read_with_ticket.return_value = (
                        SimpleNamespace(
                            drained=True, status=SimpleNamespace(name=result)
                        )
                    )

                    # K3 replaces some parameter storage during post-load.
                    def move_weight(model):
                        model.scalar.data = model.scalar.detach().clone()

                    with patch.object(
                        loader_mod, "post_load_weights", side_effect=move_weight
                    ):
                        loaded = self._load()
                    self.assertIs(loaded, self.model if result == "COMPLETED" else disk)
                    self.assertIsNone(
                        self.loader.remote_instance_transfer_engine_weight_info
                    )
                    sender = RemoteInstanceWeightTransporter(
                        get_model=lambda: loaded, gpu_id=0
                    )
                    sender.endpoints["rdma"] = _TransportEndpoint(
                        protocol="rdma",
                        engine=self.engine,
                        session_id="reader:1",
                    )
                    sender.maybe_register_and_publish_weight_info()
                    thread.return_value.start.assert_called_once()
                    with (
                        patch("torch.cuda.set_device"),
                        patch.object(
                            torch.cuda.memory, "memory_snapshot", return_value=[]
                        ),
                        patch(
                            "requests.put", return_value=Mock(status_code=200)
                        ) as publish,
                    ):
                        thread.call_args.kwargs["target"]()
                    payload = publish.call_args.kwargs["json"]["transfer_engine_info"]
                    self.assertEqual(
                        payload["weights_info_dict"],
                        {
                            k: (v.data_ptr(), v.numel(), v.element_size())
                            for k, v in loaded.named_parameters()
                        },
                    )

    def test_registration_rollback_failure_retains_reader_until_exit(self):
        self.direct.side_effect = weight_utils.WeightRegistrationRollbackError("pinned")
        group = Mock(world_size=2)
        group.all_gather_object.side_effect = lambda vote: [vote, True]
        with (
            patch.object(weight_utils, "_undrained_weight_reads", []) as pending,
            get_parallel().override(world_group=group),
            envs.SGLANG_ENABLE_REMOTE_INSTANCE_RDMA_STAGING.override(False),
            self.assertRaisesRegex(RuntimeError, r"registered on ranks \[0\]"),
        ):
            self._load()
        self.assertEqual(pending, [(self.model, self.engine, None)])
        self.engine.scatter_transfer_sync_read_with_ticket.assert_not_called()
        self.disk.assert_not_called()

    def test_failed_direct_release_stops_every_rank_before_fallback(self):
        self.direct.return_value = ({"old": (1234, 1, 4)}, [(1234, 4)])
        for read_ok in (False, True):
            self.engine.scatter_transfer_sync_read_with_ticket.return_value = (
                SimpleNamespace(
                    drained=True,
                    status=SimpleNamespace(
                        name="COMPLETED" if read_ok else "FAILED_DRAINED"
                    ),
                )
            )
            for local_failure in (False, True):
                group = Mock(world_size=2)

                def gather(value):
                    if group.all_gather_object.call_count == 1:
                        return [value, True]
                    return [value, True if local_failure else None]

                group.all_gather_object.side_effect = gather
                with (
                    self.subTest(read_ok=read_ok, local_failure=local_failure),
                    get_parallel().override(world_group=group),
                    envs.SGLANG_ENABLE_REMOTE_INSTANCE_RDMA_STAGING.override(False),
                    patch.object(
                        weight_utils, "_undrained_weight_reads", []
                    ) as pending,
                    patch.object(
                        loader_mod,
                        "deregister_memory_region",
                        return_value=not local_failure,
                    ),
                    self.assertRaisesRegex(RuntimeError, "registered on ranks"),
                ):
                    self._load()
                self.assertEqual(
                    pending, [(self.model, self.engine, None)] if local_failure else []
                )
                self.disk.assert_not_called()
                self.assertIsNone(
                    self.loader.remote_instance_transfer_engine_weight_info
                )

    def test_persistent_reader_releases_before_becoming_seed(self):
        self.cfg.remote_instance_weight_loader_start_seed_via_transfer_engine = True
        self.direct.return_value = ({"old": (1234, 1, 4)}, [(1234, 4)])
        self.engine.scatter_transfer_sync_read_with_ticket.return_value = (
            SimpleNamespace(drained=True, status=SimpleNamespace(name="COMPLETED"))
        )
        with envs.SGLANG_ENABLE_REMOTE_INSTANCE_MR_RELEASE.override(False):
            self.assertIs(self._load(), self.model)
        self.engine.batch_unregister_memory.assert_called_once_with([1234])
        self.assertIsNone(self.loader.remote_instance_transfer_engine_weight_info)

    def test_reader_without_seed_flag_never_publishes(self):
        with (
            get_context().override_server_args(
                load_format="remote_instance",
                remote_instance_weight_loader_backend="transfer_engine",
                remote_instance_weight_loader_start_seed_via_transfer_engine=False,
            ),
            patch("threading.Thread") as thread,
        ):
            reader = RemoteInstanceWeightTransporter(
                get_model=lambda: self.model, gpu_id=0
            )
            reader.endpoints["rdma"] = _TransportEndpoint(
                protocol="rdma", engine=self.engine, session_id="reader:1"
            )
            reader.maybe_register_and_publish_weight_info()
            thread.assert_not_called()

    def test_unconfirmed_read_keeps_staging_registered(self):
        ticket = SimpleNamespace(drained=False, drain=Mock())
        self.engine.scatter_transfer_sync_read_with_ticket.return_value = ticket
        with patch.object(weight_utils, "_undrained_weight_reads", []) as pending:
            with self.assertRaisesRegex(RuntimeError, "still be in flight"):
                self._load()
            self.assertEqual(len(pending), 1)
            self.assertEqual(
                pending[0][0].data_ptr(), self.engine.register_memory.call_args.args[0]
            )
            self.assertIs(pending[0][2], ticket)
        self.engine.batch_unregister_memory.assert_not_called()
        self.disk.assert_not_called()

    def test_drained_failure_releases_before_disk(self):
        self.engine.scatter_transfer_sync_read_with_ticket.return_value = (
            SimpleNamespace(drained=True, status=SimpleNamespace(name="FAILED_DRAINED"))
        )
        self.disk.side_effect = lambda **kwargs: (
            self.engine.batch_unregister_memory.assert_called_once()
        )
        self._load()
        self.disk.assert_called_once()
        self.assertTrue(torch.all(self.backing == -1))

    def test_registration_refusal_reverts_to_direct(self):
        self.engine.register_memory.return_value = -1
        self.engine.scatter_transfer_sync_read_with_ticket.return_value = (
            SimpleNamespace(drained=True, status=SimpleNamespace(name="COMPLETED"))
        )
        self.assertIs(self._load(), self.model)
        self.direct.assert_called_once()
        first = self.engine.scatter_transfer_sync_read_with_ticket.call_args_list[0]
        self.assertEqual(first.args[1], [self.model.large.data_ptr()])

    def test_cuda_copy_finishes_before_buffer_reuse(self):
        events = []
        stream = Mock()
        stream.synchronize.side_effect = lambda: events.append("synchronized")
        target = Mock()
        target.copy_.side_effect = lambda *a, **kw: events.append("copied")
        buffer = Mock(is_cuda=True, device=torch.device("cuda:0"))
        buffer.numel.return_value = 4
        buffer.data_ptr.return_value = 1024
        buffer.__getitem__ = Mock(return_value=object())
        with (
            patch.object(weight_utils, "read_rdma_weight_batch", return_value=True),
            patch("torch.cuda.current_stream", return_value=stream) as current,
        ):
            self.assertTrue(
                weight_utils.read_staged_rdma_weight_batch(
                    buffer, self.engine, "seed:1234", [target], [2048], [4]
                )
            )
        current.assert_called_once_with(buffer.device)
        self.assertEqual(events, ["copied", "synchronized"])

    def test_failed_deregistration_retains_staging(self):
        with (
            patch.object(weight_utils, "_undrained_weight_reads", []) as pending,
            patch.object(weight_utils, "deregister_memory_region", return_value=False),
            self.assertRaisesRegex(RuntimeError, "still be in flight"),
        ):
            self.engine.scatter_transfer_sync_read_with_ticket.return_value = (
                SimpleNamespace(
                    drained=True, status=SimpleNamespace(name="FAILED_DRAINED")
                )
            )
            self._load()
        self.assertEqual(
            pending[0][0].data_ptr(), self.engine.register_memory.call_args.args[0]
        )
        self.disk.assert_not_called()

    def test_persistent_registration_keeps_direct_reads(self):
        self.engine.scatter_transfer_sync_read_with_ticket.return_value = (
            SimpleNamespace(drained=True, status=SimpleNamespace(name="COMPLETED"))
        )
        with envs.SGLANG_ENABLE_REMOTE_INSTANCE_MR_RELEASE.override(False):
            self.assertIs(self._load(), self.model)
        self.direct.assert_called_once()
        self.engine.register_memory.assert_not_called()


class TestRemoteInstanceReadBatching(CustomTestCase):
    """A failed first read used to leave an entire rank queued for redispatch."""

    def _load(self, protocol, fail_on=None):
        # No backing memory required. A single parameter spans several batches.
        sizes = [128, (540 << 20) + 7, 1024]
        weights = {}
        model = torch.nn.Module()
        for i, size in enumerate([*sizes, 0]):
            name = f"weight_{i}"
            tensor = torch.empty(size, dtype=torch.uint8, device="meta")
            model.register_parameter(
                name, torch.nn.Parameter(tensor, requires_grad=False)
            )
            weights[name] = ((i + 1) << 30, size, 1)
        response = Mock(status_code=200)
        response.json.return_value = {
            "remote_instance_transfer_engine_info": ["seed:1001", weights, protocol]
        }
        reads = []

        def read(session, destinations, sources, lengths):
            reads.append(list(zip(destinations, sources, lengths, strict=True)))
            return -1 if len(reads) == fail_on else 0

        def scatter(
            session, dst, dst_caps, src, src_caps, dst_offsets, src_offsets, fragments
        ):
            self.assertEqual(dst_caps, src_caps)
            self.assertEqual(fragments, [[n] for n in dst_caps])
            self.assertEqual(dst_offsets, [[0] for _ in dst_caps])
            self.assertEqual(dst_offsets, src_offsets)
            failed = read(session, dst, src, dst_caps) < 0
            return SimpleNamespace(
                drained=True,
                status=SimpleNamespace(
                    name="FAILED_DRAINED" if failed else "COMPLETED"
                ),
            )

        engine = Mock(
            batch_transfer_sync_read=Mock(side_effect=read),
            scatter_transfer_sync_read_with_ticket=scatter,
        )
        config = _load_config("transfer_engine")
        config.remote_instance_weight_loader_transfer_engine_protocol = protocol
        loader = loader_mod.RemoteInstanceModelLoader(config)
        with (
            get_context().override_server_args(),
            get_parallel().override(tp_size=1, pp_rank=0, tp_rank=0),
            patch("requests.get", return_value=response),
        ):
            result = loader.load_model_from_remote_instance_by_transfer_engine(
                model, engine, "http://seed:30000", 0
            )
        if protocol == "rdma":
            engine.batch_transfer_sync_read.assert_not_called()
        return result, reads, sizes

    def test_rdma_splits_large_tensors_without_skips_or_overlaps(self):
        result, reads, sizes = self._load("rdma")
        self.assertTrue(result)
        offsets = [0] * len(sizes)
        for batch in reads:
            self.assertLessEqual(sum(n for _, _, n in batch), 256 << 20)
            for dst, src, n in batch:
                index, offset = divmod(src, 1 << 30)
                self.assertEqual(offset, offsets[index - 1])
                self.assertEqual(dst, offset)  # meta tensors have a null base
                self.assertGreater(n, 0)
                offsets[index - 1] += n
        self.assertEqual(offsets, sizes)

    def test_stops_at_first_failed_batch(self):
        for fail_on in (1, 2):
            with self.subTest(fail_on=fail_on):
                result, reads, _ = self._load("rdma", fail_on)
                self.assertFalse(result)
                self.assertEqual(len(reads), fail_on)
                self.assertLessEqual(sum(n for _, _, n in reads[0]), 64 << 10)

    def test_non_rdma_keeps_one_batch(self):
        result, reads, sizes = self._load("tcp")
        self.assertTrue(result)
        self.assertEqual(len(reads), 1)
        self.assertEqual([n for _, _, n in reads[0]], sizes)


if __name__ == "__main__":
    unittest.main()
