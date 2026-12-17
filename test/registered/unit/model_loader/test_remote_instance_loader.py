"""CPU tests for remote-instance loader configuration and weight transfers."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import sglang.srt.model_loader.loader as loader_mod
import sglang.srt.model_loader.remote_instance_weight_loader_utils as weight_utils
from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.configs.model_config import ModelConfig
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

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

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
    def test_modelexpress_backend_accepts_extra_config(self):
        for backend in MODELEXPRESS_BACKENDS:
            with self.subTest(backend=backend):
                loader = loader_mod.RemoteInstanceModelLoader(
                    _load_config(backend, EXTRA_CONFIG)
                )
                # ModelExpress hands the extra config to the DefaultModelLoader
                # it falls back to, so it must survive construction unmodified.
                self.assertEqual(
                    loader.load_config.model_loader_extra_config, EXTRA_CONFIG
                )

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

    def test_all_backends_construct_without_extra_config(self):
        for backend in ALL_BACKENDS:
            with self.subTest(backend=backend):
                loader = loader_mod.RemoteInstanceModelLoader(_load_config(backend))
                self.assertFalse(loader.load_config.model_loader_extra_config)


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

        def fetch(url, *, params):
            response = Mock(status_code=200)
            response.json.return_value = {
                "remote_instance_transfer_engine_info": manifests[params["rank"]]
            }
            return response

        with (
            get_context().override_server_args(
                tp_size=8,
                pp_size=2,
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
                    self.assertEqual(client._probe_seed_protocol(), protocol)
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
                get_parallel().override(
                    world_group=group, tp_size=2, tp_rank=0, pp_rank=0
                ),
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
                    ["post", "release"]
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
            loader_mod.RemoteInstanceModelLoader._all_ranks_succeeded(True)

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


class TestRemoteInstanceReadBatching(CustomTestCase):
    """A failed first read used to leave an entire rank queued for redispatch."""

    def _load(self, protocol, fail_on=None):
        # No backing memory required. A single parameter spans several batches.
        sizes = [128, (540 << 20) + 7, 1024]
        weights = {}
        model = torch.nn.Module()
        for i, size in enumerate(sizes):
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
