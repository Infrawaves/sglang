"""CPU tests for remote-instance loader configuration and weight transfers."""

import unittest
from unittest.mock import Mock, patch

import torch

import sglang.srt.model_loader.loader as loader_mod
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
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
                    engine = Mock()
                    engine.batch_transfer_sync_read.return_value = 0
                    self.assertTrue(
                        loader.load_model_from_remote_instance_by_transfer_engine(
                            model, engine, "http://127.0.0.1:30000", config.tp_rank
                        )
                    )


if __name__ == "__main__":
    unittest.main()
