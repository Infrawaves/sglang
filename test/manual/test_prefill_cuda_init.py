"""Exercise the optional driver startup without importing torch or opening a GPU."""

import importlib.util
import os
import sys
import threading
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch


class TestEarlyDriverInit(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.serve = Mock()
        self.driver = Mock()
        self.driver.cuInit.return_value = 0
        modules = {
            "sglang.cli.serve": SimpleNamespace(serve=self.serve),
            "sglang.cli.utils": SimpleNamespace(get_git_commit_hash=Mock()),
            "sglang.version": SimpleNamespace(__version__="test"),
        }
        path = Path(__file__).resolve().parents[2] / "python/sglang/cli/main.py"
        spec = importlib.util.spec_from_file_location("cli", path)
        self.cli = importlib.util.module_from_spec(spec)
        stack.enter_context(patch.dict(sys.modules, modules))
        stack.enter_context(
            patch.dict(
                os.environ,
                {
                    "CUDA_VISIBLE_DEVICES": "0",
                },
                clear=True,
            )
        )
        env_spec = importlib.util.spec_from_file_location(
            "sglang.srt.environ", path.parents[1] / "srt/environ.py"
        )
        environment = importlib.util.module_from_spec(env_spec)
        env_spec.loader.exec_module(environment)
        stack.enter_context(patch.dict(sys.modules, {env_spec.name: environment}))
        stack.enter_context(
            environment.envs.SGLANG_K31_CUDA_INIT_OVERLAP.override(True)
        )
        spec.loader.exec_module(self.cli)
        self.load = stack.enter_context(patch("ctypes.CDLL", return_value=self.driver))
        # A discoverable package whose native extension must never be imported.
        root = Path(stack.enter_context(TemporaryDirectory()))
        package = root / "mooncake"
        package.mkdir()
        (package / "__init__.py").write_text("raise AssertionError('early import')")
        (package / "engine.py").touch()
        stack.enter_context(patch.object(sys, "path", [str(root), *sys.path]))
        self.args = ["--model-type", "llm", "--load-format", "dummy"]

    def test_ineligible_launches_do_not_open_driver(self):
        for args in (
            [],
            self.args + ["--help"],
            self.args + ["--device", "cpu"],
            self.args + ["--device=xpu"],
            self.args + ["--load-format=auto"],
            self.args[2:],
            ["--model-type=llm", "--load-format=auto"],
        ):
            self.assertIs(self.cli._load_serve(args), self.serve)
        with self.cli.envs.SGLANG_K31_CUDA_INIT_OVERLAP.override(False):
            self.assertIs(self.cli._load_serve(self.args), self.serve)
        for value in ("", "-1"):
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": value}):
                self.assertIs(self.cli._load_serve(self.args), self.serve)
        self.load.assert_not_called()

    def test_seed_reader_requires_explicit_flag(self):
        args = [
            "--model-type=llm",
            "--load-format=remote_instance",
            "--remote-instance-weight-loader-backend=transfer_engine",
            "--disaggregation-mode=prefill",
            "--pp-size=2",
            "--nnodes=2",
            "--tp-size=8",
            "--remote-instance-weight-loader-seed-instance-ip=seed.test",
            "--remote-instance-weight-loader-seed-instance-service-port=31000",
        ]
        self.cli._load_serve(args)
        self.load.assert_not_called()
        with (
            self.cli.envs.SGLANG_K31_SEED_PP2.override(True),
            self.cli.envs.SGLANG_K31_CUDA_INIT_OVERLAP.override(True),
        ):
            self.assertIs(self.cli._load_serve(args), self.serve)
        self.driver.cuInit.assert_called_once_with(0)

    def test_gb300_pp1_seed_reader(self):
        args = [
            "--model-type=llm",
            "--load-format=remote_instance",
            "--remote-instance-weight-loader-backend=transfer_engine",
            "--disaggregation-mode=prefill",
            "--pp-size=1",
            "--nnodes=2",
            "--tp-size=8",
            "--remote-instance-weight-loader-seed-instance-ip=seed.test",
            "--remote-instance-weight-loader-seed-instance-service-port=31000",
        ]
        os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
        for i in range(len(args)):
            self.cli._load_serve(args[:i] + args[i + 1 :])
        for override in (
            "--disaggregation-mode=decode",
            "--device=cpu",
            "--config=server.yaml",
            "--nnodes=1",
            "--tp-size=4",
            "--tensor-parallel-size=4",
            "--pipeline-parallel-size=2",
            "--enable-memory-saver",
            "--enable-memory-save",
            "--load-form=auto",
            "--remote-instance-weight-loader-seed-instance-ip=",
            "--remote-instance-weight-loader-seed-instance-service-port=65536",
            "--remote-instance-weight-loader-seed-instance-service-port=bad",
            "--load-format=auto",
        ):
            self.cli._load_serve(args + [override])
        with self.cli.envs.SGLANG_K31_SEED_PP2.override(True):
            self.cli._load_serve(args)
        with patch("importlib.machinery.PathFinder.find_spec", return_value=None):
            self.cli._load_serve(args)
        self.load.assert_not_called()
        aliases = [
            arg.replace("--tp-size", "--tensor-parallel-size").replace(
                "--pp-size", "--pipeline-parallel-size"
            )
            for arg in args
        ]
        self.assertTrue(self.cli._should_overlap_cuda_init(aliases))
        self.assertIs(self.cli._load_serve(args), self.serve)
        self.driver.cuInit.assert_called_once_with(0)

    def test_driver_completion_before_serve(self):
        def init(_):
            self.assertIsNot(threading.current_thread(), threading.main_thread())
            return 1

        self.driver.cuInit.side_effect = init
        with self.assertLogs(self.cli.__name__, level="WARNING"):
            self.assertIs(self.cli._load_serve(self.args), self.serve)
        self.load.side_effect = OSError("no driver")
        with self.assertLogs(self.cli.__name__, level="WARNING"):
            self.assertIs(self.cli._load_serve(self.args), self.serve)
        self.serve.assert_not_called()


if __name__ == "__main__":
    unittest.main()
