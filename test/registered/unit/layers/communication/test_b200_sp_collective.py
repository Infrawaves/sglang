"""CPU-only tests for B200 K3 SP collective tuning table and config dir override."""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.communication import sp_collective
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestB200SPCollectiveTable(CustomTestCase):
    def setUp(self):
        sp_collective._TABLES.clear()

    def tearDown(self):
        sp_collective._TABLES.clear()

    def test_b200_world8_table_dispatch_envelope(self):
        dev = torch.device("cpu")
        with patch.object(
            torch.cuda, "get_device_name", return_value="NVIDIA B200"
        ):
            d_small = sp_collective.get_dispatch("reduce_scatter", 8, 7168, 64, dev)
            self.assertIsNotNone(d_small)
            self.assertEqual(d_small.strategy, "push")

            d_mid = sp_collective.get_dispatch("reduce_scatter", 8, 7168, 1024, dev)
            self.assertIsNotNone(d_mid)
            self.assertEqual(d_mid.strategy, "push")

            d_pull = sp_collective.get_dispatch("reduce_scatter", 8, 7168, 2048, dev)
            self.assertIsNotNone(d_pull)
            self.assertEqual(d_pull.strategy, "pull")
            self.assertEqual(d_pull.tuning, sp_collective.Tuning(96, 1024))

            self.assertIsNone(
                sp_collective.get_dispatch("reduce_scatter", 8, 7168, 8192, dev)
            )

            ag_push = sp_collective.get_dispatch("all_gather", 8, 7168, 512, dev)
            self.assertIsNotNone(ag_push)
            self.assertEqual(ag_push.strategy, "push")

            ag_direct = sp_collective.get_dispatch("all_gather", 8, 7168, 1024, dev)
            self.assertIsNotNone(ag_direct)
            self.assertEqual(ag_direct.strategy, "direct")

            self.assertIsNone(
                sp_collective.get_dispatch("all_gather", 8, 7168, 8192, dev)
            )

    def test_b200_push_workspace_overflow_falls_back_to_pull_and_direct(self):
        dev = torch.device("cpu")
        with patch.object(
            torch.cuda, "get_device_name", return_value="NVIDIA B200"
        ):
            # 256 KiB push slot fits <= 146 global tokens; 512 tokens must
            # advance RS push -> pull and AG push -> direct instead of NCCL.
            rs = sp_collective.get_dispatch(
                "reduce_scatter", 8, 7168, 512, dev, max_push_size=256 * 1024
            )
            self.assertIsNotNone(rs)
            self.assertEqual(rs.strategy, "pull")

            ag = sp_collective.get_dispatch(
                "all_gather", 8, 7168, 512, dev, max_push_size=256 * 1024
            )
            self.assertIsNotNone(ag)
            self.assertEqual(ag.strategy, "direct")

    def test_b200_fusion_dispatch_envelope(self):
        dev = torch.device("cpu")
        with patch.object(
            torch.cuda, "get_device_name", return_value="NVIDIA B200"
        ):
            rs_fused = sp_collective.get_fusion_dispatch(
                "reduce_scatter_attn_res", 8, 7168, 512, dev
            )
            self.assertEqual(
                rs_fused, sp_collective.FusionDispatch("fused_pull", 64)
            )
            self.assertIsNone(
                sp_collective.get_fusion_dispatch(
                    "reduce_scatter_attn_res", 8, 7168, 1024, dev
                )
            )

            ag_fused = sp_collective.get_fusion_dispatch(
                "attn_res_all_gather", 8, 7168, 4096, dev
            )
            self.assertEqual(
                ag_fused, sp_collective.FusionDispatch("fused_direct", 64)
            )
            self.assertIsNone(
                sp_collective.get_fusion_dispatch(
                    "attn_res_all_gather", 8, 7168, 8192, dev
                )
            )

    def test_config_dir_env_override(self):
        dev = torch.device("cpu")
        custom_table = {
            "configs": {
                "reduce_scatter": {
                    "8": {"strategy": "pull", "num_blocks": 64, "block_size": 1024},
                    "16384": {"strategy": "pull", "num_blocks": 64, "block_size": 1024},
                }
            }
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_path = os.path.join(
                tmpdir, "world=8,H=7168,device_name=NVIDIA_B200.json"
            )
            with open(custom_path, "w") as f:
                json.dump(custom_table, f)

            with patch.object(
                torch.cuda, "get_device_name", return_value="NVIDIA B200"
            ):
                with patch.dict(
                    os.environ, {"SGLANG_K3_SP_COLLECTIVE_CONFIG_DIR": tmpdir}
                ):
                    d = sp_collective.get_dispatch(
                        "reduce_scatter", 8, 7168, 16384, dev
                    )
                    self.assertEqual(
                        d,
                        sp_collective.Dispatch(
                            "pull", sp_collective.Tuning(64, 1024)
                        ),
                    )
                # Removing override restores built-in table (T=16384 -> nccl/None).
                self.assertIsNone(
                    sp_collective.get_dispatch(
                        "reduce_scatter", 8, 7168, 16384, dev
                    )
                )


if __name__ == "__main__":
    unittest.main()
