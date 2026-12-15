"""Kimi-K3.1 sharded DCP prefill on SM100: request groups attend row slices of
the batch through Prims-TS, writing their output slices in place with one packed
plan for the whole batch."""

import unittest

import torch

from sglang.srt.layers.attention.dsa.prims_ts import (
    PrimsTSSparseMLA,
    check_prims_ts_sparse_mla_support,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

FP8 = torch.float8_e4m3fn
KV_LORA, ROPE, QK_NOPE, TOPK = 512, 64, 128, 2048
DIM = KV_LORA + ROPE
SM_SCALE = (QK_NOPE + ROPE) ** -0.5


class TestPrimsTsGroupSlices(CustomTestCase):
    def setUp(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("Prims-TS sparse MLA needs SM100/SM103")
        try:
            check_prims_ts_sparse_mla_support(
                device=torch.device("cuda"),
                num_heads=96,
                kv_lora_rank=KV_LORA,
                qk_rope_head_dim=ROPE,
            )
        except ValueError as exc:
            self.skipTest(str(exc))
        except RuntimeError as exc:
            # The image's FlashInfer 0.7.2 lacks the D576 native-FP8 kernel.
            self.skipTest(f"Skipped until the FlashInfer bump: {exc}")

    def test_group_slices_share_one_packed_plan(self):
        """Request groups attend row slices of q and the output in place through
        the batch's packed plan, with LSE in row-0 scratch."""
        rows, heads, ctx = 24, 12, 4096
        gen = torch.Generator(device="cuda").manual_seed(4)
        kv = (torch.randn(ctx, DIM, generator=gen, device="cuda") * 0.5).to(FP8)
        q8 = torch.randn(rows, heads, DIM, generator=gen, device="cuda").to(FP8)
        slots = torch.randint(
            0, ctx, (rows, TOPK), generator=gen, device="cuda", dtype=torch.int32
        )
        lens = torch.randint(
            1, TOPK + 1, (rows,), generator=gen, device="cuda", dtype=torch.int32
        )
        runner = PrimsTSSparseMLA(torch.device("cuda"))
        kwargs = dict(kv_cache=kv, sm_scale=SM_SCALE, kv_scale=1.0)
        full, full_lse = runner.forward(q=q8, indices=slots, lengths=lens, **kwargs)
        exact = set(runner._plans)
        out = torch.zeros_like(full)
        scratch = torch.empty_like(full_lse)
        for lo, hi in ((0, 1), (1, 6), (6, rows)):
            runner.forward(
                q=q8[lo:hi],
                indices=slots[lo:hi],
                lengths=lens[lo:hi].clone(),
                out=out[lo:hi],
                lse=scratch[: hi - lo],
                plan_rows=rows,
                **kwargs,
            )
            torch.testing.assert_close(scratch[: hi - lo], full_lse[lo:hi])
        torch.testing.assert_close(out, full, atol=1e-2, rtol=1e-2)
        self.assertEqual(len(set(runner._plans) - exact), 1)
        self.assertTrue(all(key[3] for key in set(runner._plans) - exact))


if __name__ == "__main__":
    unittest.main()
