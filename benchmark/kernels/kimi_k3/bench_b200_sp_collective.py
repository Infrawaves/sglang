#!/usr/bin/env python3
"""8xB200 NVLink-5 autotune sweep for Kimi-K3 SP-MoE collectives (H=7168, bf16).

Run on a single 8xB200 node inside the northinfer/sglang:v0.2.0 or v0.3.0 container:

    torchrun --nproc_per_node=8 bench_b200_sp_collective.py \
        --output /tmp/world=8,H=7168,device_name=NVIDIA_B200.json

What it measures (after correctness-checking every candidate against NCCL):
  1. Standalone reduce_scatter: push vs NVLS pull vs NCCL across T=8..24576
  2. Standalone all_gather:     push vs direct multicast vs NCCL across T=8..24576
  3. Fused reduce_scatter_attn_res: fused_pull vs separate (RS + attn_res_fused_tma)
  4. Fused attn_res_all_gather:     fused_direct vs separate (attn_res_fused_tma + AG)

The output JSON matches sglang.kernels.ops.communication.sp_collective's schema and can
be loaded immediately via SGLANG_K3_SP_COLLECTIVE_CONFIG_DIR or baked into v0.3.0.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import statistics
from typing import Callable

import torch
import torch.distributed as dist

HIDDEN_SIZE = 7168
DEFAULT_BUCKETS = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 24576]
RS_PUSH_GRID = [(b, bs) for b in (4, 16, 32, 64, 96, 128) for bs in (128, 256, 512)]
RS_PULL_GRID = [(b, bs) for b in (32, 64, 96, 128) for bs in (512, 1024)]
AG_PUSH_GRID = [(b, bs) for b in (16, 32, 64, 96, 128) for bs in (128, 256, 512)]
AG_DIRECT_GRID = [(b, bs) for b in (2, 4, 8, 16, 32, 64) for bs in (512, 1024)]
FUSION_MAX_BLOCKS_GRID = [32, 64, 96, 128]


def _bench_us(fn: Callable[[], None], warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)
    local_med = statistics.median(samples)
    t = torch.tensor([local_med], device="cuda", dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def main() -> None:
    parser = argparse.ArgumentParser(description="8xB200 K3 SP collective autotuner")
    parser.add_argument(
        "--output",
        default="world=8,H=7168,device_name=NVIDIA_B200.json",
        help="Path to write measured tuning JSON",
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=80)
    parser.add_argument(
        "--buckets",
        type=int,
        nargs="+",
        default=DEFAULT_BUCKETS,
        help="Global token counts (multiples of world_size=8)",
    )
    parser.add_argument("--skip-fusion", action="store_true")
    args = parser.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    assert world_size == 8, f"Expected 8 GPUs on 1 B200 node, got world_size={world_size}"
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dev_name = torch.cuda.get_device_name(device)

    from sglang.kernels.ops.attention import attn_res
    from sglang.kernels.ops.communication import attn_res_collective, sp_collective
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.layers.communication import k3_ar_fusion

    cpu_group = dist.new_group(list(range(world_size)), backend="gloo")
    ca_comm = CustomAllReduceV2(cpu_group, device=device)
    assert not ca_comm.disabled and ca_comm.has_multicast, (
        f"CustomAllReduceV2 multicast unavailable on {dev_name} "
        f"(disabled={ca_comm.disabled}, has_multicast={ca_comm.has_multicast})"
    )
    sp_collective.register_comm(ca_comm.obj)
    attn_res_collective.register_comm(ca_comm.obj)

    max_tokens = max(args.buckets)
    symm_rs_in = k3_ar_fusion.symm_buffer(
        "bench_sp_rs_in", max_tokens, HIDDEN_SIZE, torch.bfloat16, group_name=cpu_group.group_name
    )
    symm_ag_out = k3_ar_fusion.symm_buffer(
        "bench_sp_ag_out", max_tokens, HIDDEN_SIZE, torch.bfloat16, group_name=cpu_group.group_name
    )
    rs_mc_ptr = k3_ar_fusion.find_mc_ptr(symm_rs_in)
    ag_mc_ptr = k3_ar_fusion.find_mc_ptr(symm_ag_out)
    assert rs_mc_ptr and ag_mc_ptr, "Symmetric buffers lack NVLS multicast pointers"

    results_rs: dict[str, dict] = {}
    results_ag: dict[str, dict] = {}
    results_rs_fuse: dict[str, dict] = {}
    results_ag_fuse: dict[str, dict] = {}
    raw_rows: list[dict] = []

    for T in args.buckets:
        assert T % world_size == 0
        local_t = T // world_size
        x_full = symm_rs_in[:T]
        x_full.normal_(0.0, 0.02)
        residual = torch.randn((local_t, HIDDEN_SIZE), device=device, dtype=torch.bfloat16) * 0.02
        out_rs = torch.empty((local_t, HIDDEN_SIZE), device=device, dtype=torch.bfloat16)
        ref_rs = torch.empty_like(out_rs)

        # NCCL RS baseline (+ residual add to match fused reduce_scatter_res semantics)
        dist.reduce_scatter_tensor(ref_rs, x_full)
        ref_rs.add_(residual)
        nccl_rs_us = _bench_us(
            lambda: (dist.reduce_scatter_tensor(out_rs, x_full), out_rs.add_(residual)),
            args.warmup,
            args.iters,
        )
        best_rs = {"strategy": "nccl"}
        best_rs_us = nccl_rs_us

        # Push RS candidates (only if fits push workspace)
        shard_bytes = local_t * HIDDEN_SIZE * 2
        if shard_bytes <= ca_comm.max_push_size:
            for nb, bs in RS_PUSH_GRID:
                tuning = sp_collective.Tuning(nb, bs)
                sp_collective.reduce_scatter_res(
                    world_size, x_full, out_rs, residual, tuning=tuning
                )
                torch.cuda.synchronize()
                if torch.allclose(out_rs, ref_rs, atol=5e-2, rtol=5e-2):
                    us = _bench_us(
                        lambda t=tuning: sp_collective.reduce_scatter_res(
                            world_size, x_full, out_rs, residual, tuning=t
                        ),
                        args.warmup,
                        args.iters,
                    )
                    if us < best_rs_us:
                        best_rs_us = us
                        best_rs = {"strategy": "push", "num_blocks": nb, "block_size": bs}

        # NVLS Pull RS candidates
        for nb, bs in RS_PULL_GRID:
            tuning = sp_collective.Tuning(nb, bs)
            sp_collective.reduce_scatter_pull(
                world_size, x_full, out_rs, residual, input_mc_ptr=rs_mc_ptr, tuning=tuning
            )
            torch.cuda.synchronize()
            if torch.allclose(out_rs, ref_rs, atol=5e-2, rtol=5e-2):
                us = _bench_us(
                    lambda t=tuning: sp_collective.reduce_scatter_pull(
                        world_size, x_full, out_rs, residual, input_mc_ptr=rs_mc_ptr, tuning=t
                    ),
                    args.warmup,
                    args.iters,
                )
                if us < best_rs_us:
                    best_rs_us = us
                    best_rs = {"strategy": "pull", "num_blocks": nb, "block_size": bs}

        results_rs[str(T)] = best_rs

        # Standalone All-Gather
        x_local = torch.randn((local_t, HIDDEN_SIZE), device=device, dtype=torch.bfloat16) * 0.02
        out_ag = symm_ag_out[:T]
        ref_ag = torch.empty_like(out_ag)
        dist.all_gather_into_tensor(ref_ag, x_local)
        nccl_ag_us = _bench_us(
            lambda: dist.all_gather_into_tensor(out_ag, x_local),
            args.warmup,
            args.iters,
        )
        best_ag = {"strategy": "nccl"}
        best_ag_us = nccl_ag_us

        if shard_bytes <= ca_comm.max_push_size:
            for nb, bs in AG_PUSH_GRID:
                tuning = sp_collective.Tuning(nb, bs)
                sp_collective.all_gather(world_size, x_local, out_ag, tuning=tuning)
                torch.cuda.synchronize()
                if torch.allclose(out_ag, ref_ag, atol=1e-3, rtol=1e-3):
                    us = _bench_us(
                        lambda t=tuning: sp_collective.all_gather(
                            world_size, x_local, out_ag, tuning=t
                        ),
                        args.warmup,
                        args.iters,
                    )
                    if us < best_ag_us:
                        best_ag_us = us
                        best_ag = {"strategy": "push", "num_blocks": nb, "block_size": bs}

        for nb, bs in AG_DIRECT_GRID:
            tuning = sp_collective.Tuning(nb, bs)
            sp_collective.all_gather_direct(
                world_size, x_local, out_ag, output_mc_ptr=ag_mc_ptr, tuning=tuning
            )
            torch.cuda.synchronize()
            if torch.allclose(out_ag, ref_ag, atol=1e-3, rtol=1e-3):
                us = _bench_us(
                    lambda t=tuning: sp_collective.all_gather_direct(
                        world_size, x_local, out_ag, output_mc_ptr=ag_mc_ptr, tuning=t
                    ),
                    args.warmup,
                    args.iters,
                )
                if us < best_ag_us:
                    best_ag_us = us
                    best_ag = {"strategy": "direct", "num_blocks": nb, "block_size": bs}

        results_ag[str(T)] = best_ag

        # Attention-residual fusion sweep (nvb=4 representative depth)
        rs_fuse_pick = {"strategy": "separate"}
        ag_fuse_pick = {"strategy": "separate"}
        if not args.skip_fusion and T <= 8192:
            nvb = 4
            bank = torch.randn((8, local_t, HIDDEN_SIZE), device=device, dtype=torch.bfloat16) * 0.02
            cw = torch.randn((HIDDEN_SIZE,), device=device, dtype=torch.bfloat16) * 0.02
            ow = torch.ones((HIDDEN_SIZE,), device=device, dtype=torch.bfloat16)
            norm_local = torch.empty((local_t, HIDDEN_SIZE), device=device, dtype=torch.bfloat16)
            prefix_out = torch.empty_like(norm_local)

            # Separate RS + attn_res baseline
            t_tma = _bench_us(
                lambda: attn_res.attn_res_fused_tma(
                    out_rs, bank, cw, ow, norm_local, nvb, 1e-6
                ),
                args.warmup,
                args.iters,
            )
            best_rs_fuse_us = best_rs_us + t_tma
            for mb in FUSION_MAX_BLOCKS_GRID:
                us = _bench_us(
                    lambda m=mb: attn_res_collective.attn_res_fused_pull_rs(
                        world_size,
                        x_full,
                        residual,
                        bank,
                        cw,
                        ow,
                        norm_local,
                        prefix_out,
                        nvb,
                        1e-6,
                        input_mc_ptr=rs_mc_ptr,
                        max_blocks=m,
                    ),
                    args.warmup,
                    args.iters,
                )
                if us < best_rs_fuse_us:
                    best_rs_fuse_us = us
                    rs_fuse_pick = {"strategy": "fused_pull", "max_blocks": mb}

            best_ag_fuse_us = t_tma + best_ag_us
            for mb in FUSION_MAX_BLOCKS_GRID:
                us = _bench_us(
                    lambda m=mb: attn_res_collective.attn_res_fused_direct_ag(
                        world_size,
                        out_rs,
                        bank,
                        cw,
                        ow,
                        out_ag,
                        nvb,
                        1e-6,
                        output_mc_ptr=ag_mc_ptr,
                        max_blocks=m,
                        write_prefix=False,
                    ),
                    args.warmup,
                    args.iters,
                )
                if us < best_ag_fuse_us:
                    best_ag_fuse_us = us
                    ag_fuse_pick = {"strategy": "fused_direct", "max_blocks": mb}

        results_rs_fuse[str(T)] = rs_fuse_pick
        results_ag_fuse[str(T)] = ag_fuse_pick

        row = {
            "T": T,
            "nccl_rs_us": round(nccl_rs_us, 2),
            "best_rs_us": round(best_rs_us, 2),
            "best_rs": best_rs,
            "nccl_ag_us": round(nccl_ag_us, 2),
            "best_ag_us": round(best_ag_us, 2),
            "best_ag": best_ag,
            "rs_attn_res": rs_fuse_pick,
            "attn_res_ag": ag_fuse_pick,
        }
        raw_rows.append(row)
        if rank == 0:
            print(
                f"T={T:5d} | RS: nccl={nccl_rs_us:6.1f}us best={best_rs_us:6.1f}us ({best_rs}) | "
                f"AG: nccl={nccl_ag_us:6.1f}us best={best_ag_us:6.1f}us ({best_ag}) | "
                f"Fuse: rs={rs_fuse_pick['strategy']} ag={ag_fuse_pick['strategy']}",
                flush=True,
            )

    if rank == 0:
        out_doc = {
            "source": {
                "date": datetime.date.today().isoformat(),
                "device": dev_name,
                "nodes": 1,
                "gpus_per_node": world_size,
                "push_slot_bytes": ca_comm.max_push_size,
                "raw_results": raw_rows,
            },
            "selection": {
                "rule": "nearest global-token bucket at or below the workload",
                "fallback": "nccl",
                "note": f"Measured directly on 8x {dev_name} by bench_b200_sp_collective.py.",
            },
            "configs": {
                "reduce_scatter": results_rs,
                "all_gather": results_ag,
                "reduce_scatter_attn_res": results_rs_fuse,
                "attn_res_all_gather": results_ag_fuse,
            },
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(out_doc, f, indent=2)
            f.write("\n")
        print(f"Wrote measured tuning table to {args.output}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
