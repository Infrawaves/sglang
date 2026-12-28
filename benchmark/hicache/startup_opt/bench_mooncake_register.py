#!/usr/bin/env python3
"""Opt-in Mooncake host-memory registration microbenchmark.

This probes host-memory registration only. It does not reproduce SGLang's
GPU buffers, per-NIC native timings, PD correctness, or production cleanup path.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path


def parse_ints(value: str) -> list[int]:
    result = [int(item) for item in value.split(",") if item.strip()]
    if not result or any(item <= 0 for item in result):
        raise argparse.ArgumentTypeError("provide positive comma-separated integers")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="actually allocate/register; default is dry-run")
    parser.add_argument("--sizes-mib", type=parse_ints, default=[1, 64], help="region sizes in MiB")
    parser.add_argument("--region-counts", type=parse_ints, default=[1, 12, 32, 64, 112])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--protocol", default=os.getenv("MOONCAKE_PROTOCOL", "rdma"))
    parser.add_argument("--device", default=os.getenv("MC_IB_DEVICE", ""), help="Mooncake device name; empty uses native auto-selection")
    parser.add_argument("--output", type=Path, default=Path("mooncake-register-results.jsonl"))
    parser.add_argument("--ack-gib", type=float, default=0.0, help="required capacity acknowledgement; must cover peak allocated bytes")
    args = parser.parse_args()

    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    regions = sorted(set(args.region_counts))
    sizes = sorted(set(args.sizes_mib))
    peak_bytes = max(regions) * max(sizes) * 1024**2
    peak_gib = peak_bytes / 1024**3

    print(f"host={socket.gethostname()} arch={platform.machine()} protocol={args.protocol}")
    print(f"region_counts={regions} sizes_mib={sizes} repeats={args.repeats} peak_allocated={peak_gib:.3f} GiB")
    print("NOTE: this is host-memory microbenchmarking, not SGLang KV/State registration or per-NIC native instrumentation.")
    if not args.run:
        print("DRY RUN: no memory allocated and no Mooncake/NIC calls made. Re-run with --run and explicit --ack-gib.")
        return 0
    if args.protocol.lower() in {"tcp", "socket"} or os.getenv("MC_FORCE_TCP") == "1":
        parser.error("RDMA experiment requested but TCP is selected; unset MC_FORCE_TCP and use an RDMA protocol")
    if args.ack_gib < peak_gib:
        parser.error(f"--ack-gib must be >= {peak_gib:.3f} for this matrix")
    if not args.device:
        print("WARNING: no device selected; Mooncake will auto-select. Record the actual selected NIC from native logs.", file=sys.stderr)

    try:
        from mooncake.engine import TransferEngine
        from mooncake import mooncake
    except Exception as exc:
        parser.error(f"Mooncake Python package unavailable: {exc}")

    engine = TransferEngine()
    host = socket.gethostname()
    init_start = time.perf_counter()
    rc = engine.initialize(host, "P2PHANDSHAKE", args.protocol, args.device)
    init_elapsed = time.perf_counter() - init_start
    if rc != 0:
        raise RuntimeError(f"TransferEngine.initialize failed rc={rc}")
    print(f"engine_init_s={init_elapsed:.3f} device={args.device or '<auto>'}")

    allocator = mooncake.MooncakeHostMemAllocator()
    allocated: list[tuple[int, int]] = []
    registered: list[int] = []
    uncertain: list[int] = []
    try:
        for size_mib in sizes:
            for count in regions:
                for repeat in range(args.repeats):
                    batch: list[tuple[int, int]] = []
                    try:
                        for _ in range(count):
                            length = size_mib * 1024**2
                            ptr = allocator.alloc(length)
                            if not ptr:
                                raise RuntimeError(f"allocator returned null for {length} bytes")
                            batch.append((int(ptr), length))
                            allocated.append((int(ptr), length))

                        ptrs = [ptr for ptr, _ in batch]
                        lengths = [length for _, length in batch]
                        start = time.perf_counter()
                        result = engine.batch_register_memory(ptrs, lengths)
                        elapsed = time.perf_counter() - start
                        record = {
                            "host": host,
                            "arch": platform.machine(),
                            "protocol": args.protocol,
                            "device_requested": args.device or "auto",
                            "size_mib": size_mib,
                            "regions": count,
                            "bytes": sum(lengths),
                            "repeat": repeat,
                            "register_elapsed_s": elapsed,
                            "return_code": result,
                        }
                        with args.output.open("a", encoding="utf-8") as output:
                            output.write(json.dumps(record, sort_keys=True) + "\n")
                        print(json.dumps(record, sort_keys=True))
                        if result != 0:
                            uncertain.extend(ptrs)
                            raise RuntimeError(f"batch_register_memory failed rc={result}; aborting without blind retry")
                        registered.extend(ptrs)
                    except Exception:
                        raise
    finally:
        if registered:
            rc = engine.batch_unregister_memory(registered)
            print(f"batch_unregister_rc={rc} registered_ptrs={len(registered)}")
            if rc != 0:
                print("WARNING: deregistration failed; memory is retained until process exit.", file=sys.stderr)
                uncertain.extend(registered)
        if uncertain:
            print(
                f"WARNING: {len(uncertain)} pointers may still be registered; "
                "allocator memory will not be freed explicitly. Process exit is the cleanup boundary.",
                file=sys.stderr,
            )
            uncertain_set = set(uncertain)
            allocated = [(ptr, size) for ptr, size in allocated if ptr not in uncertain_set]
        if allocated:
            for ptr, _ in allocated:
                allocator.free(ptr)
        engine.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
