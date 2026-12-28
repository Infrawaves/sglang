# B200/GB300 startup optimization experiments

These scripts collect evidence for proposal items 07-2/07-3, 08-1 and 08-3. They do not change node configuration or SGLang serving settings.

## Before the machine is available

Run from the repository checkout:

```bash
cd /path/to/sglang
bash benchmark/hicache/startup_opt/collect_host_topology.sh ./results/baseline-host
python3 benchmark/hicache/startup_opt/bench_mooncake_register.py
```

The Python command is intentionally a dry-run unless `--run` is supplied. The collector gathers architecture, NUMA, memory/hugepage, GPU topology, and visible RDMA device information; it does not install tools or modify sysctls. Missing optional host utilities are recorded as unavailable.

## On a dedicated test node only

1. Confirm that production workloads are stopped and sufficient host memory is available.
2. Inspect `--help`; set a reduced matrix first if memory is constrained. Peak simultaneously allocated memory is `max(--region-counts) * max(--sizes-mib)`; default is 7 GiB.
3. Record exact image/model/parallelism, cold or warm cache, CPU affinity, protocol, and selected NIC. Run one baseline first:

```bash
python3 benchmark/hicache/startup_opt/bench_mooncake_register.py \
  --run --protocol rdma --device mlx5_0 \
  --sizes-mib 1,64 --region-counts 1,12,32,64,112 \
  --repeats 1 --ack-gib 7 --output ./results/mooncake-mr.jsonl
```

Do not assume `mlx5_0` is the correct device; use `nvidia-smi topo -m`, `ibdev2netdev`, and Mooncake native logs to establish the actual GPU/NIC/NUMA mapping. `--device` is passed as Mooncake's device name; confirm its format against the installed Mooncake build. The script does not claim per-NIC attribution: that requires native Mooncake instrumentation and should be a separate build/experiment.

The benchmark allocates host buffers and registers each batch with Mooncake. Registration failure aborts immediately, does not blindly retry, and treats the failed batch's registration state as uncertain. Cleanup attempts deregistration for known successful batches; uncertain buffers are deliberately not explicitly freed before process exit. Run only on an isolated test node and archive all output.

## Experiment grid

- **08-1 / 08-3 fixed-byte vs region-count:** keep total bytes fixed (e.g. 1 GiB) and vary region counts; then keep count fixed and vary sizes. The supplied script's simple Cartesian sweep is a smoke test; for controlled fixed-byte comparisons pass appropriately paired `--sizes-mib` and `--region-counts` in separate invocations so each run has one interpretable factor.
- **07-2 allocator/pages/NUMA:** run separately for Mooncake allocator and any supported alternative. Do not infer that `SGLANG_HUGEPAGE_SIZE` controls Mooncake allocator pages. Record `/proc/<pid>/smaps`, `numastat -p <pid>`, `perf stat` page faults, allocation/register timings and host peak RSS. HugeTLB reservation changes require a separate approved maintenance plan; these scripts never change it.
- **07-3 concurrent CPU allocations:** this microbenchmark does not yet exercise SGLang allocator concurrency. First establish a serial baseline and allocator thread-safety/API semantics. For a code experiment, use distinct allocator instances per worker and begin at two allocation tasks per rank; do not parallelize CUDA pinning or RDMA registration in the same experiment.
- **07-4 / 08-2:** require SGLang integration changes and real startup runs. Use server logs and a separate patch/test branch; this standalone probe cannot validate Future ownership transfer, graph-capture overlap, Aux completion, or Ready gating.

Collect one bundle per run:

```bash
bash benchmark/hicache/startup_opt/collect_run_bundle.sh ./results/run-A /path/to/server.log
```

For allocator and NUMA comparisons, record each buffer's allocation time, page size, NUMA placement, minor/major faults and peak RSS. For RDMA comparisons, retain rank/GPU/NIC, count/bytes, elapsed time and return code. A script-level batch measurement is not a substitute for native per-NIC measurements or real PD data correctness/throughput tests.

## Safety / interpretation

- No default command allocates/registers memory; `bench_mooncake_register.py` requires explicit `--run` and a sufficient `--ack-gib`.
- Do not change hugepage pools, NIC configuration, or production launch settings as part of a quick experiment.
- Repeat each arm at least three times when capacity permits. Keep image, model, CPU/NUMA binding and cache state fixed; report medians and all per-rank samples.
- Verify real PD correctness, startup readiness, cleanup after failures, HiCache bandwidth/TTFT/throughput, and host memory pressure before adopting a change.
