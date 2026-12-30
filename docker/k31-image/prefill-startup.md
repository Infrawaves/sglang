# K3.1 prefill startup

The performance options are opt-in. Mooncake PD always checks registration status and
publishes the prefill route only after registration and receiver startup. If KV
registration or deregistration fails, restart the worker. The engine cannot safely
retry a partially completed batch.

Keep the image, host memory ratios, graph shapes,
warmups and cache state fixed when comparing runs. Record the time from the earlier
container start to the leader's Ready log and verify HTTP readiness separately.

## PD registration and host memory

For a single-stage CUDA prefill with Mooncake PD over RDMA and embedded Mooncake
HiCache in `buffer_only` mode, the following settings can be tested independently.

| Environment variable | Effect |
| --- | --- |
| `SGLANG_HICACHE_MOONCAKE_REUSE_TE=0` | Keep the PD transfer engine separate from the storage engine. Required for preregistration. |
| `SGLANG_MOONCAKE_PREFILL_PREREGISTER=1` | Start registering stable GPU regions before host cache construction. Join before PD takes ownership and register remaining metadata then. |
| `SGLANG_HICACHE_MOONCAKE_PRIVATE_THREADS=2` | Use private anonymous host mappings on Linux x86-64 or ARM64 with CUDA. Workers inherit rank affinity. Keep the original CUDA registration and page locks. |
| `SGLANG_HICACHE_MOONCAKE_DISABLE_THP=1` | Request base pages for these private mappings when transparent huge page compaction is expensive. No host-wide change. |
| `SGLANG_HICACHE_PREFETCH_BYTES` | PP1 only. Optional comma-separated pool sizes in bytes, in allocation order, for one rank. Starts CPU prefault during capture. |

Private mappings cannot be shared with standalone clients. External Mooncake configuration,
SSD offload, SPDK and explicit huge pages retain the original allocator. Prefault requires the
private allocator. For multi-rank planned runs, pass `--enable-hicache-host-prefault`
**on every node** as well as the size plan. Without the launch-wide flag, multi-rank
workers skip both reservations and the vote. Elastic EP skips reservations. To switch
from private pools to a standalone client, restart with private allocation disabled;
runtime reattachment cannot convert anonymous memory to a shared memfd.

Before touching pages, multi-rank Mooncake buffer-only prefill
workers use one CPU all-reduce to check that every rank has a usable plan within
its budget after rounding each mapping up to a page boundary. PP2 first checks
mode and plan validity across stages before model loading. Auto-sizing applies
the configured host memory fraction once. If any rank lacks a plan or exceeds
its limit, all ranks skip prefault and size pools normally. If a pool's actual
size differs from the plan, its rank discards unused reservations and allocates
using the real dimensions.
Independent DP replicas (resolved `dp_size > 1`) skip reservations because their
separate TP/PP worlds can share one host budget. Size their regular pools for
the combined footprint. Attention DP within one world remains eligible.
Node-shared MLA, KDA node aggregation and draft node merge skip reservations. If the
cgroup budget cannot be established, only the speculative reservation is skipped;
normal sizing rules still apply.

## Two-stage calibration

Use two SM100 nodes, one PP stage per node, TP8/EP8/DCP8, Mooncake prefill and serial
weight loading. Choose exactly one startup mode.

- `SGLANG_K31_SEED_PP2=1` validates a configured `remote_instance` reader with the
  `transfer_engine` backend. Keep the existing authorized Seed configuration. The loader
  can still fall back to disk. Exclude those runs.
- `SGLANG_K31_DUMMY_PP2=1` is for isolated `--load-format dummy` runs without a
  Seed endpoint or Seed publishing. Dummy timings do not include real weight transfer.

With either mode, fixed pools can register during attention initialization. Their GPU
registration finishes before graph capture to avoid concurrent CUDA calls. CPU prefault
can continue during capture. Resizable pools register after capture. Leave the PP1 size
list empty. To calibrate a real reader,
first disable preregistration and private allocation, leave both size hints unset, and
collect one complete startup log per stage. Keep the PP/TP prefixes.

```bash
python3 test/manual/k31_seed_report.py pp0.log pp1.log --mode control --plan-out sizes.env > control.json
```

The report checks for 16 successful target loads, locked host buffers, registration and
scheduler readiness. Check the expected protocol, graph shapes, storage warmup, HTTP status,
PD transfer and runtime metrics separately. Enable the private allocator and preregistration
for a candidate run. Pass the same `SGLANG_K31_SEED_RANK_BYTES` value to both stages for
a planned run together with `--enable-hicache-host-prefault`. Use the generated file as a Docker env file or preserve its JSON quotes when
setting the variable. Each rank consumes only its own sizes. Recalibrate when the image,
model, parallelism, partition or capacity changes.

```bash
python3 test/manual/k31_seed_report.py candidate0.log candidate1.log --mode candidate --baseline control.json
python3 test/manual/k31_seed_report.py planned0.log planned1.log --mode planned --baseline control.json
```

Planned runs log the target page size per mapping. The checker interprets
older logs without this field as 4 KiB pages.

Use fresh logs and a fresh control JSON. Each host allocation must report the actual
mapping: `mooncake_native` for control and `private_anon` for candidate/planned. The
per-rank `pd_s` is registration work (synchronous batch or `gpu_s + remaining_s`), not
elapsed startup time. `before_capture_wait_s`, `before_pin_wait_s` and `join_s` are
main-thread waits; do not add them to registration work. Compare HTTP readiness separately.

## Independent options

- `SGLANG_K31_CUDA_INIT_OVERLAP=1` overlaps driver initialization with CLI imports for an
  explicit `sglang serve --model-type llm` dummy or Seed launch. Use a fixed
  `CUDA_VISIBLE_DEVICES` mask and spawned workers. Leave disabled for fork-based launchers.
  Seed readers require explicit `--disaggregation-mode prefill --nnodes 2 --tp-size 8`,
  `--load-format remote_instance --remote-instance-weight-loader-backend transfer_engine`
  and either `--pp-size 1` (GB300, leave `SGLANG_K31_SEED_PP2` unset) or
  `--pp-size 2` (B200, set `SGLANG_K31_SEED_PP2=1`). Specify the Seed IP and service
  port explicitly. Memory saver and explicit local disk loads skip Seed overlap.
  If a remote load later falls back to disk, driver initialization may already
  have run. Exclude those trials.
  On GB300, keep KDA node aggregation enabled. Only private pools use the thread and
  THP options above. Leave both pool size plans unset. Check for a madvise warning
  before attributing a timing change to base pages.
- Build `docker/k31.Dockerfile` with `--build-arg K31_PATCH_FLASHINFER_KDA=1` to apply
  the source-checked FlashInfer patch. At runtime set `FLASHINFER_KDA_SGLANG_CACHE=1`
  and `SGLANG_CUTE_AOT_CACHE_DIR` to a trusted, private, per-image cache. Cache entries
  are executable. Keep separate directories per architecture. A miss still compiles the
  original CuTe entry. On an isolated B200, run `python3 test/manual/verify_flashinfer_kda_cache.py --prime`
  and repeat without `--prime` in a fresh process to verify that the cached pass has no
  compilation and matches the JIT outputs and state updates.
