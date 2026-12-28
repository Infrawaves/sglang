# Cache schedule trace (experimental)

Use only on an isolated PD prefill replica with HiCache `buffer_only` and a storage backend. No changes to Decode, Mooncake, router, admission policy, or profiler flags are needed. Use the same checkout for collection and conversion.

## Capture

Set on **all prefill ranks**, including the worker pod, before launch:

```bash
export SGLANG_DEBUG_CACHE_SCHEDULE_TRACE_DIR=/dev/shm/cache-trace/run01
export SGLANG_DEBUG_CACHE_SCHEDULE_TRACE_CAPACITY=16384  # optional, events per lane
```

Unset the directory for the baseline. The recorder starts after scheduler initialization and wraps continuously. There is no start/stop RPC. It does not enable the PyTorch profiler or OTel. No new GPU syncs or collectives are required. Each process creates a unique mode-0600 `.cst` file, preallocating 4096 + 5 x capacity x 288 bytes (22.5 MiB plus header per rank at the default). The upper bound is 262144 entries per lane. Check tmpfs and container memory first. Use a local memory-backed volume, **not NFS**. Initialization failure is logged and disables tracing locally. Files survive process restarts on the same volume; isolate runs by directory and PID. Do not truncate a mapped file.

Run a short wave with unique request IDs. Preserve the client timings and the response `meta_info` independently. Wait for the requests and outstanding cache work to drain. Copy the files from both pods while the instance is quiet, before deleting the pods. A live copy is not an atomic snapshot. The files contain request identifiers and timing/capacity data, not prompt tokens or KV contents. Use restricted storage for both captures and exports.

From the repository root on the analysis machine (Python 3.10+, standard library only):

```bash
umask 077
python3 -I scripts/convert_cache_schedule_trace.py captures/run01/*/*.cst -o sceneB
```

The converter produces `sceneB.jsonl` (metadata then monotonic-ordered events **per file**) and `sceneB.trace.json` (Chrome Trace Event format for Perfetto). Use a fresh output prefix. Check stderr for missing sequence numbers, invalid rows and recording errors. Missing includes overwritten history. Confirm the target requests and both ends of each measured interval survived, and verify every expected PP/TP rank is present. No event is inferred for a missing endpoint. Discard incomplete windows or increase the capacity and repeat.

## Diagnose a short batch

1. On TP0 of each stage, open a `build #...` slice. `scan_end` has scanned/unscanned candidate counts, actual selected count, remaining token budgets and the stopping reason. A `queue_exhausted` scan can still have skipped requests. A continuation is normally handled before scanning the waiting queue, so `selected` can exceed `scanned`. `budget_change` reports PP chunk expansion. A build with pending work but no launch is retained. Empty idle spins are omitted.
2. Inspect `candidate`, `skip`, `match`, `reject`, `admit`, and `decision` in that round. `OTHER` or `NO_TOKEN` can stop a scan **after** the candidate was admitted; check `added` and `batch_member`. `prefill_memory` and `final_shape` identify budget gates, not necessarily a single exhausted pool. `match` is before staged-prefix planning. `tier_hit` and `prefill_result` give cache accounting, not bytes transferred. Do not sum the prefix of a continuation as a fresh cache hit.
3. For `skip: prefetch_pending`, the converter reports the last observed local event, not global readiness. Inspect the same `rid` and `attempt` on all ranks. `op` distinguishes multiple submissions within an attempt **on one rank only**. Long IDs (>96 UTF-8 bytes) and IDs containing NUL are digested. Use `source` to separate process lifetimes. `schedule_id` is rank-local, with 0 outside a recorded scheduler round. On TP0, `batch_member` links the round to `forward_iter` and `forward` records the actual target `forward_id` used by the profiler. Do not assume these two counters are equal.
4. PP1: compare `query_queued` to `hit_consumed`, `host_grant` to `io_start`, `io_end` to `ack_ready`, `ack_ready` to `ack_consumed`, and `staged` to `load_begin`. Compare `poll_cut` (local queue counts) to `drain_counts` (agreed counts). Both count **queue entries**, including progressive ACKs, not requests. Producer events are immediately before queue publication, so allow for that boundary and cross-rank skew. A deadline can consume partial progress before the final ACK. Check `current`, `deadline`, `discard`, `prefetch_retired`, `load_defer`, and `stage_release` before attributing a hit.
5. PP2: PP0 issues `prefetch_submit`; each stage receives `pp_ticket`, allocates locally **before** the hit vote, and publishes readiness through the ticket rather than the scheduler hit queue. A zero vote may be a capacity failure or miss. `pp_ready_check` with zero means the PP0 decision was not ready; `pp_take` precedes the local ready wait. A miss still runs the completion protocol. Do not compare PP2 to PP1 by assuming the same sequence of events.
6. `device`, `host`, `queues` are CPU-side snapshots before and after a build, not atomic across workers. Units are logical tokens except Mamba slots, operation counts and explicit page fields. `-1` denotes unavailable fields or unbounded budgets. `evict` is device eviction per pass, not a victim list or a Mooncake eviction. L3 DRAM/SSD occupancy remains a separate shared metric.

`exists_start/end` wrap the storage backend lookup; assumed hits skip the lookup. `kv_read_done` and `aux_read_done` are **local host-side phase boundaries**; they may include failed/short reads, waits or skipped work, not pure network time. `ack_sync` records the reduced progress. `h2d_queued`, merged `h2d_submit` and `h2d_ack` are host observations, not GPU copy start/end. `run_batch CPU` is not GPU time. Use monotonic timestamps within a process. Wall times use a startup calibration; check host clock skew before comparing nodes. For PyTorch trace alignment use `baseTimeNanoseconds + ts * 1000` (Chrome timestamps in microseconds) and check `forward_id`.

With `SGLANG_ENABLE_DISAGG_PREFILL_EARLY_INGEST=1`, PP1 async HiCache can
stage one raw tokenizer frame on TP0 while the post-forward transfer MIN is
pending. `transfer_read_ahead` records the frame size (zero on a missed read)
and local receive duration in ns. A completed MIN skips the read. Decode,
request broadcast and L3 submission still occur at regular intake. The event
does not measure time saved or identify a request.

## Perturbation check

Alternate matched waves with tracing disabled and enabled, without GPU profiling first. Compare request arrival spacing, hit lengths, batch membership, step sizes, prefetch wait, latency and completion time. A change in batching matters even if median latency barely changes. Record an additional short GPU sample only if needed; explicitly set `with_stack: false`, `record_shapes: false`, `detailed_annotations: false`, and omit `MEM`. No zero-overhead guarantee.

```bash
python3 -m pytest -q test/manual/chunked_prefill/test_cache_schedule_trace.py
python3 -m pytest -q test/registered/unit/managers/test_prefill_adder.py test/registered/unit/mem_cache/test_pp_prefetch_ticket.py -k cache_trace
```
