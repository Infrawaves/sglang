"""Opt-in flight recorder for buffer-only PD prefill. Standard library only.

Each rank owns one fixed-size tmpfs file. Each producer thread exclusively
writes its lane. No JSON, logging, queue locks or device operations per event.
The file can be copied after the wave, without stopping the server. See
scripts/cache_schedule_trace.md for interpretation and capture instructions.
"""

from __future__ import annotations

import hashlib
import json
import logging
import mmap
import os
import socket
import struct
import tempfile
import threading
import time
from pathlib import Path

# Storage threads restart on flush_cache. Reuse the lane for each role only
# after the controller has joined its previous worker.
ROLES = ("scheduler", "query", "pp", "io", "ack")
LANES = len(ROLES)
HEADER = 4096
MAGIC = "sglang-cache-trace-v1"
# Sequence numbers bracket each record. Zero the leading stamp before reuse.
ROW = struct.Struct("<QQ32s96sqqq48s8qQ")
STAMP = struct.Struct("<Q")
# Positional CPU integers on the hot path; field names applied offline.
FIELDS = {
    "scheduler_received": "api_created_perf_ns scheduler_recv_perf_ns",
    "transfer_read_ahead": "frame_bytes duration_ns",
    "exists_start": "",
    "exists_end": "pages",
    "poll_cut": "hits acks",
    "budget_change": "old_chunk new_chunk",
    "discard": "completed expected",
    "deadline": "completed",
    "pp_take": "",
    "batch_member": "forward_iter prefix new_tokens",
    "abandon": "",
    "prefetch_skip": "tokens",
    "h2d_submit": "consumer_index tokens",
    "waiting_enter": "",
    "prefill_result": "forward_iter cached device host storage",
    "match": "device host storage",
    "continuation_limit": "limit",
    "prefetch_submit": "prefix tokens",
    "pp_ticket": "prefix tokens",
    "query_start": "tokens assumed",
    "query_end": "local_hit",
    "query_error": "",
    "hit_sync_start": "local_vote",
    "hit_sync_done": "hit kv_pages mamba_pages indexer_pages",
    "hit_consumed": "hit",
    "host_defer": "tokens",
    "pp_alloc": "requested granted",
    "io_queued": "tokens",
    "io_start": "tokens",
    "kv_read_done": "pages",
    "aux_read_done": "mamba_pages",
    "io_end": "",
    "ack_ready": "",
    "ack_consumed": "completed current",
    "prefetch_retired": "hit expired",
    "staged": "prefix tokens occupied",
    "stage_release": "tokens",
    "load_begin": "tokens",
    "load_defer": "tokens",
    "h2d_queued": "tokens",
    "h2d_ack": "tokens occupied locked",
    "evict": "requested freed mamba_requested mamba_freed duration_ns",
    "anchor": "full_match",
    "drain_counts": "hits acks writes loads",
    "build_begin": "waiting bootstrap running",
    "budget": "chunk input candidates",
    "continuation_defer": "",
    "host_grant": "tokens",
    "pp_alloc_failed": "units",
    "query_queued": "hit",
    "ack_sync": "completed mamba_pages",
    "ack_sync_begin": "completed",
    "cache_reset": "",
    "pp_ready_check": "ready",
    "decision": "added remaining_chunk remaining_input",
    "oversize": "tokens",
    "candidate": "",
    "skip": "",
    "reject": "",
    "admit": "prefix new_tokens chunked",
    "tier_hit": "device host storage",
    "scan_end": "scanned unscanned selected remaining_chunk remaining_input new_tokens cached_tokens",
    "build_end": "bs new_tokens",
    "device": "capacity free evictable mamba_capacity mamba_free mamba_evictable",
    "host": "capacity free prefetch_occupied write_staged backlog locked mamba_capacity mamba_free",
    "queues": "pending_alloc staged load_back pending_write backup",
    "launch": "forward_iter bs new_tokens consumer_index",
    "forward": "forward_id",
    "run_return": "forward_iter",
}


def rid_bytes(rid: str) -> bytes:
    raw = rid.encode("utf-8", errors="replace")
    if len(raw) > 96 or b"\0" in raw:
        return b"digest:" + hashlib.blake2s(raw).hexdigest().encode()
    return raw


class Recorder:
    def __init__(self, directory, capacity, tp, pp, dp, pp_size=1):
        if not 1 <= capacity <= 262144:
            raise ValueError("cache trace capacity must be in [1, 262144]")
        self.capacity = capacity
        self.seqs = [0] * LANES
        self.owner = threading.get_ident()
        self.tp = tp
        self.round = self.last_round = self.pending_round = 0
        self.stop = ""
        self.scanned = 0
        self.errors = 0
        directory = Path(directory)
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        size = HEADER + capacity * LANES * ROW.size
        with tempfile.NamedTemporaryFile(
            dir=directory,
            prefix=f"pp{pp}-tp{tp}-dp{dp}-{os.getpid()}-",
            suffix=".cst",
            delete=False,
        ) as f:
            self.path = Path(f.name)
            try:
                # Reserve space before mapping: a sparse file on a full tmpfs
                # can otherwise SIGBUS on the first write to a new page.
                if "posix_fallocate" in vars(os):
                    os.posix_fallocate(f.fileno(), 0, size)
                else:
                    block = bytes(1 << 20)
                    for start in range(0, size, len(block)):
                        f.write(block[: min(size - start, len(block))])
                    f.flush()
                self.buf = mmap.mmap(f.fileno(), size)
                # Touch mappings during startup, not on the first measured requests.
                for offset in range(0, size, mmap.PAGESIZE):
                    self.buf[offset] = 0
                mono = time.monotonic_ns()
                wall = time.time_ns()
                mono = (mono + time.monotonic_ns()) // 2
                header = dict(
                    format=MAGIC,
                    tp=tp,
                    pp=pp,
                    dp=dp,
                    pid=os.getpid(),
                    host=socket.gethostname(),
                    capacity=capacity,
                    pp_size=pp_size,
                    monotonic_ns=mono,
                    wall_ns=wall,
                    perf_ns=time.perf_counter_ns(),
                )
                self.buf[:HEADER] = json.dumps(header).encode().ljust(HEADER, b"\0")
            except Exception:
                self.path.unlink(missing_ok=True)
                raise

    def _lost(self):
        self.errors += 1
        STAMP.pack_into(self.buf, HEADER - STAMP.size, self.errors)

    def record(self, name, handle=None, *values, op=-1, reason="", pp=False):
        try:
            now = time.monotonic_ns()
            lane = 0
            if threading.get_ident() != self.owner:
                if name in ("ack_ready", "ack_sync", "ack_sync_begin"):
                    lane = 4
                elif name in ("io_start", "kv_read_done", "aux_read_done", "io_end"):
                    lane = 3
                elif pp:
                    lane = 2
                else:
                    lane = 1
            seq = self.seqs[lane] + 1
            self.seqs[lane] = seq
            offset = (
                HEADER + (lane * self.capacity + (seq - 1) % self.capacity) * ROW.size
            )
            # Worker operations overlap arbitrary scheduler rounds. Never label
            # an ACK with the round that happened to be running on the CPU.
            schedule = self.round if lane == 0 else 0
            rid = ""
            attempt = -1
            if handle is not None:
                rid, attempt = handle.rid, handle.attempt_id
            STAMP.pack_into(self.buf, offset, 0)
            ROW.pack_into(
                self.buf,
                offset,
                0,
                now,
                name.encode(),
                rid_bytes(rid or ""),
                attempt,
                op,
                schedule,
                (reason or "").encode(),
                *values,
                *(-1,) * (8 - len(values)),
                seq,
            )
            STAMP.pack_into(self.buf, offset, seq)
        except Exception:
            # An invalid diagnostic value must never change the inference path.
            self._lost()

    def operation(self, name, operation, *values, reason=""):
        try:
            self.record(
                name,
                operation.handle,
                *values,
                op=operation.id,
                reason=reason,
                pp=operation.is_pp_broadcast,
            )
        except AttributeError:
            self._lost()

    def begin(self, *, cache, waiting, bootstrap, running):
        self.last_round += 1
        self.round = self.last_round
        self.stop = "queue_exhausted"
        self.scanned = 0
        self.record(
            "build_begin",
            None,
            len(waiting),
            len(bootstrap.queue) if bootstrap is not None else 0,
            len(running.reqs),
        )
        self.snapshot(cache, "before")

    def candidate(self, req):
        self.scanned += 1
        self.record("candidate", req.cache_request_handle)

    def reject(self, req, reason):
        self.stop = reason
        self.record("reject", req.cache_request_handle, reason=reason)

    def decision(self, req, adder, verdict):
        added = bool(adder.can_run_list) and adder.can_run_list[-1] is req
        self.record(
            "decision",
            req.cache_request_handle,
            added,
            adder.rem_chunk_tokens if adder.rem_chunk_tokens is not None else -1,
            adder.rem_input_tokens,
            reason=verdict,
        )

    def stop_after_adder(self, adder, verdict, added):
        if added:
            if verdict == "NO_TOKEN":
                self.stop = "capacity_after_admit"
            elif adder.rem_input_tokens <= 0:
                self.stop = "input_budget"
            elif adder.rem_chunk_tokens is not None and adder.rem_chunk_tokens <= 0:
                self.stop = "chunk_budget"
            else:
                self.stop = "other_after_admit"
        elif self.stop == "queue_exhausted":
            self.stop = verdict

    def finish_scan(self, adder, count):
        self.record(
            "scan_end",
            None,
            self.scanned,
            count - self.scanned,
            len(adder.can_run_list),
            adder.rem_chunk_tokens if adder.rem_chunk_tokens is not None else -1,
            adder.rem_input_tokens,
            adder.log_input_tokens,
            adder.log_hit_tokens,
            reason=self.stop,
        )

    def end(self, *, cache, batch):
        self.snapshot(cache, "after")
        self.record(
            "build_end",
            None,
            len(batch.reqs) if batch is not None else 0,
            batch.extend_num_tokens if batch is not None else 0,
            reason=self.stop,
        )
        self.pending_round = self.round if batch is not None else 0
        self.round = 0

    def launch(self, batch):
        self.round, self.pending_round = self.pending_round, 0
        self.record(
            "launch",
            None,
            batch.forward_iter,
            len(batch.reqs),
            batch.extend_num_tokens,
            batch.hicache_consumer_index,
        )

        if self.tp == 0:
            for req in batch.reqs:
                self.record(
                    "batch_member",
                    req.cache_request_handle,
                    batch.forward_iter,
                    req.prefix_len,
                    req.extend_len if req.extend_end is not None else -1,
                )

    def returned(self, batch):
        self.record("run_return", None, batch.forward_iter)
        self.round = 0

    def snapshot(self, cache, phase):
        # Static K3.1 pools: lengths/counters only. Do not run an allocator
        # reclaim, gather a diagnostic tensor or take a new queue lock here.
        try:
            a = cache.token_to_kv_pool_allocator
            state = a.state_slots
            self.record(
                "device",
                None,
                a.size_full,
                a.available_size(),
                cache.full_evictable_size(),
                a.state.pool.size if state is not None else -1,
                state.available_size() if state is not None else -1,
                cache.mamba_evictable_size() if state is not None else -1,
                reason=phase,
            )
            cc, pipe = cache.cache_controller, cache.buffer_pipeline
            if cc is None or pipe is None:
                return
            h = cc.mem_pool_host
            entry = h.entry_map.get("mamba")
            m = entry.host_pool if entry is not None else None
            self.record(
                "host",
                None,
                h.logical_size,
                h.available_size(),
                cc.prefetch_tokens_occupied,
                pipe.write_staged_tokens_,
                pipe.write_backlog_tokens_,
                pipe.anchor_locked_tokens_,
                m.size if m is not None else -1,
                m.available_size() if m is not None else -1,
                reason=phase,
            )
            self.record(
                "queues",
                None,
                len(pipe.pending_hit_allocs),
                len(pipe.staged_prefetches),
                len(pipe.ongoing_buffer_load_back),
                len(pipe.pending_write_queue),
                len(pipe.ongoing_backup),
                reason=phase,
            )
        except Exception:
            self._lost()


# One scheduler per process. Read these through the module, not by value.
active: Recorder | None = None
leader: Recorder | None = None


def initialize(*, directory, capacity, parallel):
    global active, leader
    active = leader = None
    if not directory:
        return
    try:
        active = Recorder(
            directory,
            capacity,
            parallel.tp_rank,
            parallel.pp_rank,
            parallel.dp_rank or 0,
            parallel.pp_size,
        )
        if parallel.tp_rank == 0:
            leader = active
        logging.getLogger(__name__).info("Cache schedule recorder: %s", active.path)
    except Exception:
        logging.getLogger(__name__).exception("Cache schedule recorder disabled")
