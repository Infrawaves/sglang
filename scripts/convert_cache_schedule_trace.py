"""Convert local cache schedule rings to JSONL and a Perfetto Chrome trace."""

from __future__ import annotations

import argparse
import json
import runpy
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

# Read the exact capture schema without importing the serving stack or PyTorch.
SOURCE = (
    Path(__file__).resolve().parents[1]
    / "python/sglang/srt/observability/cache_schedule_trace.py"
)
schema = SimpleNamespace(**runpy.run_path(str(SOURCE)))


def read_ring(path):
    events = []
    with path.open("rb") as f:
        header = f.read(schema.HEADER)
        meta = json.loads(header.split(b"\0", 1)[0])
        capacity = meta["capacity"]
        if meta["format"] != schema.MAGIC or not 1 <= capacity <= 262144:
            raise ValueError(f"Invalid ring header in {path}")
        meta["errors"] = schema.STAMP.unpack_from(
            header, schema.HEADER - schema.STAMP.size
        )[0]
        meta["missing"] = {}
        meta["invalid"] = 0
        for role in schema.ROLES:
            data = f.read(capacity * schema.ROW.size)
            if len(data) != capacity * schema.ROW.size:
                raise ValueError(f"Truncated ring: {path}")
            maximum = valid = 0
            for index, row in enumerate(schema.ROW.iter_unpack(data)):
                seq, ts, name, rid, attempt, op, schedule, reason, *values, end = row
                if not seq and not end and not ts:
                    continue
                if not seq or seq != end or (seq - 1) % capacity != index:
                    meta["invalid"] += 1
                    continue
                name = name.rstrip(b"\0").decode()
                fields = schema.FIELDS[name].split()
                args = dict(zip(fields, values))
                if reason.strip(b"\0"):
                    args["reason"] = reason.rstrip(b"\0").decode()
                rid = rid.rstrip(b"\0").decode()
                events.append(
                    dict(
                        source=path.name,
                        tp=meta["tp"],
                        pp=meta["pp"],
                        dp=meta["dp"],
                        role=role,
                        seq=seq,
                        mono_ns=ts,
                        wall_ns=meta["wall_ns"] + ts - meta["monotonic_ns"],
                        name=name,
                        rid=rid,
                        attempt=attempt,
                        op=op,
                        schedule_id=schedule,
                        args=args,
                    )
                )
                maximum = max(maximum, seq)
                valid += 1
            if maximum > valid:
                meta["missing"][role] = maximum - valid
        if f.read(1):
            raise ValueError(f"Unexpected ring size: {path}")
    events.sort(key=lambda e: e["mono_ns"])
    return meta, events


# End points are host observations, not CUDA completion timestamps.
PHASES = {
    "query_start": ("prefetch_submit", "submit to query"),
    "exists_end": ("exists_start", "backend exists"),
    "hit_sync_done": ("hit_sync_start", "hit consensus"),
    "hit_consumed": ("query_queued", "hit waiting for scheduler"),
    "host_grant": ("hit_consumed", "hit to host grant"),
    "io_start": ("io_queued", "IO queue"),
    "kv_read_done": ("io_start", "KV read phase"),
    "aux_read_done": ("kv_read_done", "aux phase"),
    "ack_sync": ("ack_sync_begin", "progress ACK consensus"),
    "ack_ready": ("io_end", "completion queue and sync"),
    "ack_consumed": ("ack_ready", "ACK to scheduler"),
    "load_begin": ("staged", "staged to first load attempt"),
    "h2d_ack": ("h2d_queued", "H2D queue to scheduler ACK"),
}


def _remember_local_event(last, request, op, name, ts):
    if name in (
        "scheduler_received",
        "anchor",
        "pp_alloc",
        "pp_alloc_failed",
        "hit_sync_start",
        "query_error",
        "exists_end",
        "host_grant",
        "oversize",
        "prefetch_submit",
        "pp_ticket",
        "query_start",
        "exists_start",
        "query_end",
        "hit_sync_done",
        "query_queued",
        "hit_consumed",
        "host_defer",
        "io_queued",
        "io_start",
        "kv_read_done",
        "aux_read_done",
        "io_end",
        "ack_ready",
        "ack_consumed",
        "staged",
        "stage_release",
        "prefetch_retired",
        "abandon",
        "discard",
        "deadline",
        "h2d_queued",
        "h2d_ack",
    ):
        if (
            (op < 0 and name != "scheduler_received")
            or name in ("prefetch_submit", "pp_ticket")
            or request not in last
            or last[request][0] in (-1, op)
        ):
            last[request] = op, name, ts
    if name == "cache_reset":
        last.clear()


def chrome_events(meta, rows, pid):
    label = f"PP{meta['pp']} TP{meta['tp']} DP{meta['dp']} {meta['host']}:{meta['pid']}"
    yield dict(ph="M", name="process_name", pid=pid, tid=0, args={"name": label})
    threads = {}
    starts = {}
    builds = {}
    launches = {}
    decisions = defaultdict(list)
    scans = {}
    last = {}
    for row in rows:
        rid, attempt, op = row["rid"], row["attempt"], row["op"]
        name, args, sid = row["name"], row["args"], row["schedule_id"]
        ts = row["wall_ns"] / 1000
        track = f"{rid} / {attempt}" if rid else row["role"]
        if name in ("ack_sync_begin", "ack_sync"):
            track += " / ACK"
        if track not in threads:
            threads[track] = len(threads) + 1
            yield dict(
                ph="M",
                name="thread_name",
                pid=pid,
                tid=threads[track],
                args={"name": track},
            )
        where = dict(pid=pid, tid=threads[track], cat="cache_schedule")
        detail = dict(
            args, rid=rid, attempt=attempt, op=op, schedule_id=sid, role=row["role"]
        )
        if name in ("host", "device", "queues"):
            for key, value in args.items():
                if key != "reason" and value >= 0:
                    yield dict(
                        **where,
                        ph="C",
                        name=f"{name}.{key}",
                        ts=ts,
                        args={"value": value},
                    )
            continue
        if name == "scheduler_received" and meta["pp"] == 0:
            # Only the first stage can share the API process's perf_counter clock.
            start = args["api_created_perf_ns"]
            end = args["scheduler_recv_perf_ns"]
            if 0 < start <= end:
                yield dict(
                    **where,
                    ph="X",
                    name="API created to scheduler recv",
                    ts=(meta["wall_ns"] + start - meta["perf_ns"]) / 1000,
                    dur=(end - start) / 1000,
                    args=detail,
                )
        request = rid, attempt
        _remember_local_event(last, request, op, name, ts)
        if name == "cache_reset":
            starts.clear()
        if name == "build_begin":
            builds[sid] = ts
        elif name in ("skip", "reject", "admit"):
            status = args.get("reason") or name
            if status == "prefetch_pending" and request in last:
                last_op, previous, when = last[request]
                detail.update(
                    last_local_event=previous, last_op=last_op, age_us=ts - when
                )
                status += f" (last: {previous})"
            decisions[sid].append(f"{rid}: {status}")
        elif name == "scan_end":
            detail["decisions"] = "; ".join(decisions.pop(sid, []))
            scans[sid] = detail
        elif name == "build_end" and sid in builds:
            begin = builds.pop(sid)
            detail.update(scans.pop(sid, {}))
            yield dict(
                **where,
                ph="X",
                ts=begin,
                dur=ts - begin,
                args=detail,
                name=f"build #{sid} bs={args['bs']} new={args['new_tokens']} {args.get('reason', '')}",
            )
        elif name == "launch":
            launches[args["forward_iter"]] = (ts, detail)
        elif name == "run_return" and args["forward_iter"] in launches:
            begin, launch = launches.pop(args["forward_iter"])
            yield dict(
                **where,
                ph="X",
                ts=begin,
                dur=ts - begin,
                args=launch,
                name=f"run_batch CPU #{sid} bs={launch['bs']} new={launch['new_tokens']}",
            )
        if op >= 0:
            key = (rid, attempt, op)
            if name in PHASES:
                previous, phase = PHASES[name]
                begin = starts.pop((key, previous), None)
                if begin is not None:
                    yield dict(
                        **where,
                        ph="X",
                        ts=begin,
                        dur=ts - begin,
                        args=detail,
                        name=phase,
                    )
            if name in START_NAMES:
                starts[key, name] = ts
        title = name + (": " + args["reason"] if "reason" in args else "")
        yield dict(**where, ph="i", s="t", ts=ts, name=title, args=detail)


START_NAMES = {start for start, _ in PHASES.values()}


def convert(paths, prefix):
    jsonl = Path(str(prefix) + ".jsonl")
    trace = Path(str(prefix) + ".trace.json")
    if jsonl.exists() or trace.exists():
        raise FileExistsError(f"Choose an unused output prefix: {prefix}")
    with jsonl.open("x") as raw, trace.open("x") as out:
        out.write('{"traceEvents":[')
        first = True
        for pid, path in enumerate(paths, 1):
            meta, rows = read_ring(path)
            print(
                f"{path}: {len(rows)} events; overwritten/gaps={meta['missing']}, invalid={meta['invalid']}, errors={meta['errors']}",
                file=sys.stderr,
            )
            print(json.dumps(dict(name="metadata", source=path.name, **meta)), file=raw)
            for row in rows:
                print(json.dumps(row), file=raw)
            for event in chrome_events(meta, rows, pid):
                if not first:
                    out.write(",\n")
                first = False
                json.dump(event, out, separators=(",", ":"))
        out.write("]}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rings", nargs="+", type=Path)
    parser.add_argument("-o", "--prefix", required=True, type=Path)
    options = parser.parse_args()
    convert(options.rings, options.prefix)
