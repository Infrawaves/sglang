"""Offline verification of two single-attempt, complete PP2 scheduler logs."""

import argparse
import json
import math
import re
import sys
from pathlib import Path

RANK = re.compile(r"\bPP(\d+)\b[^\]\n]*?\bTP(\d+)\b")
FALLBACK = re.compile(
    r"Falling back to loading weights from disk|Transfer from the seed instance raised"
    r"|Cannot transfer weights from the seed|[Ss]cheduler hit an exception"
    r"|\[seed\] peer unavailable|Host buffer mlock.*failed|mlock of .*failed"
    r"|Mooncake startup registration failed|HiCache prefault size changed"
    r"|Parallel private host allocation failed|Prefault failed; retrying|Invalid cache object|KDA cache (lookup|export) failed"
    r"|load-publisher disabled|Failed to (?:register memory|setup Mooncake store)"
)
MARKER = re.compile(
    r"\[(?:seed-pp2|startup-timing)\] (target_loaded|host|seed_pp2|seed_pp2_scheduler_ready|pd_sync|mooncake_prereg_summary|hicache_prefault_take|kda_cache)\b"
)
FIELDS = re.compile(r"\b(\w+)=([^\s]+)")
READY = "The server is fired up and ready to roll!"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def collect(streams, mode):
    rows = [
        dict(
            rank=r, sizes=[], alloc_s=0.0, pin_s=0.0, takes=[], kda_hits=0, kda_misses=0
        )
        for r in range(16)
    ]
    ready = 0
    for stage, stream in enumerate(streams):
        stage_page = None
        for line in stream:
            if "server_args=" in line or "request.received" in line:
                continue
            if FALLBACK.search(line):
                raise ValueError(f"stage {stage}: fallback or startup failure detected")
            if READY in line and stage == 0:
                ready += 1
            match = MARKER.search(line)
            if match is None:
                continue
            event = match[1]
            prefix = RANK.search(line[: match.start()])
            if not prefix and event == "kda_cache":
                continue
            require(prefix, f"stage {stage}: missing PP/TP log prefix for {event}")
            pp, tp = map(int, prefix.groups())
            require(pp == stage and 0 <= tp < 8, "wrong stage or tensor rank")
            rank = 8 * pp + tp
            row = rows[rank]
            fields = dict(FIELDS.findall(line[match.end() :]))
            if event in (
                "seed_pp2",
                "target_loaded",
                "host",
                "seed_pp2_scheduler_ready",
            ):
                require(int(fields["rank"]) == rank, "global rank mismatch")
            if event in ("seed_pp2", "pd_sync"):
                require(
                    (int(fields["pp"]), int(fields["tp"])) == (pp, tp),
                    "PP/TP rank mismatch",
                )
            if event == "seed_pp2":
                require("plan" not in row, "combined or repeated startup attempts")
                row["plan"] = int(fields["planned_pools"])
            elif event == "target_loaded":
                require("seed_s" not in row, f"rank {rank}: duplicate target load")
                row["seed_s"] = float(fields["elapsed"])
                row["protocol"] = fields["protocol"]
            elif event == "host":
                require(int(fields["locked"]) == 1, f"rank {rank}: host lock missing")
                size = int(fields["bytes"])
                require(size > 0, f"rank {rank}: invalid host extent")
                row["sizes"].append(size)
                for key in ("alloc_s", "pin_s"):
                    row[key] += float(fields[key])
                expected = "mooncake_native" if mode == "control" else "private_anon"
                mapping = fields.get("mapping", "unknown")
                require(
                    mapping == expected,
                    f"rank {rank}: expected {expected} mapping, got {mapping}",
                )
                row["mapping"] = mapping
            elif event == "hicache_prefault_take":
                # Old x86 calibration logs predate the page-size field.
                page = int(fields.get("page_size_bytes", 4096))
                require(page in (4096, 16384, 65536), "invalid target page size")
                if stage_page is None:
                    stage_page = page
                require(
                    page == stage_page, f"stage {stage}: inconsistent target page size"
                )
                row["page_size_bytes"] = page
                row["takes"].append(int(fields["bytes"]))
            elif event == "seed_pp2_scheduler_ready":
                require("scheduler_s" not in row, "multiple ready events")
                row["tokens"] = int(fields["tokens"])
                row["scheduler_s"] = float(fields["elapsed"].rstrip("s"))
            elif event in ("pd_sync", "mooncake_prereg_summary"):
                require("pd" not in row, f"rank {rank}: duplicate PD registration")
                row["pd"] = event
                if event == "pd_sync":
                    row["regions"] = int(fields["regions"])
                    row["pd_s"] = float(fields["elapsed"])
                else:
                    require(
                        int(fields["tp_rank"]) == tp, "registration TP rank mismatch"
                    )
                    gpu, remaining = (
                        int(fields["gpu_regions"]),
                        int(fields["remaining"]),
                    )
                    require(
                        gpu > 0 and remaining >= 0, "invalid registration region counts"
                    )
                    row["regions"] = gpu + remaining
                    for key in (
                        "gpu_s",
                        "remaining_s",
                        "join_s",
                        "before_pin_wait_s",
                        "before_capture_wait_s",
                        "overlap_s",
                    ):
                        row[key] = float(fields[key])
                    # Work, not critical-path time. Waits overlap the GPU batch.
                    row["pd_s"] = row["gpu_s"] + row["remaining_s"]
            elif event == "kda_cache":
                row["kda_hits" if "cache hit" in line else "kda_misses"] += 1
    require(ready == 1, "expected exactly one leader Ready marker")
    for row in rows:
        rank = row["rank"]
        for k in (
            "plan",
            "seed_s",
            "protocol",
            "scheduler_s",
            "tokens",
            "regions",
            "pd_s",
        ):
            require(k in row, f"rank {rank}: missing {k}")
        require(
            row["sizes"] and row["tokens"] > 0 and row["regions"] > 0,
            f"rank {rank}: incomplete pool evidence",
        )
        require(
            all(
                math.isfinite(value) and value >= 0
                for key, value in row.items()
                if key.endswith("_s")
            ),
            "invalid timings",
        )
        require(
            row["pd"]
            == ("pd_sync" if mode == "control" else "mooncake_prereg_summary"),
            f"rank {rank}: unexpected PD path",
        )
        if mode == "planned":
            require("page_size_bytes" in row, f"rank {rank}: incomplete prefault")
            page = row["page_size_bytes"]
            require(
                row["plan"] == len(row["sizes"])
                and row["takes"]
                == [(x + page - 1) // page * page for x in row["sizes"]],
                f"rank {rank}: incomplete prefault",
            )
        else:
            require(not row["takes"] and row["plan"] == 0, "unexpected prefault plan")
    return {
        "mode": mode,
        "target_seed_ranks": 16,
        "scheduler_max_s": max(r["scheduler_s"] for r in rows),
        "host_GiB": sum(sum(r["sizes"]) for r in rows) / 2**30,
        "ranks": rows,
    }


def compare(control, current):
    require(
        control["mode"] == "control" and len(control["ranks"]) == 16,
        "expected a 16-rank control",
    )
    for a, b in zip(control["ranks"], current["ranks"], strict=True):
        require(
            a.get("mapping") == "mooncake_native",
            "recollect control with mapping evidence",
        )
        for k in ("rank", "protocol", "sizes", "tokens", "regions"):
            require(a[k] == b[k], f"rank {a['rank']}: {k} differs from control")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pp0", type=Path)
    p.add_argument("pp1", type=Path)
    p.add_argument("--mode", required=True, choices=("control", "candidate", "planned"))
    p.add_argument("--baseline", type=Path)
    p.add_argument("--plan-out", type=Path)
    args = p.parse_args()
    with (
        args.pp0.open(errors="replace") as leader,
        args.pp1.open(errors="replace") as worker,
    ):
        result = collect([leader, worker], args.mode)
    if args.baseline:
        compare(json.loads(args.baseline.read_text()), result)
    if args.plan_out:
        require(args.mode == "control", "only a control can generate a plan")
        plans = {str(r["rank"]): r["sizes"] for r in result["ranks"]}
        with args.plan_out.open("x") as out:
            out.write(
                "SGLANG_K31_SEED_RANK_BYTES="
                + json.dumps(plans, separators=(",", ":"))
                + "\n"
            )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, TypeError, ValueError) as exc:
        sys.exit(f"Invalid PP2 trial: {exc}")
