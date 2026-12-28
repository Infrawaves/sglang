"""CPU-only wire and conversion tests. No serving stack or GPU required."""

import ast
import json
import runpy
import threading
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[3]
SRT = ROOT / "python/sglang/srt"
converter = NS(**runpy.run_path(str(ROOT / "scripts/convert_cache_schedule_trace.py")))
cst = converter.schema


def recorder(path, **kwargs):
    return cst.Recorder(path, tp=0, pp=0, dp=0, **kwargs)


def test_wrap_and_incomplete_slot(tmp_path):
    r = recorder(tmp_path, capacity=3)
    for i in range(5):
        r.record("forward", None, i)
    meta, events = converter.read_ring(r.path)
    assert [e["args"]["forward_id"] for e in events] == [2, 3, 4]
    assert meta["missing"] == {"scheduler": 2}
    cst.STAMP.pack_into(r.buf, cst.HEADER, 0)
    meta, events = converter.read_ring(r.path)
    assert meta["invalid"] == 1
    assert [e["seq"] for e in events] == [3, 5]
    r.buf.close()
    with r.path.open("r+b") as f:
        f.truncate(cst.HEADER + 1)
    with pytest.raises(ValueError, match="Truncated"):
        converter.read_ring(r.path)


def test_pp_worker_retry_and_ack_overlap(tmp_path):
    r = recorder(tmp_path, capacity=32, pp_size=2)
    r.round = 3
    handle = NS(rid="image-" + "a" * 100, attempt_id=2)
    op = NS(handle=handle, id=8, is_pp_broadcast=True)
    r.operation("prefetch_submit", op, 0, 32768)

    def worker():
        r.operation("pp_ticket", op, 0, 32768)
        r.operation("query_start", op, 32768, 0)
        r.operation("pp_alloc", op, 32768, 32768)
        r.operation("hit_sync_done", op, 32768, 64, 64, 64)
        r.operation("io_queued", op, 32768)
        r.operation("io_start", op, 32768)
        r.operation("ack_sync_begin", op, 16384)
        r.operation("kv_read_done", op, 64)
        r.operation("ack_sync", op, 16384, -1)
        r.operation("io_end", op)
        r.operation("ack_ready", op, reason="pp")

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    r.record("skip", handle, reason="prefetch_pending")
    r.operation("ack_consumed", op, 32768, 1, reason="pp")
    r.operation("staged", op, 0, 32768, 32768)
    r.operation("stage_release", op, 32768, reason="shrunk")
    r.operation("load_begin", NS(handle=handle, id=9, is_pp_broadcast=True), 32768)
    meta, rows = converter.read_ring(r.path)
    assert not meta["errors"] and not meta["missing"]
    assert len({row["rid"] for row in rows}) == 1 and rows[0]["rid"].startswith(
        "digest:"
    )
    assert {row["role"] for row in rows} == {"pp", "scheduler", "io", "ack"}
    assert all(
        row["schedule_id"] == (3 if row["role"] == "scheduler" else 0) for row in rows
    )
    trace = list(converter.chrome_events(meta, rows, 1))
    assert (
        next(e for e in trace if e["name"] == "skip: prefetch_pending")["args"][
            "last_local_event"
        ]
        == "ack_ready"
    )
    slices = {e["name"] for e in trace if e["ph"] == "X"}
    assert "ACK to scheduler" in slices and "progress ACK consensus" in slices
    assert "staged to first load attempt" not in slices
    r.buf.close()


def test_stopped_scan_does_not_reject_last_admission(tmp_path):
    r = recorder(tmp_path, capacity=100)
    req = NS(
        cache_request_handle=NS(rid="r", attempt_id=1),
        prefix_len=32768,
        extend_end=34816,
        extend_len=2048,
    )
    cache = NS(
        token_to_kv_pool_allocator=NS(
            size_full=7000000,
            available_size=lambda: 9000,
            state_slots=NS(available_size=lambda: 40),
            state=NS(pool=NS(size=250)),
        ),
        full_evictable_size=lambda: 8000,
        mamba_evictable_size=lambda: 20,
        cache_controller=NS(
            prefetch_tokens_occupied=100,
            mem_pool_host=NS(
                logical_size=1000, available_size=lambda: 900, entry_map={}
            ),
        ),
        buffer_pipeline=NS(
            write_staged_tokens_=0,
            write_backlog_tokens_=0,
            anchor_locked_tokens_=0,
            pending_hit_allocs=[],
            staged_prefetches={},
            ongoing_buffer_load_back={},
            pending_write_queue=[],
            ongoing_backup={},
        ),
    )
    adder = NS(
        can_run_list=[req],
        rem_chunk_tokens=0,
        rem_input_tokens=4096,
        log_input_tokens=2048,
        log_hit_tokens=32768,
    )
    batch = NS(
        reqs=[req], forward_iter=123, extend_num_tokens=2048, hicache_consumer_index=1
    )
    for result in (None, batch):
        r.begin(cache=cache, waiting=[req], bootstrap=None, running=NS(reqs=[]))
        r.candidate(req)
        if result is None:
            r.reject(req, "mamba_slots")
            r.stop_after_adder(adder, "NO_TOKEN", False)
        else:
            r.decision(req, adder, "OTHER")
            r.stop_after_adder(adder, "OTHER", True)
            r.finish_scan(adder, 3)
        r.end(cache=cache, batch=result)
    r.launch(batch)
    r.record("forward", None, 88)
    r.returned(batch)
    r.buf.close()
    converter.convert([r.path], tmp_path / "wave")
    meta, *events = map(json.loads, (tmp_path / "wave.jsonl").read_text().splitlines())
    assert meta["errors"] == meta["invalid"] == 0
    assert [e["args"]["reason"] for e in events if e["name"] == "build_end"] == [
        "mamba_slots",
        "chunk_budget",
    ]
    by_name = {e["name"]: e for e in events}
    assert by_name["scan_end"]["args"]["unscanned"] == 2
    assert by_name["decision"]["args"]["added"] == 1
    assert (
        by_name["forward"]["schedule_id"] == by_name["batch_member"]["schedule_id"] == 2
    )
    assert by_name["host"]["args"]["free"] == 900
    assert by_name["device"]["args"]["mamba_free"] == 40
    trace = json.loads((tmp_path / "wave.trace.json").read_text())["traceEvents"]
    assert any(e["ph"] == "C" and e["name"] == "device.free" for e in trace)
    assert len([e for e in trace if e["ph"] == "X"]) == 3
    with pytest.raises(FileExistsError):
        converter.convert([r.path], tmp_path / "wave")


def test_disabled_and_bad_values_are_nonfatal(tmp_path):
    init = cst.initialize
    ranks = NS(tp_rank=2, pp_rank=1, dp_rank=None, pp_size=2)
    init(directory=None, capacity=0, parallel=ranks)
    assert init.__globals__["active"] is None
    init(directory=tmp_path, capacity=0, parallel=ranks)
    assert init.__globals__["active"] is None and not list(tmp_path.iterdir())
    init(directory=tmp_path, capacity=2, parallel=ranks)
    r = init.__globals__["active"]
    assert init.__globals__["leader"] is None
    r.record("forward", None, object())
    r.record("forward", None, 12)
    meta, events = converter.read_ring(r.path)
    assert meta["errors"] == 1 and events[-1]["args"]["forward_id"] == 12
    r.buf.close()
    init(directory=None, capacity=0, parallel=ranks)


def test_pp1_late_ack_does_not_replace_new_attempt(tmp_path):
    r = recorder(tmp_path, capacity=32)
    handle = NS(rid="reuse", attempt_id=0)
    first = NS(handle=handle, id=1, is_pp_broadcast=False)
    retry = NS(handle=handle, id=2, is_pp_broadcast=False)
    r.operation("prefetch_submit", first, 0, 1024)
    r.operation("prefetch_submit", retry, 0, 2048)

    def run_query():
        r.operation("query_start", retry, 2048, 0)
        r.operation("exists_start", retry)
        r.operation("exists_end", retry, 4)
        r.operation("query_queued", retry, 2048)
        r.operation("ack_ready", first)

    t = threading.Thread(target=run_query)
    t.start()
    t.join()
    r.record("skip", handle, reason="prefetch_pending")
    r.operation("hit_consumed", retry, 2048)
    r.operation("host_grant", retry, 2048)
    r.operation("staged", retry, 0, 2048, 2048)
    r.operation("load_begin", retry, 2048)
    r.operation("load_defer", retry, 2048, reason="full")
    r.operation("load_begin", retry, 2048)
    meta, rows = converter.read_ring(r.path)
    r.buf.close()
    assert meta["errors"] == 0
    assert next(e for e in rows if e["name"] == "query_start")["role"] == "query"
    events = list(converter.chrome_events(meta, rows, 1))
    skip = next(e for e in events if e["name"] == "skip: prefetch_pending")
    assert skip["args"]["last_local_event"] == "query_queued"
    assert skip["args"]["last_op"] == 2
    durations = [e["name"] for e in events if e["ph"] == "X"]
    assert durations == [
        "submit to query",
        "backend exists",
        "hit waiting for scheduler",
        "hit to host grant",
        "staged to first load attempt",
    ]


def test_wire_field_counts_match_call_sites():
    files = [
        "observability/cache_schedule_trace.py",
        "managers/scheduler.py",
        "managers/scheduler_components/request_receiver.py",
        "managers/cache_controller.py",
        "managers/schedule_policy.py",
        "disaggregation/prefill.py",
        "model_executor/model_runner.py",
        "mem_cache/unified_radix_cache.py",
        "mem_cache/buffer_mode/pipeline.py",
        "mem_cache/hybrid_cache/hybrid_cache_controller.py",
    ]
    seen = set()
    for file in files:
        for call in ast.walk(ast.parse((SRT / file).read_text())):
            if (
                not isinstance(call, ast.Call)
                or not isinstance(call.func, ast.Attribute)
                or not call.args
            ):
                continue
            if call.func.attr not in ("record", "operation") or not isinstance(
                call.args[0], ast.Constant
            ):
                continue
            if ast.unparse(call.func.value) not in (
                "self",
                "trace",
                "cst.leader",
                "cst.active",
            ):
                continue
            event = call.args[0].value
            assert len(event) <= 32
            assert len(cst.FIELDS[event].split()) == max(0, len(call.args) - 2), (
                file,
                call.lineno,
            )
            seen.add(event)
    assert seen == set(cst.FIELDS)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
