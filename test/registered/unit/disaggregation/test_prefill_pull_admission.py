"""Pull admission invariants, independent of GPU execution and network policy.

A dedicated fixture is used because this ledger needs deterministic time and
allocator snapshots, unlike the transfer/queue fixtures in this directory.
"""

import asyncio
import tempfile
import time
import unittest
from array import array
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.pd_disaggregation_hook import validate_prefill_pull
from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.managers.io_struct import (
    GenerateReqInput,
    PrefillPullBudgetReq,
    PrefillPullBudgetReqOutput,
    TokenizedGenerateReqInput,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.scheduler_components.prefill_work_admission import (
    PULL_WARMUP_HEADER,
    PrefillCapacity,
    PrefillHeadroom,
    PrefillPullBudgetClient,
    PrefillWorkAdmission,
    SchedulerPrefillWorkAdmission,
    _state_slot_accounting,
    pending_prefill_tokens,
    prepare_prefill_pull_request,
    pull_warmup_headers,
)
from sglang.srt.mem_cache.kv.state_storage import StateStorage
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


def _request(
    *, allocated=0, row=None, metadata=-1, finished=False, sender=None, seqlen=0
):
    return SimpleNamespace(
        kv=SimpleNamespace(kv_allocated_len=allocated, req_pool_idx=row),
        metadata_buffer_index=metadata,
        disagg_kv_sender=sender,
        finished=lambda: finished,
        seqlen=seqlen,
        output_ids=[],
        num_matched_prefix_tokens=0,
        storage_prefetch_last_match_len=None,
        cache_request_handle=None,
    )


def _stats(tokens):
    return SimpleNamespace(
        full_available_size=tokens,
        full_evictable_size=0,
        is_hybrid_swa=False,
        is_hybrid_ssm=False,
        is_hisparse=False,
    )


def _tp_admission_worker(rank, rendezvous, output):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        stats = _stats(80 if rank == 0 else 40)
        adapter = SchedulerPrefillWorkAdmission(
            max_tokens=64,
            max_requests=4,
            safety_margin_tokens=0,
            pool_stats=SimpleNamespace(
                get_pool_stats=lambda: stats,
                storage=SimpleNamespace(
                    usage=lambda: [SimpleNamespace(metrics="full")]
                ),
            ),
            req_pool=SimpleNamespace(available_size=lambda: 4),
            metadata_allocator=SimpleNamespace(available_size=lambda: 4),
            page_size=4,
            cpu_group=dist.group.WORLD,
            group_rank=0,
            group_size=2,
        )
        first = adapter.handle_control(
            PrefillPullBudgetReq(action="reserve", reservation_id="one"), paused=False
        )
        adapter.handle_control(
            PrefillPullBudgetReq(
                action="bind",
                reservation_id="one",
                assignment_id="a",
                request_id="rid",
                tokens=8,
            ),
            paused=False,
        )
        adapter.ledger.consume(
            reservation_id="one",
            assignment_id="a",
            request_id="rid",
            tokens=8,
            now=adapter._now(),
        )
        allocated = 8 if rank == 0 else 4
        adapter.ledger.attach_request(
            "one", _request(allocated=allocated, row=0, metadata=0)
        )
        stats.full_available_size -= allocated
        second = adapter.handle_control(
            PrefillPullBudgetReq(action="reserve", reservation_id="two"), paused=False
        )
        peek = adapter.handle_control(
            PrefillPullBudgetReq(action="peek", reservation_id="p"), paused=False
        )
        adapter.handle_control(
            PrefillPullBudgetReq(action="release", reservation_id="two"), paused=False
        )
        rejected = adapter.handle_control(
            PrefillPullBudgetReq(
                action="reserve_and_bind",
                reservation_id="atomic",
                assignment_id="atomic-a",
                request_id="atomic-rid",
                tokens=20,
            ),
            paused=False,
        )
        admitted = adapter.handle_control(
            PrefillPullBudgetReq(
                action="reserve_and_bind",
                reservation_id="atomic",
                assignment_id="atomic-a",
                request_id="atomic-rid",
                tokens=16,
            ),
            paused=False,
        )
        output.put(
            (
                rank,
                first.data["max_tokens"],
                second.data["max_tokens"],
                peek.data["max_tokens"],
                rejected.success,
                admitted.success,
            )
        )
    finally:
        dist.destroy_process_group()


class TestPrefillPullAdmission(CustomTestCase):
    def setUp(self):
        self.ledger = PrefillWorkAdmission(
            max_tokens=64, max_requests=2, page_size=4, reservation_ttl=10
        )
        self.capacity = PrefillCapacity(tokens=128, requests=2, metadata=2)

    def test_intake_rejection_and_failure_preserve_execution_ownership(self):
        """Only admitted intake runs; a started sender outlives intake failure."""
        adapter = SchedulerPrefillWorkAdmission(
            max_tokens=64,
            max_requests=2,
            safety_margin_tokens=0,
            pool_stats=SimpleNamespace(
                get_pool_stats=lambda: _stats(128),
                storage=SimpleNamespace(
                    usage=lambda: [SimpleNamespace(metrics="full")]
                ),
            ),
            req_pool=SimpleNamespace(available_size=lambda: 2),
            metadata_allocator=SimpleNamespace(available_size=lambda: 2),
            page_size=4,
            cpu_group=None,
            group_rank=0,
            group_size=1,
        )
        req = TokenizedGenerateReqInput(
            rid="rid",
            input_text=None,
            input_ids=array("q", [1, 2]),
            input_embeds=None,
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=1),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            prefill_pull_reservation_id="r",
            prefill_pull_assignment_id="a",
        )
        outputs = []
        processed = []
        adapter.handle_generate_request(
            req,
            process_request=lambda: processed.append(req),
            send_control_output=lambda response, original: outputs.append(response),
        )
        self.assertEqual(processed, [])
        self.assertEqual(outputs[0].rid, "rid")
        self.assertEqual(outputs[0].finished_reason["status_code"], 403)

        for sender_started in (False, True):
            with self.subTest(sender_started=sender_started):
                req.prefill_pull_reservation_id = f"r-{sender_started}"
                reservation_id = req.prefill_pull_reservation_id
                now = time.monotonic()
                adapter.ledger.control(
                    action="reserve",
                    reservation_id=reservation_id,
                    now=now,
                    capacity=self.capacity,
                )
                adapter.ledger.control(
                    action="bind",
                    reservation_id=reservation_id,
                    assignment_id="a",
                    request_id="rid",
                    tokens=2,
                    now=now,
                    capacity=self.capacity,
                )
                executing = _request(sender=object())

                def fail_intake():
                    if sender_started:
                        adapter.ledger.attach_request(reservation_id, executing)
                    raise RuntimeError("intake failed")

                with self.assertRaisesRegex(RuntimeError, "intake failed"):
                    adapter.handle_generate_request(
                        req,
                        process_request=fail_intake,
                        send_control_output=lambda response, original: self.fail(
                            "admitted intake unexpectedly aborted"
                        ),
                    )
                state = adapter.ledger.control(
                    action="query", reservation_id=reservation_id, now=now
                )["data"]["state"]
                self.assertEqual(state, "consumed" if sender_started else "retired")
                if sender_started:
                    adapter.ledger.retire(executing)

    def reserve(self, reservation_id="r", now=0, capacity=None):
        return self.ledger.control(
            action="reserve",
            reservation_id=reservation_id,
            now=now,
            capacity=capacity or self.capacity,
        )

    def bind(self, tokens=16, now=1, capacity=None):
        return self.ledger.control(
            action="bind",
            reservation_id="r",
            now=now,
            assignment_id="a",
            request_id="rid",
            tokens=tokens,
            capacity=capacity or self.capacity,
        )

    def consume(self, tokens=16, now=2, **changes):
        args = dict(
            reservation_id="r",
            assignment_id="a",
            request_id="rid",
            tokens=tokens,
            now=now,
        )
        args.update(changes)
        return self.ledger.consume(**args)

    def test_atomic_bind_failure_keeps_capacity_and_retry_is_idempotent(self):
        params = dict(
            action="reserve_and_bind",
            reservation_id="r",
            assignment_id="a",
            request_id="rid",
            tokens=16,
            now=1,
            capacity=self.capacity,
        )
        for changes in (
            {"tokens": 0},
            {"tokens": 128},
            {"assignment_id": None},
            {"request_id": None},
            {"capacity": PrefillCapacity(tokens=128, requests=0, metadata=2)},
            {"capacity": PrefillCapacity(tokens=128, requests=2, metadata=0)},
        ):
            with self.subTest(changes=changes):
                self.assertFalse(self.ledger.control(**(params | changes))["success"])
                self.assertEqual(self.ledger.reservations, {})
        self.assertTrue(self.ledger.control(**params)["success"])
        before = self.ledger.headroom(self.capacity, now=1)
        self.assertTrue(self.ledger.control(**params)["success"])
        self.assertEqual(self.ledger.headroom(self.capacity, now=1), before)
        for changes in (
            {"assignment_id": "other"},
            {"request_id": "other"},
            {"tokens": 8},
        ):
            self.assertFalse(self.ledger.control(**(params | changes))["success"])
        self.assertEqual(self.ledger.headroom(self.capacity, now=1), before)
        self.assertIsNone(self.consume(now=100))
        self.assertFalse(self.ledger.control(**params)["success"])
        self.assertFalse(
            self.ledger.control(action="release", reservation_id="r", now=100)[
                "success"
            ]
        )

    def test_atomic_bind_revocation_and_work_watermark(self):
        params = dict(
            action="reserve_and_bind",
            reservation_id="r",
            assignment_id="a",
            request_id="rid",
            tokens=65,
            now=1,
            capacity=self.capacity,
        )
        # A fitting prompt may cross the soft work watermark, but blocks the next claim.
        self.assertTrue(self.ledger.control(**params)["success"])
        self.assertFalse(
            self.ledger.control(**(params | {"reservation_id": "next", "tokens": 1}))[
                "success"
            ]
        )
        self.assertNotIn("next", self.ledger.reservations)
        self.ledger.control(action="release", reservation_id="r", now=2)
        self.assertFalse(self.ledger.control(**params)["success"])
        self.assertIsNotNone(self.consume(tokens=65))
        self.assertTrue(
            self.ledger.control(**(params | {"reservation_id": "next", "tokens": 1}))[
                "success"
            ]
        )

    def test_busy_worker_rejects_oversized_bind_while_idle_worker_accepts_one(self):
        """With 1 token of compute headroom left and ample KV, a busy worker
        must reject an oversized request at atomic bind; an idle worker may
        accept one oversized prompt within KV."""
        ledger = PrefillWorkAdmission(max_tokens=64, max_requests=4, page_size=4)
        capacity = PrefillCapacity(tokens=1024, requests=4, metadata=4)

        # Idle peek advertises full work budget and allows an oversized prompt.
        idle_peek = ledger.control(
            action="peek", reservation_id="p0", now=0, capacity=capacity
        )
        self.assertTrue(idle_peek["success"])
        self.assertEqual(idle_peek["data"]["max_work_tokens"], 64)
        self.assertTrue(idle_peek["data"]["allow_oversized_work"])

        # Admit 63 tokens so only 1 token of compute headroom remains.
        self.assertTrue(
            ledger.control(
                action="reserve_and_bind",
                reservation_id="r1",
                assignment_id="a1",
                request_id="rid1",
                tokens=63,
                now=0,
                capacity=capacity,
            )["success"]
        )
        busy_peek = ledger.control(
            action="peek", reservation_id="p1", now=0, capacity=capacity
        )
        self.assertTrue(busy_peek["success"])
        self.assertEqual(busy_peek["data"]["max_work_tokens"], 1)
        self.assertFalse(busy_peek["data"]["allow_oversized_work"])

        # Oversized prompt (100 > 1) is rejected while busy, even though KV fits.
        oversized = ledger.control(
            action="reserve_and_bind",
            reservation_id="r2",
            assignment_id="a2",
            request_id="rid2",
            tokens=100,
            now=0,
            capacity=capacity,
        )
        self.assertFalse(oversized["success"])
        self.assertEqual(oversized["error"], "no_capacity")
        self.assertNotIn("r2", ledger.reservations)

        # A fitting 1-token prompt still succeeds.
        self.assertTrue(
            ledger.control(
                action="reserve_and_bind",
                reservation_id="r3",
                assignment_id="a3",
                request_id="rid3",
                tokens=1,
                now=0,
                capacity=capacity,
            )["success"]
        )

        # Once both clear, an idle worker accepts the 100-token oversized prompt.
        ledger.control(action="release", reservation_id="r1", now=1)
        ledger.control(action="release", reservation_id="r3", now=1)
        self.assertTrue(
            ledger.control(
                action="reserve_and_bind",
                reservation_id="r4",
                assignment_id="a4",
                request_id="rid4",
                tokens=100,
                now=1,
                capacity=capacity,
            )["success"]
        )

    def test_capacity_ready_notification_fires_on_threshold_crossings_and_coalesces(
        self,
    ):
        """Scheduler wake-up fires when local capacity transitions from full to
        claimable or from busy to idle-for-oversized, without spamming steady state."""
        pending = {}
        scans = []

        def pending_tokens(req):
            scans.append(id(req))
            return pending.get(id(req))

        stats = SimpleNamespace(
            is_hybrid_swa=False,
            is_hisparse=False,
            is_hybrid_ssm=False,
            full_available_size=1024,
            full_evictable_size=0,
            mamba_available_size=0,
            mamba_evictable_size=0,
        )
        pool_stats = SimpleNamespace(
            get_pool_stats=lambda: stats,
            storage=SimpleNamespace(usage=lambda: [SimpleNamespace(metrics="full")]),
        )
        adapter = SchedulerPrefillWorkAdmission(
            max_tokens=64,
            max_requests=4,
            safety_margin_tokens=0,
            pool_stats=pool_stats,
            req_pool=SimpleNamespace(available_size=lambda: 4),
            metadata_allocator=SimpleNamespace(available_size=lambda: 4),
            page_size=4,
            cpu_group=None,
            group_rank=0,
            group_size=1,
        )
        adapter.ledger.pending_work_tokens = pending_tokens
        notifications = []
        # Initial transition: (False, False) -> (True, True) fires once.
        self.assertTrue(
            adapter.maybe_notify_capacity_ready(
                paused=False, send_notification=notifications.append, min_interval=0.0
            )
        )
        self.assertEqual(len(notifications), 1)
        # Steady state does not re-notify.
        self.assertFalse(
            adapter.maybe_notify_capacity_ready(
                paused=False, send_notification=notifications.append, min_interval=0.0
            )
        )
        # Fill compute budget -> no notification.
        self.assertTrue(
            adapter.handle_control(
                PrefillPullBudgetReq(
                    action="reserve_and_bind",
                    reservation_id="r1",
                    assignment_id="a1",
                    request_id="rid1",
                    tokens=64,
                ),
                paused=False,
            ).success
        )
        adapter.ledger.consume(
            reservation_id="r1", assignment_id="a1", request_id="rid1", tokens=64
        )
        req = _request()
        adapter.ledger.attach_request("r1", req)
        pending[id(req)] = 64
        self.assertFalse(
            adapter.maybe_notify_capacity_ready(
                paused=False, send_notification=notifications.append, min_interval=0.0
            )
        )
        # Partial chunk completes -> crosses unclaimable -> claimable (work 0 -> 10).
        pending[id(req)] = 54
        self.assertTrue(
            adapter.maybe_notify_capacity_ready(
                paused=False, send_notification=notifications.append, min_interval=0.0
            )
        )
        self.assertEqual(len(notifications), 2)
        # Another chunk frees work while still claimable (work 10 -> 30): must notify
        # so an open long poll advertising 10 tokens refreshes immediately.
        pending[id(req)] = 34
        self.assertTrue(
            adapter.maybe_notify_capacity_ready(
                paused=False, send_notification=notifications.append, min_interval=0.0
            )
        )
        self.assertEqual(len(notifications), 3)
        # Positive KV headroom growth (e.g., another transfer retiring) while still
        # claimable must also notify.
        stats.full_available_size += 128
        self.assertTrue(
            adapter.maybe_notify_capacity_ready(
                paused=False, send_notification=notifications.append, min_interval=0.0
            )
        )
        self.assertEqual(len(notifications), 4)
        # Last chunk allocated -> pending drops to 0 -> crosses busy -> oversized_ready.
        pending[id(req)] = 0
        self.assertTrue(
            adapter.maybe_notify_capacity_ready(
                paused=False, send_notification=notifications.append, min_interval=0.0
            )
        )
        self.assertEqual(len(notifications), 5)
        # Steady state after growth does not re-notify.
        self.assertFalse(
            adapter.maybe_notify_capacity_ready(
                paused=False, send_notification=notifications.append, min_interval=0.0
            )
        )
        # Coalescing suppresses back-to-back notifications within min_interval,
        # but preserves the baseline so the next call past min_interval still fires.
        pending[id(req)] = 64
        adapter.maybe_notify_capacity_ready(
            paused=False, send_notification=notifications.append, min_interval=0.0
        )
        scans.clear()
        pending[id(req)] = 0
        self.assertFalse(
            adapter.maybe_notify_capacity_ready(
                paused=False, send_notification=notifications.append, min_interval=60.0
            )
        )
        self.assertEqual(scans, [])
        self.assertTrue(
            adapter.maybe_notify_capacity_ready(
                paused=False, send_notification=notifications.append, min_interval=0.0
            )
        )
        self.assertEqual(len(notifications), 6)

    def test_last_push_retirement_wakes_pull_before_sleep(self):
        """A final Push can retire between the last scan and a blocking idle poll."""
        from sglang.srt.managers.scheduler import Scheduler

        stats = _stats(1024 - 40)
        adapter = SchedulerPrefillWorkAdmission(
            max_tokens=64,
            max_requests=4,
            safety_margin_tokens=0,
            pool_stats=SimpleNamespace(
                get_pool_stats=lambda: stats,
                storage=SimpleNamespace(
                    usage=lambda: [SimpleNamespace(metrics="full")]
                ),
            ),
            req_pool=SimpleNamespace(available_size=lambda: 4),
            metadata_allocator=SimpleNamespace(available_size=lambda: 4),
            page_size=4,
            cpu_group=None,
            group_rank=0,
            group_size=1,
            allow_push=True,
        )
        req = _request(allocated=40, row=0, metadata=0, seqlen=40)
        grant = adapter.ledger.admit_internal("push", 40, kind="push")
        adapter.ledger.attach_request(grant, req)
        peek = PrefillPullBudgetReq(action="peek", reservation_id="p")
        initial = adapter.handle_control(peek, paused=False).data["max_tokens"]
        events = []
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.prefill_work_admission = adapter
        scheduler._engine_paused = False
        scheduler.ipc_channels = SimpleNamespace(
            send_to_tokenizer=SimpleNamespace(
                send_output=lambda _: events.append("wake")
            )
        )
        scheduler.idle_sleeper = SimpleNamespace(
            maybe_sleep=lambda: events.append("sleep")
        )
        with patch("time.monotonic", return_value=1.0):
            scheduler._maybe_notify_prefill_pull_capacity()
            stats.full_available_size += 40
            adapter.ledger.retire(req)
            # After transfer retirement, then before on_idle in the next step.
            scheduler._maybe_notify_prefill_pull_capacity()
            scheduler._maybe_notify_prefill_pull_capacity()
            self.assertEqual(events, [])
            scheduler.maybe_sleep_on_idle()
            scheduler.maybe_sleep_on_idle()
        self.assertEqual(events, ["wake", "sleep", "sleep"])
        self.assertGreater(
            adapter.handle_control(peek, paused=False).data["max_tokens"], initial
        )

    def test_tp_min_peek_does_not_overwrite_local_notification_baseline(self):
        """With TP > 1, a peer rank may have smaller KV headroom than rank 0.
        peek must still return the TP MIN, while notification tracking stays on
        rank 0's local headroom so repeated peeks do not trigger wake-up loops."""
        stats = SimpleNamespace(
            is_hybrid_swa=False,
            is_hisparse=False,
            is_hybrid_ssm=False,
            full_available_size=1024,
            full_evictable_size=0,
            mamba_available_size=0,
            mamba_evictable_size=0,
        )
        pool_stats = SimpleNamespace(
            get_pool_stats=lambda: stats,
            storage=SimpleNamespace(usage=lambda: [SimpleNamespace(metrics="full")]),
        )
        adapter = SchedulerPrefillWorkAdmission(
            max_tokens=64,
            max_requests=4,
            safety_margin_tokens=0,
            pool_stats=pool_stats,
            req_pool=SimpleNamespace(available_size=lambda: 4),
            metadata_allocator=SimpleNamespace(available_size=lambda: 4),
            page_size=4,
            cpu_group=None,
            group_rank=0,
            group_size=1,
        )
        # Simulate another TP rank having only 100 KV tokens (while rank 0 has ~1016).
        adapter._reduce = lambda h: PrefillHeadroom(
            work_tokens=h.work_tokens,
            kv_tokens=min(h.kv_tokens, 100),
            requests=h.requests,
        )
        notifications = []
        # Repeated peek + notify checks with unchanged capacity must never notify.
        for i in range(5):
            peek = adapter.handle_control(
                PrefillPullBudgetReq(action="peek", reservation_id=f"p{i}"),
                paused=False,
            )
            self.assertTrue(peek.success)
            self.assertEqual(peek.data["max_tokens"], 100)
            self.assertFalse(
                adapter.maybe_notify_capacity_ready(
                    paused=False,
                    send_notification=notifications.append,
                    min_interval=0.0,
                )
            )
        self.assertEqual(notifications, [])
        # Actual local growth on rank 0 still fires a notification once.
        stats.full_available_size += 64
        self.assertTrue(
            adapter.maybe_notify_capacity_ready(
                paused=False,
                send_notification=notifications.append,
                min_interval=0.0,
            )
        )
        self.assertEqual(len(notifications), 1)

    def test_disagg_prefill_event_loops_invoke_capacity_ready_notifications(self):
        """Pull prefill runs event_loop_normal/overlap_disagg_prefill (not the
        NULL-mode loops); both must invoke capacity notifications after chunk
        scheduling, transfer retirement, and overlap early-continue transfer polls."""
        from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin

        def make_scheduler(*, overlap: bool):
            events = []
            scheduler = SimpleNamespace(
                gracefully_exit=False,
                _engine_paused=False,
                running_batch=SimpleNamespace(is_empty=lambda: True),
                last_batch=None,
                chunked_req=None,
                cur_batch_for_debug=None,
                enable_staging=False,
                enable_chunked_prefill_round_robin=False,
                _sched_idled=False,
                _deferred_input_requests=[],
                disagg_prefill_transfer_queue=[object()],
                tp_size=1,
                _war_barrier_enabled=False,
                ngram_embedding_manager=SimpleNamespace(
                    prepare_for_forward=lambda batch, chunked_req=None: batch
                ),
                disagg_prefill_bootstrap_queue=SimpleNamespace(
                    pop_bootstrapped=lambda: []
                ),
                increment_scheduler_iterations=lambda: None,
                ingest_requests=lambda **kwargs: False,
                reset_prefill_ready_seq_if_idle=lambda: None,
                enqueue_prefill_ready=lambda reqs: None,
                on_idle=lambda: None,
                _apply_war_barrier=lambda: None,
                launch_batch_sample_if_needed=lambda batch_result, batch: None,
                _yield_gil_if_needed=lambda: None,
                _is_continuous_input_polling_enabled=lambda: False,
                _is_transfer_wait_polling_enabled=lambda: overlap,
                _war_barrier_is_coarse=lambda: False,
                _maybe_notify_prefill_pull_capacity=lambda: events.append("notify"),
            )
            return scheduler, events

        # 1. Normal disagg prefill loop: chunk allocation + transfer retirement.
        normal, events = make_scheduler(overlap=False)
        batch_obj = SimpleNamespace(copy=lambda: None)

        def normal_next(**kwargs):
            events.append("plan")
            return SimpleNamespace(batch_to_run=batch_obj, running_batch=normal.running_batch)

        def normal_transfer():
            events.append("transfer")
            normal.gracefully_exit = True

        normal.get_next_disagg_prefill_batch_to_run = normal_next
        normal.run_batch = lambda b: events.append("run")
        normal.process_batch_result = lambda b, r: events.append("process")
        normal.process_disagg_prefill_transfer_queue = normal_transfer

        SchedulerDisaggregationPrefillMixin.event_loop_normal_disagg_prefill(normal)
        self.assertEqual(
            events, ["plan", "notify", "run", "process", "transfer", "notify"]
        )

        # 2. Overlap disagg prefill loop: early-continue transfer poll + completion.
        overlap, oevents = make_scheduler(overlap=True)
        batch1 = SimpleNamespace(copy=lambda: batch1)
        planned = {"count": 0}
        ready_calls = {"count": 0}

        def overlap_next(**kwargs):
            planned["count"] += 1
            oevents.append(f"plan{planned['count']}")
            b = batch1 if planned["count"] == 1 else None
            return SimpleNamespace(batch_to_run=b, running_batch=overlap.running_batch)

        def is_ready(result, status_buf):
            ready_calls["count"] += 1
            # First poll hits the early-continue path while polling transfers.
            return ready_calls["count"] >= 2

        def overlap_transfer():
            oevents.append("transfer")
            if ready_calls["count"] >= 2:
                overlap.gracefully_exit = True

        overlap.get_next_disagg_prefill_batch_to_run = overlap_next
        overlap.run_batch = lambda b: (oevents.append("run"), SimpleNamespace())[1]
        overlap.is_disagg_prefill_batch_result_ready = is_ready
        overlap.process_batch_result = lambda b, r: oevents.append("process")
        overlap.process_disagg_prefill_transfer_queue = overlap_transfer

        SchedulerDisaggregationPrefillMixin.event_loop_overlap_disagg_prefill(overlap)
        # Iter 1: plan1 -> notify -> run -> transfer -> notify
        # Iter 2: plan2 -> notify -> early-continue transfer -> notify
        # Iter 3: result ready -> process -> transfer -> notify (exit)
        self.assertEqual(
            oevents,
            [
                "plan1",
                "notify",
                "run",
                "transfer",
                "notify",
                "plan2",
                "notify",
                "transfer",
                "notify",
                "process",
                "transfer",
                "notify",
            ],
        )

    def test_peek_sizes_a_poll_without_holding_a_slot(self):
        """Long polls size their claim with peek; a peek that held a slot would
        let an idle router's poll block the only slot from busy routers."""
        ledger = PrefillWorkAdmission(max_tokens=64, max_requests=1, page_size=4)
        for poll in ("idle-router", "busy-router"):
            peek = ledger.control(
                action="peek", reservation_id=poll, now=0, capacity=self.capacity
            )
            # 128 free less a page of rounding reserve, P's output token and
            # two slack tokens, rounded down to a page: what both scheduler
            # admission paths (normal and ignore_eos) take.
            self.assertEqual(peek["data"]["max_tokens"], 120)
        self.assertEqual(ledger.reservations, {})
        self.assertTrue(
            ledger.control(
                action="reserve", reservation_id="r", now=0, capacity=self.capacity
            )["success"]
        )
        self.assertEqual(
            ledger.control(
                action="peek", reservation_id="p", now=0, capacity=self.capacity
            )["error"],
            "no_capacity",
        )

    def test_grants_never_exceed_what_the_scheduler_will_admit(self):
        """A grant the scheduler cannot admit is bound, committed and paired
        with D, then stays in its waiting queue with NO_TOKEN. With 4096 free
        and page 128: the normal path refused 3967 and 3968, and the
        ignore_eos path (no radix cache) refused 3841 to 3966."""
        free, page = 4096, 128
        ledger = PrefillWorkAdmission(max_tokens=8192, max_requests=4, page_size=page)
        grant = ledger.control(
            action="peek",
            reservation_id="p",
            now=0,
            capacity=PrefillCapacity(tokens=free, requests=4, metadata=4),
        )["data"]["max_tokens"]

        def normal_path(prompt):
            # PrefillAdder.add_one_req: extend + max_new + overhead < free.
            return prompt + 1 + page < free

        def ignore_eos_path(prompt):
            # PrefillAdder.add_one_req_ignore_eos: paged input + overhead fits,
            # then free - paged - max_new must exceed IGNORE_EOS_RESERVE_TOKENS.
            paged = -(-prompt // page) * page + page
            return paged <= free and free - paged - 1 > 1

        self.assertEqual(grant, 3840)
        for admits in (normal_path, ignore_eos_path):
            with self.subTest(path=admits.__name__):
                self.assertTrue(admits(grant))
        self.assertFalse(ignore_eos_path(grant + 1))

    def test_concurrent_reservations_cannot_overcommit_at_bind(self):
        """Reserving holds only a request slot, so concurrent claims see the same
        grant; the later bind re-checks the KV the earlier one already took."""
        small = PrefillCapacity(tokens=40, requests=2, metadata=2)
        self.assertEqual(self.reserve(capacity=small)["data"]["max_tokens"], 32)
        self.assertEqual(
            self.reserve("second", capacity=small)["data"]["max_tokens"], 32
        )
        self.assertFalse(self.reserve("third", capacity=small)["success"])
        self.assertTrue(self.bind(tokens=16, capacity=small)["success"])

        def bind_second(tokens):
            return self.ledger.control(
                action="bind",
                reservation_id="second",
                now=1,
                assignment_id="b",
                request_id="rid-b",
                tokens=tokens,
                capacity=small,
            )

        # 40 free, less 22 promised to the first (16 paged, a page of reserve,
        # the output token and a slack token), less the 7 any grant keeps,
        # leaves 11, which rounds down to 8.
        self.assertEqual(bind_second(12)["error"], "no_capacity")
        self.assertTrue(bind_second(8)["success"])
        self.assertEqual(self.reserve()["error"], "reservation already bound")

    def test_revocation_expiry_and_execution_ownership(self):
        """Timeout may expire an offer, never a request retaining source KV."""
        self.reserve()
        self.bind()
        self.assertIsNone(self.consume())
        req = _request(finished=True, sender=object())
        self.ledger.attach_request("r", req)
        self.ledger.finish_intake("r", failed=False)
        release = self.ledger.control(action="release", reservation_id="r", now=100)
        self.assertFalse(release["success"])
        # The executing request keeps its 22-token KV promise past the timeout.
        self.assertEqual(self.reserve("second", now=100)["data"]["max_tokens"], 96)
        self.ledger.retire(_request())
        self.assertIn("r", self.ledger.reservations)
        self.ledger.retire(req)
        state = self.ledger.control(action="query", reservation_id="r", now=100)
        self.assertEqual(state["data"]["state"], "retired")
        replay = self.ledger.control(action="release", reservation_id="r", now=100)
        self.assertEqual(replay["data"]["state"], "retired")
        self.assertIsNotNone(self.consume(now=100))
        self.assertFalse(self.reserve(now=100)["success"])

    def test_bound_offer_cannot_execute_as_another_or_steal_other_grant(self):
        self.reserve()
        self.bind()
        for changes in (
            {"assignment_id": "other"},
            {"request_id": "other"},
            {"tokens": 17},
        ):
            with self.subTest(changes=changes):
                self.assertIsNotNone(self.consume(**changes))
        self.assertIsNone(self.consume(tokens=8))
        self.assertEqual(self.ledger.reservations["r"].tokens, 8)
        self.assertIsNotNone(self.consume(tokens=8))

    def test_ttl_expires_unbound_grants_but_not_committed_ones(self):
        """A bound grant may already be committed by the router with D paired;
        expiring it during a slow intake 403'd a request nobody would retry."""
        self.reserve("idle", now=0)
        self.reserve("bound", now=0)
        self.assertTrue(
            self.ledger.control(
                action="bind",
                reservation_id="bound",
                assignment_id="x",
                request_id="x",
                tokens=1,
                now=1,
                capacity=self.capacity,
            )["success"]
        )
        # Past the 10 s TTL: the unbound grant expires, the bound one stays.
        result = self.ledger.control(action="query", reservation_id="idle", now=30)
        self.assertEqual(result["data"]["state"], "expired")
        replay = self.ledger.control(action="release", reservation_id="idle", now=30)
        self.assertEqual(replay["data"]["state"], "expired")
        self.assertIsNone(
            self.ledger.consume(
                reservation_id="bound",
                assignment_id="x",
                request_id="x",
                tokens=1,
                now=30,
            )
        )
        # The agent's release still frees a bound grant it abandons.
        self.reserve("abandoned", now=30)
        self.ledger.control(
            action="bind",
            reservation_id="abandoned",
            assignment_id="y",
            request_id="y",
            tokens=1,
            now=30,
            capacity=self.capacity,
        )
        released = self.ledger.control(
            action="release", reservation_id="abandoned", now=200
        )
        self.assertEqual(released["data"]["state"], "released")

    def test_page_memory_and_metadata_independently_limit_work(self):
        for capacity in (
            PrefillCapacity(tokens=128, requests=0, metadata=2),
            PrefillCapacity(tokens=128, requests=2, metadata=0),
            PrefillCapacity(tokens=4, requests=2, metadata=2),
        ):
            with self.subTest(capacity=capacity):
                self.assertFalse(self.reserve(capacity=capacity)["success"])
        self.assertEqual(
            self.reserve(capacity=PrefillCapacity(24, 2, 2))["data"]["max_tokens"], 16
        )
        self.bind(tokens=8)
        self.consume(tokens=8)
        req = _request(allocated=8, row=0, metadata=0)
        self.ledger.attach_request("r", req)
        # The request was promised 14 (8 paged, a page of reserve, the output
        # and slack tokens) and has 8 allocated, which the 24 free already
        # excludes: only the 6 still owed is subtracted, then the 7 a grant
        # keeps, leaving 11, which rounds down to 8.
        result = self.reserve("second", capacity=PrefillCapacity(24, 1, 1))
        self.assertEqual(result["data"]["max_tokens"], 8)

    def test_recurrent_state_slots_bound_grants_without_double_counting(self):
        """A grant needs free state slots for its working and tracking state; a
        request that already holds them is charged by the allocator, not again."""
        holds = {}
        ledger = PrefillWorkAdmission(
            max_tokens=64,
            max_requests=4,
            page_size=4,
            reservation_ttl=10,
            fresh_state_slots=3,
            state_slot_cost=2,
            pending_state_slots=lambda req: 0 if holds.get(id(req)) else 3,
        )

        def reserve(reservation_id, capacity):
            return ledger.control(
                action="reserve",
                reservation_id=reservation_id,
                now=0,
                capacity=capacity,
            )

        self.assertFalse(
            reserve("r", PrefillCapacity(128, 4, 4, state_slots=2))["success"]
        )
        # 128 free tokens, less 3 slots * 2 tokens for the grant's state, less
        # the 7 any grant keeps with page 4, rounded down to a page.
        granted = reserve("r", PrefillCapacity(128, 4, 4, state_slots=5))
        self.assertEqual(granted["data"]["max_tokens"], 112)
        ledger.control(
            action="bind",
            reservation_id="r",
            now=0,
            assignment_id="a",
            request_id="rid",
            tokens=8,
            capacity=PrefillCapacity(128, 4, 4, state_slots=5),
        )
        # The unbound promise still owns 3 of the 5 slots.
        self.assertFalse(
            reserve("second", PrefillCapacity(128, 4, 4, state_slots=5))["success"]
        )
        ledger.consume(
            reservation_id="r", assignment_id="a", request_id="rid", tokens=8, now=0
        )
        req = _request(allocated=8, row=0, metadata=0)
        ledger.attach_request("r", req)
        holds[id(req)] = True
        # The allocator already took the request's 3 slots out of the 5: only the
        # new grant's 3 slots are priced (6 tokens), beside the 6 KV still owed
        # and the 7 any grant keeps.
        second = reserve("second", PrefillCapacity(120, 3, 3, state_slots=3))
        self.assertTrue(second["success"])
        self.assertEqual(second["data"]["max_tokens"], 100)

    def test_static_state_pool_reports_free_and_evictable_slots(self):
        """A hybrid model's grants follow its state pool, not only token space."""
        stats = SimpleNamespace(
            **vars(_stats(128)),
            mamba_available_size=1,
            mamba_evictable_size=2,
        )
        stats.is_hybrid_ssm = True
        req_pool = SimpleNamespace(available_size=lambda: 4)
        adapter = SchedulerPrefillWorkAdmission(
            max_tokens=64,
            max_requests=4,
            safety_margin_tokens=0,
            pool_stats=SimpleNamespace(
                get_pool_stats=lambda: stats,
                storage=SimpleNamespace(
                    usage=lambda: [
                        SimpleNamespace(metrics="mamba"),
                        SimpleNamespace(metrics="full"),
                    ]
                ),
            ),
            req_pool=req_pool,
            metadata_allocator=SimpleNamespace(available_size=lambda: 4),
            page_size=4,
            cpu_group=None,
            group_rank=0,
            group_size=1,
            token_to_kv_pool_allocator=SimpleNamespace(
                state=SimpleNamespace(
                    pending_request_slots=lambda table, req: (
                        3 if table is req_pool and not req.kv.holds_mamba else 0
                    )
                ),
                # A static state pool does not share bytes with token pages.
                create_prefill_budget=lambda tree_cache: SimpleNamespace(
                    state_slot_cost=0
                ),
            ),
        )

        def reserve(reservation_id):
            return adapter.handle_control(
                PrefillPullBudgetReq(action="reserve", reservation_id=reservation_id),
                paused=False,
            )

        # One free and two evictable slots fit exactly one fresh request.
        self.assertTrue(reserve("first").success)
        self.assertEqual(reserve("second").error, "no_capacity")

    def test_hicache_state_grants_cover_restore_until_first_allocation(self):
        """A host checkpoint needs a slot besides request working/tracking
        state. Intake cannot drop that promise before matching, and continuing
        chunks must not charge the restored checkpoint a second time."""
        for host_cache, tracking_slots, state_cost in product(
            (None, "hicache", "lmcache"), (0, 2), (0, 4)
        ):
            with self.subTest(
                host_cache=host_cache,
                tracking_slots=tracking_slots,
                state_cost=state_cost,
            ):
                table = SimpleNamespace(
                    enable_mamba_extra_buffer=tracking_slots > 0,
                    mamba_initial_tracking_slots=tracking_slots,
                )
                allocator = SimpleNamespace(
                    state=StateStorage.empty("mamba"),
                    create_prefill_budget=lambda cache, cost=state_cost: (
                        SimpleNamespace(state_slot_cost=cost)
                    ),
                )
                ledger = PrefillWorkAdmission(
                    max_tokens=64,
                    max_requests=4,
                    page_size=4,
                    **_state_slot_accounting(
                        allocator=allocator,
                        req_pool=table,
                        tree_cache=SimpleNamespace(
                            cache_controller=(
                                object() if host_cache == "hicache" else None
                            ),
                            lmcache_connector=(
                                object() if host_cache == "lmcache" else None
                            ),
                        ),
                    ),
                )
                # Load-back materializes both the cache checkpoint and the
                # request's working state, plus initial tracking buffers.
                slots = 1 + tracking_slots + int(host_cache is not None)

                def control(
                    action, available, reservation_id="r", *, ledger=ledger, **kwargs
                ):
                    return ledger.control(
                        action=action,
                        reservation_id=reservation_id,
                        now=0,
                        capacity=PrefillCapacity(256, 4, 4, state_slots=available),
                        **kwargs,
                    )

                self.assertFalse(control("reserve", slots - 1)["success"])
                granted = control("reserve", slots)
                self.assertTrue(granted["success"])
                # Shared pools must cover the checkpoint in token space too:
                # 256 minus state, page/output slack, rounded down to page 4.
                self.assertEqual(
                    granted["data"]["max_tokens"], 248 - slots * state_cost
                )
                bound = {"assignment_id": "a", "request_id": "rid", "tokens": 8}
                self.assertFalse(control("bind", slots - 1, **bound)["success"])
                self.assertTrue(control("bind", slots, **bound)["success"])
                self.assertFalse(control("reserve", 2 * slots - 1, "next")["success"])
                self.assertIsNone(ledger.consume(reservation_id="r", **bound))
                req = _request(seqlen=8)
                req.kv.holds_mamba = False
                req.kv.mamba_ping_pong_track_buffer = None
                req.mamba_host_hit_length = 0  # Not matched yet at intake.
                ledger.attach_request("r", req)
                self.assertFalse(control("reserve", 2 * slots - 1, "next")["success"])

                # The allocator snapshot now excludes the restored checkpoint
                # and request slots. Host-hit metadata survives across chunks.
                req.mamba_host_hit_length = int(host_cache is not None)
                req.kv.holds_mamba = True
                req.kv.mamba_ping_pong_track_buffer = object()
                req.kv.kv_allocated_len = 4
                self.assertTrue(control("reserve", slots, "next")["success"])

    def test_peek_uses_shared_clock_without_an_extra_collective(self):
        """Different host uptimes must not expire grants early or prevent an
        abandoned grant's slot from becoming claimable after its TTL."""
        from unittest import mock

        from sglang.srt.managers.scheduler_components import (
            prefill_work_admission as module,
        )

        for local_start in (100.0, 20000.0):
            with self.subTest(local_start=local_start):
                adapter = SchedulerPrefillWorkAdmission(
                    max_tokens=64,
                    max_requests=1,
                    safety_margin_tokens=0,
                    pool_stats=SimpleNamespace(
                        get_pool_stats=lambda: _stats(128),
                        storage=SimpleNamespace(
                            usage=lambda: [SimpleNamespace(metrics="full")]
                        ),
                    ),
                    req_pool=SimpleNamespace(available_size=lambda: 2),
                    metadata_allocator=SimpleNamespace(available_size=lambda: 2),
                    page_size=4,
                    cpu_group=None,
                    group_rank=0,
                    group_size=2,
                )
                clock = SimpleNamespace(local=local_start, shared=10000.0)

                def broadcast(values, **kwargs):
                    values[0] = clock.shared
                    clock.local += 0.25

                reductions = []
                with (
                    mock.patch.object(
                        module.time, "monotonic", side_effect=lambda: clock.local
                    ),
                    mock.patch(
                        "torch.distributed.broadcast_object_list", side_effect=broadcast
                    ),
                    mock.patch(
                        "torch.distributed.all_reduce",
                        side_effect=lambda tensor, **kwargs: reductions.append(tensor),
                    ),
                    mock.patch.object(module, "_global_rank", return_value=0),
                ):
                    reserve = adapter.handle_control(
                        PrefillPullBudgetReq(action="reserve", reservation_id="old"),
                        paused=False,
                    )
                    self.assertTrue(reserve.success)
                    reductions.clear()
                    with (
                        mock.patch(
                            "torch.distributed.broadcast_object_list",
                            side_effect=AssertionError(
                                "peek must not broadcast the clock"
                            ),
                        ),
                        self.assertLogs(module.logger, level="INFO") as logs,
                    ):
                        for elapsed, available in (
                            (0, False),
                            (119, False),
                            (121, True),
                        ):
                            clock.local = local_start + 0.25 + elapsed
                            peek = adapter.handle_control(
                                PrefillPullBudgetReq(action="peek", reservation_id="p"),
                                paused=False,
                            )
                            self.assertEqual(peek.success, available)
                    self.assertEqual(len(reductions), 3)
                    self.assertIn("Prefill pull ledger", logs.output[0])
                    # Peek only advertises capacity. A subsequent authoritative
                    # control call expires the old grant consistently on all ranks.
                    self.assertIn("old", adapter.ledger.reservations)
                    clock.shared += 121
                    reserve = adapter.handle_control(
                        PrefillPullBudgetReq(action="reserve", reservation_id="new"),
                        paused=False,
                    )
                    self.assertTrue(reserve.success)
                    self.assertNotIn("old", adapter.ledger.reservations)
                    self.assertIn("new", adapter.ledger.reservations)

    def test_intake_runs_no_group_collective(self):
        """Every generate request reaches intake; a per-request clock broadcast
        across a multi-node TP group sat on the scheduler's hot path."""
        adapter = SchedulerPrefillWorkAdmission(
            max_tokens=64,
            max_requests=2,
            safety_margin_tokens=0,
            pool_stats=SimpleNamespace(
                get_pool_stats=lambda: _stats(128),
                storage=SimpleNamespace(
                    usage=lambda: [SimpleNamespace(metrics="full")]
                ),
            ),
            req_pool=SimpleNamespace(available_size=lambda: 2),
            metadata_allocator=SimpleNamespace(available_size=lambda: 2),
            page_size=4,
            # No process group exists: any collective in intake would raise.
            cpu_group=None,
            group_rank=0,
            group_size=2,
        )
        adapter.ledger.control(
            action="reserve", reservation_id="r", now=0, capacity=self.capacity
        )
        adapter.ledger.control(
            action="bind",
            reservation_id="r",
            now=0,
            assignment_id="a",
            request_id="rid",
            tokens=2,
            capacity=self.capacity,
        )
        req = TokenizedGenerateReqInput(
            rid="rid",
            input_text=None,
            input_ids=array("q", [1, 2]),
            input_embeds=None,
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=1),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            prefill_pull_reservation_id="r",
            prefill_pull_assignment_id="a",
        )
        self.assertIsNone(adapter.authorize(req))
        self.assertTrue(adapter.ledger.reservations["r"].consumed)

    def test_failed_intake_retires_without_releasing_a_started_sender(self):
        self.reserve()
        self.bind()
        self.consume()
        req = _request(finished=True)
        self.ledger.attach_request("r", req)
        self.ledger.finish_intake("r", failed=False)
        self.assertEqual(self.reserve("next")["data"]["max_tokens"], 120)

    def test_internal_probe_occupancy_blocks_new_promises_until_retired(self):
        reservation_id = self.ledger.admit_internal("health-probe", 64)
        req = _request(sender=object())
        self.ledger.attach_request(reservation_id, req)
        self.assertFalse(self.reserve()["success"])
        self.ledger.retire(req)
        self.assertEqual(self.reserve()["data"]["max_tokens"], 120)

    def test_push_dispatch_shares_the_budget_only_when_allowed(self):
        """In a push/pull rollout a push dispatch must be admitted and charged,
        so pull grants shrink; without the opt-in it stays rejected."""
        for allow_push in (False, True):
            with self.subTest(allow_push=allow_push):
                adapter = SchedulerPrefillWorkAdmission(
                    max_tokens=64,
                    max_requests=4,
                    safety_margin_tokens=0,
                    pool_stats=SimpleNamespace(
                        get_pool_stats=lambda: _stats(1024),
                        storage=SimpleNamespace(
                            usage=lambda: [SimpleNamespace(metrics="full")]
                        ),
                    ),
                    req_pool=SimpleNamespace(available_size=lambda: 4),
                    metadata_allocator=SimpleNamespace(available_size=lambda: 4),
                    page_size=4,
                    cpu_group=None,
                    group_rank=0,
                    group_size=1,
                    allow_push=allow_push,
                )
                req = TokenizedGenerateReqInput(
                    rid="push-rid",
                    input_text=None,
                    input_ids=array("q", range(64)),
                    input_embeds=None,
                    mm_inputs=None,
                    token_type_ids=None,
                    sampling_params=SamplingParams(max_new_tokens=1),
                    return_logprob=False,
                    logprob_start_len=-1,
                    top_logprobs_num=0,
                    token_ids_logprob=None,
                    stream=False,
                )
                error = adapter.authorize(req)
                if not allow_push:
                    self.assertIsNotNone(error)
                    continue
                self.assertIsNone(error)
                adapter.ledger.attach_request(
                    req.prefill_pull_reservation_id, _request(seqlen=64)
                )
                # The push request took the whole 64-token compute budget.
                grant = adapter.handle_control(
                    PrefillPullBudgetReq(action="reserve", reservation_id="r"),
                    paused=False,
                )
                self.assertEqual(grant.error, "no_capacity")

    def test_push_requests_with_reused_rids_or_empty_pull_ids_are_both_charged(self):
        """Keyed by rid, a second push with the same rid replaced the first's
        charge; and an empty pull id passed the tokenizer as push but reached
        consume in the scheduler and was refused with 403."""
        adapter = SchedulerPrefillWorkAdmission(
            max_tokens=1024,
            max_requests=4,
            safety_margin_tokens=0,
            pool_stats=SimpleNamespace(
                get_pool_stats=lambda: _stats(4096),
                storage=SimpleNamespace(
                    usage=lambda: [SimpleNamespace(metrics="full")]
                ),
            ),
            req_pool=SimpleNamespace(available_size=lambda: 4),
            metadata_allocator=SimpleNamespace(available_size=lambda: 4),
            page_size=4,
            cpu_group=None,
            group_rank=0,
            group_size=1,
            allow_push=True,
        )

        def push(reservation_id=None):
            return TokenizedGenerateReqInput(
                rid="same-rid",
                input_text=None,
                input_ids=array("q", range(100)),
                input_embeds=None,
                mm_inputs=None,
                token_type_ids=None,
                sampling_params=SamplingParams(max_new_tokens=1),
                return_logprob=False,
                logprob_start_len=-1,
                top_logprobs_num=0,
                token_ids_logprob=None,
                stream=False,
                prefill_pull_reservation_id=reservation_id,
            )

        first, second = push(), push(reservation_id="")
        self.assertIsNone(adapter.authorize(first))
        self.assertIsNone(adapter.authorize(second))
        self.assertNotEqual(
            first.prefill_pull_reservation_id, second.prefill_pull_reservation_id
        )
        headroom = adapter.ledger.headroom(
            PrefillCapacity(tokens=4096, requests=4, metadata=4), now=0
        )
        self.assertEqual(headroom.work_tokens, 1024 - 200)

    def test_push_charge_follows_the_prompt_expanded_after_intake(self):
        """Input embeds, multimodal pads and session context reach their final
        length only in the scheduler; a push request charged by its intake
        input_ids (0 here) let pull keep claiming large requests beside it."""
        ledger = PrefillWorkAdmission(max_tokens=64, max_requests=4, page_size=4)
        capacity = PrefillCapacity(tokens=1024, requests=4, metadata=4)
        reservation_id = ledger.admit_internal("push-rid", 0, kind="push")
        req = _request(seqlen=1000)
        ledger.attach_request(reservation_id, req)
        peek = ledger.control(
            action="peek", reservation_id="p", now=0, capacity=capacity
        )
        self.assertEqual(peek["error"], "no_capacity")
        # KV follows the expanded prompt as well: 1024 free less 1006 promised
        # less the 7 any grant keeps, rounded down to a page.
        self.assertEqual(ledger.headroom(capacity, now=0).kv_tokens, 8)

    def test_work_budget_charges_uncached_tokens_until_the_last_chunk(self):
        """A cache-hit prompt charges only what it still has to prefill, so a
        prompt longer than max_tokens is admissible; once its last chunk is
        scheduled it stops charging compute, while its KV stays promised."""
        pending = {}
        ledger = PrefillWorkAdmission(
            max_tokens=64,
            max_requests=4,
            page_size=4,
            reservation_ttl=10,
            pending_work_tokens=lambda req: pending.get(id(req)),
        )
        capacity = PrefillCapacity(tokens=1024, requests=4, metadata=4)

        def reserve(reservation_id):
            return ledger.control(
                action="reserve",
                reservation_id=reservation_id,
                now=0,
                capacity=capacity,
            )

        reserve("a")
        bound = ledger.control(
            action="bind",
            reservation_id="a",
            now=0,
            assignment_id="a",
            request_id="rid",
            tokens=100,
            capacity=capacity,
        )
        self.assertTrue(bound["success"])
        # Bound but not yet in the scheduler: no hit is known, the whole prompt counts.
        self.assertEqual(reserve("b")["error"], "no_capacity")
        ledger.consume(
            reservation_id="a", assignment_id="a", request_id="rid", tokens=100
        )
        req = _request()
        ledger.attach_request("a", req)
        pending[id(req)] = 10
        self.assertTrue(reserve("b")["success"])
        ledger.control(action="release", reservation_id="b", now=0)
        pending[id(req)] = 64
        self.assertEqual(reserve("c")["error"], "no_capacity")
        pending[id(req)] = 0
        # 1024 free, less 106 still promised to the request, less 7, rounded.
        self.assertEqual(reserve("c")["data"]["max_tokens"], 908)

    def test_pending_prefill_tokens_discounts_cache_then_follows_allocation(self):
        req = SimpleNamespace(
            seqlen=100,
            output_ids=[],
            kv=SimpleNamespace(kv_allocated_len=0),
            num_matched_prefix_tokens=0,
            storage_prefetch_last_match_len=30,
        )
        for hit_end, expected in ((None, 70), (80, 20), (20, 70)):
            with self.subTest(hit_end=hit_end):
                # The L3 end is an absolute prefix length: max-ed, never added.
                self.assertEqual(
                    pending_prefill_tokens(req, storage_hit_end=lambda r: hit_end),
                    expected,
                )
        # A plain device/host prefix hit, with no L3 involved, discounts too:
        # charging all 100 tokens raised no_capacity early.
        req.storage_prefetch_last_match_len = None
        req.num_matched_prefix_tokens = 90
        self.assertEqual(
            pending_prefill_tokens(req, storage_hit_end=lambda r: None), 10
        )
        for allocated, expected in ((90, 10), (100, 0)):
            with self.subTest(allocated=allocated):
                req.kv.kv_allocated_len = allocated
                self.assertEqual(
                    pending_prefill_tokens(req, storage_hit_end=lambda r: 80), expected
                )
        # The first output token grows seqlen past the allocated prompt; it was
        # charged as one token of prefill work until the request retired.
        req.seqlen, req.output_ids = 101, [7]
        self.assertEqual(pending_prefill_tokens(req, storage_hit_end=lambda r: 80), 0)

    def test_tp_grant_uses_weakest_rank_after_outstanding_promises(self):
        """Consensus includes rank-local debt, not just raw allocator free space."""
        context = mp.get_context("spawn")
        output = context.Queue()
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = f"file://{directory}/gloo"
            processes = [
                context.Process(
                    target=_tp_admission_worker, args=(rank, rendezvous, output)
                )
                for rank in range(2)
            ]
            for process in processes:
                process.start()
            try:
                results = [output.get(timeout=40) for _ in processes]
                for process in processes:
                    process.join(timeout=10)
                    self.assertEqual(process.exitcode, 0)
                self.assertEqual(
                    sorted(results),
                    [(0, 32, 16, 16, False, True), (1, 32, 16, 16, False, True)],
                )
            finally:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                        process.join(timeout=10)
                output.close()
                output.join_thread()


class TestPrefillPullControlAndInputs(CustomTestCase):
    def test_cancelled_control_cannot_capture_next_reply(self):
        async def scenario():
            sent = []
            client = PrefillPullBudgetClient(sent.append)
            first = asyncio.create_task(
                client.call(action="reserve", reservation_id="first")
            )
            await asyncio.sleep(0)
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            second = asyncio.create_task(
                client.call(action="reserve", reservation_id="second")
            )
            await asyncio.sleep(0)
            client.handle_recv(
                PrefillPullBudgetReqOutput(
                    rid=sent[0].rid, success=True, data={"max_tokens": 999}
                )
            )
            self.assertFalse(second.done())
            client.handle_recv(
                PrefillPullBudgetReqOutput(
                    rid=sent[1].rid, success=True, data={"max_tokens": 4}
                )
            )
            self.assertEqual((await second)["data"]["max_tokens"], 4)
            self.assertEqual(client.pending, {})

        asyncio.run(scenario())

    def test_ipc_roundtrip_preserves_authorization_and_reply_correlation(self):
        req = TokenizedGenerateReqInput(
            rid="rid",
            input_text=None,
            input_ids=array("q", [1, 2]),
            input_embeds=None,
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=1),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            prefill_pull_reservation_id="r",
            prefill_pull_assignment_id="a",
        )
        decoded = msgpack_decode(msgpack_encode(req))
        self.assertEqual(
            (decoded.prefill_pull_reservation_id, decoded.prefill_pull_assignment_id),
            ("r", "a"),
        )
        self.assertFalse(decoded.prefill_pull_internal)
        control = PrefillPullBudgetReq(
            rid="correlation",
            action="bind",
            reservation_id="r",
            assignment_id="a",
            request_id="rid",
            tokens=2,
        )
        decoded = msgpack_decode(msgpack_encode(control))
        self.assertEqual(
            (decoded.rid, decoded.request_id, decoded.tokens), ("correlation", "rid", 2)
        )

    def test_health_prefix_and_fake_host_are_not_public_bypasses(self):
        """Warmup is trusted by the launcher's process token, not by a loopback
        client: a server on --host <pod IP> warms itself up from that IP."""

        def http(path, client="127.0.0.1", headers=None):
            return SimpleNamespace(
                url=SimpleNamespace(path=path),
                client=SimpleNamespace(host=client),
                headers=headers or {},
            )

        obj = GenerateReqInput(
            rid=HEALTH_CHECK_RID_PREFIX + "probe",
            input_ids=[1],
            bootstrap_host=FAKE_BOOTSTRAP_HOST,
        )
        with self.assertRaises(ValueError):
            prepare_prefill_pull_request(obj, http("/generate"), starting=False)
        self.assertTrue(
            prepare_prefill_pull_request(obj, http("/health_generate"), starting=False)
        )
        obj.rid = "warmup"
        warmup = pull_warmup_headers()
        self.assertTrue(
            prepare_prefill_pull_request(
                obj, http("/generate", "10.0.0.2", warmup), starting=True
            )
        )
        for forged in (
            http("/generate"),
            http("/generate", headers={PULL_WARMUP_HEADER: "guessed"}),
            # Non-ASCII made compare_digest raise TypeError, a 500 not a 400.
            http("/generate", headers={PULL_WARMUP_HEADER: "\xff"}),
        ):
            with self.assertRaises(ValueError):
                prepare_prefill_pull_request(obj, forged, starting=True)
        with self.assertRaises(ValueError):
            prepare_prefill_pull_request(
                obj, http("/generate", headers=warmup), starting=False
            )

    def test_push_opt_in_admits_only_requests_without_pull_identity(self):
        """A half-forged pull identity must not slip in as a push dispatch."""
        push = GenerateReqInput(rid="push", input_ids=[1])
        self.assertFalse(
            prepare_prefill_pull_request(push, None, starting=False, allow_push=True)
        )
        with self.assertRaises(ValueError):
            prepare_prefill_pull_request(push, None, starting=False)
        forged = GenerateReqInput(
            rid="forged", input_ids=[1], prefill_pull_assignment_id="a"
        )
        with self.assertRaises(ValueError):
            prepare_prefill_pull_request(forged, None, starting=False, allow_push=True)

    def test_configuration_rejects_unsupported_topologies_and_missing_budgets(self):
        base = dict(
            model_path="dummy",
            disaggregation_mode="prefill",
            prefill_pull_router="http://router:8000",
            prefill_pull_worker_url="http://prefill:30000",
            prefill_pull_router_api_key="test-secret",
            prefill_pull_max_tokens=4096,
            prefill_pull_max_requests=4,
        )
        validate_prefill_pull(resolving_view(ServerArgs(**base, tp_size=2)))
        # Several routers, e.g. replicas behind one headless Service.
        validate_prefill_pull(
            resolving_view(
                ServerArgs(
                    **(base | {"prefill_pull_router": "http://r0:8000, http://r1:8000"})
                )
            )
        )
        # This warmup uses the trusted internal admission path.
        validate_prefill_pull(
            resolving_view(
                ServerArgs(
                    **base,
                    tp_size=8,
                    dcp_size=8,
                    speculative_algorithm="DFLASH",
                    warmups="prefill_shapes",
                )
            )
        )
        for changes in (
            {"disaggregation_mode": "decode"},
            {"disaggregation_decode_allocation_policy": "prefill_complete"},
            {"optimistic_prefill_attempts": 1},
            {"dp_size": 2},
            {"attn_dp_size": 2},
            {"pp_size": 2},
            {"attn_cp_size": 2},
            {"speculative_algorithm": "EAGLE"},
            {"tokenizer_worker_num": 2},
            {"grpc_port": 9000},
            {"enable_pd_role_switch": True},
            {"dllm_algorithm": "LowConfidence"},
            {"is_embedding": True},
            {"warmups": "voice_chat"},
            {"prefill_pull_max_tokens": None},
            {"prefill_pull_max_requests": 0},
            {"prefill_pull_safety_margin_tokens": -1},
            {"prefill_pull_concurrent_claims": 0},
            {"prefill_pull_concurrent_claims": 17},
            {"prefill_pull_poll_wait_ms": -1},
            {"prefill_pull_poll_wait_ms": 30001},
            {"prefill_pull_worker_url": None},
            {"prefill_pull_router": "http://r0:8000,"},
            {"prefill_pull_router_api_key": None},
            {"prefill_pull_router_api_key": ""},
            {"prefill_pull_router_api_key": "   "},
            {"prefill_pull_router_api_key": "a b"},
            {"prefill_pull_router_api_key": "密钥"},
            {"prefill_pull_router_api_key": "key\n"},
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaisesRegex(ValueError, "prefill-pull"),
            ):
                validate_prefill_pull(resolving_view(ServerArgs(**(base | changes))))
        # Default push remains valid without a pull budget.
        validate_prefill_pull(resolving_view(ServerArgs(model_path="dummy")))


if __name__ == "__main__":
    unittest.main()
