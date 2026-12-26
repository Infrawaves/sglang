"""Pull protocol invariants across real HTTP and scheduler-control boundaries.

This fixture needs neither a model nor an inference server. The lightweight
HTTP peers exercise lost responses and cancellation during local tokenization.
"""

import asyncio
import unittest

from aiohttp import web

from sglang.srt.managers.prefill_pull_agent import (
    PrefillPullAgent,
    PrefillPullAgentConfig,
)
from sglang.srt.managers.scheduler_components.prefill_work_admission import (
    PrefillCapacity,
    PrefillWorkAdmission,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestPrefillPullAgent(unittest.IsolatedAsyncioTestCase, CustomTestCase):
    async def asyncSetUp(self):
        self.agent = None
        self.reservations = {}
        self.release_calls = 0
        self.stall_scheduler = False
        self.peek_calls = 0
        self.peeks_without_room = 0
        self.peek_max_tokens = 64
        self.offer_needs_tokens = 0
        self.release_polls = asyncio.Event()
        self.empty_polls = 0
        self.empty_reply = {"status": "empty"}
        self.empty_delay = 0.0
        self.peek_gate = None
        self.acquire_status = None
        self.poll_ids = []
        self.heartbeats = asyncio.Queue()
        self.execution_bodies = []
        self.outcomes = []
        self.state = "offered"
        self.commit_state = "committed"
        self.lose_offer = False
        self.lose_commit = False
        self.fail_status = False
        self.fail_outcome = False
        self.router_instance_id = None
        self.assignment_id = "assignment-a"
        self.request_id = "router-engine-rid"
        self.misdirected = {}
        self.monitored = asyncio.Event()
        self.delay_intake = False
        # Request ids whose local intake waits for intake_continue.
        self.blocked_rids = set()
        self.assignment_offered = False
        self.offer_started = asyncio.Event()
        self.offer_continue = asyncio.Event()
        self.offer_continue.set()
        self.accept_started = asyncio.Event()
        self.accept_continue = asyncio.Event()
        self.accept_continue.set()
        self.intake_started = asyncio.Event()
        self.intake_continue = asyncio.Event()
        self.intake_finished = asyncio.Event()
        self.longpoll_started = asyncio.Event()
        self.longpoll_continue = asyncio.Event()
        self.aborted = asyncio.Event()
        self.outcome_attempted = asyncio.Event()
        self.outcome_finished = asyncio.Event()
        self.reservation_released = asyncio.Event()
        self.assignment_rejected = asyncio.Event()
        self.abort_states = []
        self.executed = []
        self.local_auth = []
        self.router_auth = []
        self.local_response = b"raw prefill error\nwith details"
        self.local_status = 503
        app = web.Application()
        app.router.add_post("/generate", self._generate)
        app.router.add_post("/internal/pull/{action}", self._control)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"

    async def asyncTearDown(self):
        if self.agent is not None:
            await self.agent.close()
        self.intake_continue.set()
        self.longpoll_continue.set()
        self.release_polls.set()
        self.offer_continue.set()
        self.accept_continue.set()
        await self.runner.cleanup()

    async def _start(
        self,
        max_inflight=1,
        max_response_bytes=4 * 1024 * 1024,
        other_routers=(),
        ready=lambda: True,
        retry_interval=0.01,
        control_timeout=1,
        release_metrics=None,
        **config,
    ):
        self.agent = PrefillPullAgent(
            PrefillPullAgentConfig(
                router_urls=(self.url, *other_routers),
                worker_url="http://registered-prefill:30000",
                local_url=self.url,
                max_inflight=max_inflight,
                api_key="local-key",
                router_api_key="router-key",
                retry_interval=retry_interval,
                status_interval=0.01,
                control_timeout=control_timeout,
                max_response_bytes=max_response_bytes,
                **config,
            ),
            budget=self._budget,
            abort=self._abort,
            ready=ready,
            release_metrics=release_metrics,
        )
        await self.agent.start()

    async def _serve_router(self, handler) -> str:
        app = web.Application()
        app.router.add_post("/internal/pull/{action}", handler)
        # Cleanup must not wait for a parked long poll to finish.
        runner = web.AppRunner(app, shutdown_timeout=0.1)
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        return f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"

    @staticmethod
    def _offer(assignment_id: str, request_id: str) -> web.Response:
        return web.json_response(
            {
                "status": "offer",
                "assignment_id": assignment_id,
                "request_id": request_id,
                "path": "/generate",
                "input_tokens": 3,
                "body": {"input_ids": [1, 2, 3]},
                "expires_in_ms": 30000,
            }
        )

    async def _budget(self, *, action, reservation_id, **kwargs):
        if action == "peek" and self.stall_scheduler:
            await asyncio.sleep(30)
        if action == "peek":
            self.peek_calls += 1
            if self.peeks_without_room:
                self.peeks_without_room -= 1
                return {"success": False, "error": "no_capacity"}
            if self.peek_gate is not None:
                await self.peek_gate.wait()
            return {"success": True, "data": {"max_tokens": self.peek_max_tokens}}
        if action == "reserve_and_bind":
            self.reservations[reservation_id] = "bound"
        elif action == "release":
            self.release_calls += 1
            if self.reservations.get(reservation_id) in ("reserved", "bound"):
                self.reservations[reservation_id] = "revoked"
            self.reservation_released.set()
        return {"success": True, "data": {}}

    def _abort(self, request_id):
        self.abort_states.append(tuple(self.reservations.values()))
        self.aborted.set()

    def _router_reply(self, payload):
        if self.router_instance_id is not None:
            payload = {**payload, "router_instance_id": self.router_instance_id}
        return web.json_response(payload)

    async def _control(self, request):
        body = await request.json()
        self.router_auth.append(request.headers.get("Authorization"))
        action = request.match_info["action"]
        if self.misdirected.get(action, 0) > 0:
            self.misdirected[action] -= 1
            return web.json_response(
                {"router_instance_id": "other", "status": "expired"}
            )
        if action == "acquire":
            if body["max_tokens"] == 0:
                self.heartbeats.put_nowait(body)
                return self._router_reply({"status": "empty"})
            self.poll_ids.append(body["poll_id"])
            if body["max_tokens"] < self.offer_needs_tokens:
                # Like the router: nothing fits, so the long poll waits.
                await self.release_polls.wait()
                return web.json_response({"status": "empty"})
            if self.empty_polls:
                self.empty_polls -= 1
                await asyncio.sleep(self.empty_delay)
                return web.json_response(self.empty_reply)
            if self.acquire_status is not None:
                return web.Response(status=self.acquire_status, text="refused")
            if self.assignment_offered and body["poll_id"] != self.poll_ids[0]:
                self.longpoll_started.set()
                await self.longpoll_continue.wait()
                return web.json_response({"status": "empty"})
            self.assignment_offered = True
            self.offer_started.set()
            await self.offer_continue.wait()
            if self.lose_offer:
                self.lose_offer = False
                request.transport.close()
            return self._router_reply(
                {
                    "status": "offer",
                    "assignment_id": self.assignment_id,
                    "request_id": self.request_id,
                    "path": "/generate",
                    "input_tokens": 3,
                    "body": {"input_ids": [1, 2, 3], "bootstrap_room": 123},
                    "headers": {"Authorization": "untrusted", "Host": "untrusted"},
                    "expires_in_ms": 30000,
                }
            )
        if body.get("router_instance_id") != self.router_instance_id:
            return self._router_reply({"status": "expired"})
        if action == "accept":
            self.state = self.commit_state
            self.accept_started.set()
            await self.accept_continue.wait()
            if self.lose_commit:
                self.lose_commit = False
                request.transport.close()
            return self._router_reply({"status": self.state})
        if action == "status":
            if self.fail_status:
                raise web.HTTPServiceUnavailable()
            if self.intake_started.is_set():
                self.monitored.set()
            return self._router_reply({"status": self.state})
        if action == "reject":
            if self.state in ("offered", "committed"):
                self.state = "expired" if self.state == "offered" else "cancelled"
            self.assignment_rejected.set()
            return self._router_reply({"status": self.state})
        if action == "outcome":
            self.outcomes.append(body)
            self.outcome_attempted.set()
            if self.fail_outcome:
                raise web.HTTPServiceUnavailable()
            if self.state == "committed":
                self.state = "completed"
            self.outcome_finished.set()
            return self._router_reply({"status": self.state})
        raise web.HTTPNotFound()

    async def _generate(self, request):
        body = await request.json()
        self.execution_bodies.append(body)
        self.local_auth.append(request.headers.get("Authorization"))
        self.intake_started.set()
        if self.local_status == 307:
            # Neither endpoint consumes the reservation. A 200 at the target
            # must not be mistaken for successful scheduler intake.
            if request.query.get("redirected"):
                return web.json_response({})
            raise web.HTTPTemporaryRedirect(location="/generate?redirected=1")
        if self.delay_intake or body["rid"] in self.blocked_rids:
            await self.intake_continue.wait()
        reservation_id = body["prefill_pull_reservation_id"]
        if self.reservations[reservation_id] != "bound":
            self.intake_finished.set()
            return web.Response(status=409, text="revoked")
        self.reservations[reservation_id] = "consumed"
        self.executed.append(body["rid"])
        self.intake_finished.set()
        return web.Response(status=self.local_status, body=self.local_response)

    async def test_lost_offer_and_commit_responses_execute_once_and_preserve_outcome(
        self,
    ):
        """Retries must resolve the original assignment before executing it."""
        self.lose_offer = True
        self.lose_commit = True
        await self._start()
        await asyncio.wait_for(self.outcome_finished.wait(), 3)
        self.assertEqual(self.poll_ids[:2], [self.poll_ids[0]] * 2)
        self.assertEqual(self.executed, ["router-engine-rid"])
        self.assertEqual(self.outcomes[0]["status_code"], 503)
        self.assertEqual(self.outcomes[0]["body"], "raw prefill error\nwith details")
        self.assertEqual(self.local_auth, ["Bearer local-key"])
        self.assertEqual(set(self.router_auth), {"Bearer router-key"})
        body = self.execution_bodies[0]
        self.assertEqual(body["prefill_pull_assignment_id"], "assignment-a")
        self.assertEqual(body["bootstrap_room"], 123)
        self.assertEqual(body["routed_dp_rank"], 0)
        self.assertFalse(body["stream"])

    async def test_wrong_replica_cannot_expire_a_live_assignment(self):
        """A different router's expired reply is not a cancellation or an ACK."""
        self.router_instance_id = "owner"
        self.misdirected = {"accept": 1, "status": 1, "outcome": 1}
        self.delay_intake = True
        await self._start()
        await asyncio.wait_for(self.monitored.wait(), 3)
        self.intake_continue.set()
        await asyncio.wait_for(self.outcome_finished.wait(), 3)
        self.assertFalse(any(self.misdirected.values()))
        self.assertFalse(self.aborted.is_set())
        self.assertEqual(self.executed, ["router-engine-rid"])
        self.assertEqual(self.state, "completed")

    async def test_router_restart_does_not_block_claims_behind_old_outcomes(self):
        """At a reused URL, an unacknowledged outcome blocked the new router
        for the entire unreachable grace, longer than its queue timeout."""
        await self._check_router_replacement("old", "replacement")

    async def test_router_rollback_can_claim_while_the_old_owner_is_unreachable(self):
        """After rollback, a heartbeat without an instance ID left new work
        blocked by the previous instance's outcome retries."""
        await self._check_router_replacement("old", None)

    async def test_router_upgrade_keeps_legacy_outcomes_separate(self):
        """An upgraded router cannot expire or acknowledge a legacy offer."""
        self.misdirected = {"accept": 1}
        await self._check_router_replacement(None, "replacement")

    async def _check_router_replacement(self, previous, replacement):
        self.router_instance_id = previous
        self.fail_outcome = True
        await self._start(max_inflight=1, heartbeat_interval=0.01)
        await asyncio.wait_for(self.outcome_attempted.wait(), 3)

        self.router_instance_id = replacement
        self.assignment_id = "assignment-b"
        self.request_id = "new-rid"
        self.assignment_offered = False
        self.fail_outcome = False
        await asyncio.wait_for(self.outcome_finished.wait(), 3)
        self.assertEqual(self.executed, ["router-engine-rid", "new-rid"])
        self.assertEqual(self.outcomes[0].get("router_instance_id"), previous)
        self.assertEqual(self.outcomes[-1].get("router_instance_id"), replacement)
        # A misrouted heartbeat must never discard the old owner's report.
        self.assertIn("assignment-a", self.agent._reporting)

    async def test_unreachable_owner_after_commit_fails_closed(self):
        """Only the router that offered the request can authorize execution."""
        self.router_instance_id = "owner"
        self.lose_commit = True
        self.misdirected = {"status": 100}
        await self._start()
        await asyncio.wait_for(self.outcome_finished.wait(), 3)
        self.assertEqual(self.execution_bodies, [])
        self.assertEqual(self.outcomes[0]["status_code"], 502)
        self.assertEqual(list(self.reservations.values()), ["revoked"])

    async def test_lost_release_after_unconfirmed_commit_does_not_pin_capacity(self):
        """A bound grant does not expire even when execution never starts."""
        budget = self._budget
        releases = []

        async def transient_failure(**kwargs):
            if kwargs["action"] == "release":
                releases.append(kwargs["reservation_id"])
                if len(releases) == 1:
                    raise TimeoutError("release never reached the scheduler")
            return await budget(**kwargs)

        self._budget = transient_failure
        self.lose_commit = True
        self.fail_status = True
        await self._start()
        await asyncio.wait_for(self.outcome_finished.wait(), 3)
        await asyncio.wait_for(self.reservation_released.wait(), 3)
        self.assertEqual(self.execution_bodies, [])
        self.assertEqual(list(self.reservations.values()), ["revoked"])
        self.assertEqual(releases, list(self.reservations) * 2)

    async def test_abort_does_not_wait_for_release_retries(self):
        """A failed first release must not block local abort on the next IPC."""
        budget = self._budget
        retry_started = asyncio.Event()
        allow_retry = asyncio.Event()
        order = []

        async def unreliable(**kwargs):
            if kwargs["action"] == "release":
                order.append("release")
                if len(order) == 1:
                    raise TimeoutError("first release lost")
                retry_started.set()
                await allow_retry.wait()
            return await budget(**kwargs)

        self._budget = unreliable
        abort = self._abort

        def record_abort(rid):
            order.append("abort")
            abort(rid)

        self._abort = record_abort
        self.delay_intake = True
        await self._start()
        try:
            await asyncio.wait_for(self.intake_started.wait(), 3)
            self.state = "cancelled"
            await asyncio.wait_for(retry_started.wait(), 3)
            self.assertEqual(order, ["release", "abort", "release"])
            await asyncio.wait_for(self.outcome_finished.wait(), 3)
            self.assertEqual(self.outcomes[0]["status_code"], 499)
        finally:
            allow_retry.set()
        await asyncio.wait_for(self.reservation_released.wait(), 3)
        self.intake_continue.set()
        self.assertEqual(self.executed, [])

    async def test_late_intake_after_cancel_receives_abort(self):
        """After a lost release, the local POST can register its RID after the 499."""
        budget = self._budget
        registered_aborts = []

        async def unreliable(*, action, reservation_id, **kwargs):
            if action == "release":
                raise TimeoutError("release never reached scheduler")
            if action == "query":
                await self.intake_finished.wait()
                return {
                    "success": True,
                    "data": {"state": self.reservations[reservation_id]},
                }
            return await budget(action=action, reservation_id=reservation_id, **kwargs)

        def abort(rid):
            # A single tokenizer ignores an abort until that RID is registered.
            if rid in self.executed:
                registered_aborts.append(rid)

        self._budget = unreliable
        self._abort = abort
        self.delay_intake = True
        await self._start()
        await asyncio.wait_for(self.intake_started.wait(), 3)
        self.state = "cancelled"
        await asyncio.wait_for(self.outcome_finished.wait(), 3)
        self.assertEqual(self.outcomes[0]["status_code"], 499)
        self.assertEqual(registered_aborts, [])
        self.intake_continue.set()
        await asyncio.wait_for(self.intake_finished.wait(), 3)
        await asyncio.wait_for(self.agent.drain(), 3)
        self.assertEqual(registered_aborts, [self.request_id])
        self.assertEqual(list(self.reservations.values()), ["consumed"])
        self.assertFalse(self.agent._pending_releases)

    async def test_pending_release_survives_assignment_and_drain_until_ipc_recovers(self):
        """An unconfirmed commit must not permanently occupy the only scheduler slot."""
        ledger = PrefillWorkAdmission(max_tokens=64, max_requests=1)
        capacity = PrefillCapacity(tokens=128, requests=1, metadata=1)
        retrying = asyncio.Event()
        recover = asyncio.Event()
        releases = []
        metrics = []

        async def budget(**kwargs):
            if kwargs["action"] == "release":
                releases.append(kwargs["reservation_id"])
                if len(releases) <= 4:
                    raise TimeoutError("request never reached scheduler")
                retrying.set()
                await recover.wait()
            return ledger.control(**kwargs, now=0, capacity=capacity)

        self._budget = budget
        self.lose_commit = True
        self.fail_status = True
        await self._start(
            release_metrics=lambda pending, failed: metrics.append((pending, failed))
        )
        try:
            async with asyncio.timeout(3):
                await retrying.wait()
                await self.outcome_finished.wait()
                while self.agent._assignments:
                    await asyncio.sleep(0)
            self.assertEqual(self.executed, [])
            self.assertEqual(ledger.summary()["bound"], 1)
            self.assertEqual(ledger.headroom(capacity, now=1000).requests, 0)
            self.assertEqual(set(releases), set(ledger.reservations))
            self.assertEqual(metrics[-1], (1, True))
            self.assertEqual(sum(failed for _, failed in metrics), 4)
            draining = asyncio.create_task(self.agent.drain())
            await asyncio.sleep(0)
            self.assertFalse(draining.done())
        finally:
            recover.set()
        await asyncio.wait_for(draining, 3)
        self.assertEqual(metrics[-1], (0, False))
        self.assertEqual(ledger.headroom(capacity, now=1000).requests, 1)

    async def test_lost_release_ack_does_not_stall_all_routers(self):
        """A missing grant used to stay unknown after release, blocking both
        routers forever when the release reply was lost."""
        ledger = PrefillWorkAdmission(max_tokens=64, max_requests=1)
        capacity = PrefillCapacity(tokens=128, requests=1, metadata=1)

        def control(action, rid):
            return ledger.control(
                action=action,
                reservation_id=rid,
                assignment_id="a",
                request_id="rid",
                tokens=3,
                now=0,
                capacity=capacity,
            )

        # Lose an old release record to bounded replay history.
        self.assertTrue(control("reserve_and_bind", "old")["success"])
        control("release", "old")
        for i in range(8192):
            control("reserve", str(i))
            control("release", str(i))
        self.assertEqual(control("query", "old")["data"]["state"], "unknown")
        self.assertTrue(control("reserve_and_bind", "bound")["success"])
        # The scheduler rejected this bind but its reply never reached the agent.
        self.assertEqual(
            control("reserve_and_bind", "rejected")["error"], "no_capacity"
        )
        ready = asyncio.Event()
        peer_polled = asyncio.Event()
        drop_first_release = {"undelivered"}
        release_attempts = []

        async def budget(**kwargs):
            rid = kwargs["reservation_id"]
            if kwargs["action"] == "release":
                release_attempts.append(rid)
            if kwargs["action"] == "release" and rid in drop_first_release:
                # The first query returns unknown. It must still retry release.
                drop_first_release.remove(rid)
                raise TimeoutError("release request never reached the scheduler")
            result = ledger.control(**kwargs, now=1, capacity=capacity)
            if kwargs["action"] == "release":
                raise TimeoutError("release reply lost")
            return result

        async def peer(request):
            if (await request.json())["max_tokens"]:
                peer_polled.set()
            return web.json_response({"status": "empty"})

        self._budget = budget
        self.empty_polls = 10**6
        other = await self._serve_router(peer)
        await self._start(ready=ready.is_set, other_routers=(other,))
        for rid in ("bound", "undelivered", "rejected", "old"):
            with self.subTest(rid=rid):
                await self.agent._release(rid)
                if rid == "bound":
                    # More unrelated retirements than the terminal history can hold,
                    # all before the first reconciliation query.
                    for i in range(8193):
                        kind = "push" if i % 2 else "internal"
                        other = ledger.admit_internal(str(i), 1, kind=kind)
                        if i % 2:
                            req = object()
                            ledger.attach_request(other, req)
                            ledger.retire(req)
                        else:
                            ledger.finish_intake(other, failed=True)
                self.assertEqual(ledger.headroom(capacity, now=1).requests, 1)
                await asyncio.wait_for(self.agent._pending_releases[rid], 2)
                self.assertEqual(
                    release_attempts.count(rid), 2 if rid == "undelivered" else 1
                )
                self.assertEqual(control("query", rid)["data"]["state"], "released")
                self.assertFalse(control("reserve", rid)["success"])
                self.assertFalse(control("reserve_and_bind", rid)["success"])
        ready.set()
        async with asyncio.timeout(2):
            await peer_polled.wait()
            while not self.poll_ids:
                await asyncio.sleep(0.005)
        self.assertFalse(self.agent._pending_releases)

    async def test_drain_has_a_bound_when_scheduler_never_confirms_release(self):
        """A dead scheduler must not block the process shutdown path forever."""
        metrics = []
        retry_started = asyncio.Event()
        attempts = 0

        async def budget(**kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise TimeoutError("scheduler is gone")
            retry_started.set()
            await asyncio.Event().wait()

        self._budget = budget
        await self._start(
            ready=lambda: False,
            control_timeout=0.05,
            release_metrics=lambda pending, failed: metrics.append(pending),
        )
        await self.agent._release("lost-release")
        await asyncio.wait_for(retry_started.wait(), 2)
        retry = self.agent._pending_releases["lost-release"]
        with self.assertLogs(PrefillPullAgent.__module__, level="ERROR") as logs:
            await asyncio.wait_for(self.agent.drain(), 2)
        self.assertIn("1 unconfirmed prefill releases", logs.output[-1])
        self.assertTrue(retry.cancelled())
        self.assertEqual(metrics[-1], 1)

    async def test_background_release_stops_at_consumed_without_freeing_kv(self):
        """Late intake can win the race with an undelivered release."""
        ledger = PrefillWorkAdmission(max_tokens=64, max_requests=1)
        capacity = PrefillCapacity(tokens=128, requests=1, metadata=1)
        identity = dict(reservation_id="r", assignment_id="a", request_id="rid", tokens=3)
        ledger.control(action="reserve_and_bind", **identity, now=0, capacity=capacity)
        attempts = 0

        async def budget(**kwargs):
            nonlocal attempts
            attempts += 1
            if attempts <= 3:
                raise TimeoutError("scheduler unavailable")
            return ledger.control(**kwargs, now=1, capacity=capacity)

        self._budget = budget
        await self._start(ready=lambda: False)
        await self.agent._release("r")
        self.assertIsNone(ledger.consume(**identity))
        await asyncio.wait_for(self.agent.drain(), 3)
        self.assertEqual(attempts, 4)
        self.assertEqual(ledger.summary()["consumed"], 1)
        self.assertEqual(ledger.headroom(capacity, now=1000).requests, 0)

    async def test_cancel_revokes_delayed_intake_while_acquisition_is_blocked(self):
        """Status polling must continue while another acquire is long polling."""
        self.delay_intake = True
        await self._start(max_inflight=2)
        await asyncio.wait_for(self.intake_started.wait(), 3)
        await asyncio.wait_for(self.longpoll_started.wait(), 3)
        self.state = "cancelled"
        await asyncio.wait_for(self.aborted.wait(), 3)
        self.assertIn("revoked", self.abort_states[0])
        self.intake_continue.set()
        await asyncio.wait_for(self.intake_finished.wait(), 3)
        self.assertEqual(self.executed, [])
        await asyncio.wait_for(self.outcome_finished.wait(), 3)
        self.assertEqual(self.outcomes[0]["status_code"], 499)

    async def test_unconfirmed_commit_never_executes(self):
        """An accept transport failure cannot grant local execution authority."""
        self.lose_commit = True
        self.commit_state = "expired"
        await self._start()
        await asyncio.wait_for(self.reservation_released.wait(), 3)
        self.assertEqual(self.execution_bodies, [])
        self.assertEqual(self.executed, [])
        self.assertIn("revoked", self.reservations.values())

    async def test_unacknowledged_outcomes_bound_inflight_tasks(self):
        """A completed P request must not create an unbounded outcome backlog."""
        self.fail_outcome = True
        await self._start(max_inflight=1)
        await asyncio.wait_for(self.outcome_attempted.wait(), 3)
        self.assertEqual(self.executed, ["router-engine-rid"])
        self.assertEqual(len(self.poll_ids), 1)
        self.assertEqual(len(self.agent._assignments), 1)
        self.fail_outcome = False
        await asyncio.wait_for(self.outcome_finished.wait(), 3)
        self.assertEqual(self.executed, ["router-engine-rid"])

    async def test_unresolvable_commit_reports_failure_without_execution(self):
        """Losing both ACK and status cannot authorize speculative execution."""
        self.lose_commit = True
        self.fail_status = True
        with self.assertLogs("sglang.srt.managers.prefill_pull_agent", level="WARNING"):
            await self._start()
            await asyncio.wait_for(self.outcome_finished.wait(), 3)
        self.assertEqual(self.execution_bodies, [])
        self.assertEqual(self.outcomes[0]["status_code"], 502)
        self.assertEqual(self.state, "completed")
        self.assertIn("revoked", self.reservations.values())

    async def test_shutdown_revokes_delayed_intake_and_notifies_router(self):
        """Shutdown closes both execution authority and the waiting assignment."""
        self.delay_intake = True
        await self._start()
        await asyncio.wait_for(self.intake_started.wait(), 3)
        await self.agent.close()
        self.assertTrue(self.assignment_rejected.is_set())
        self.assertEqual(self.state, "cancelled")
        self.assertTrue(self.aborted.is_set())
        self.assertIn("revoked", self.abort_states[0])
        self.intake_continue.set()
        await asyncio.wait_for(self.intake_finished.wait(), 3)
        self.assertEqual(self.executed, [])
        self.assertEqual(self.agent._assignments, {})
        self.assertEqual(self.agent._assignment_reservations, {})

    async def test_drain_rejects_an_offer_its_open_poll_brings_back(self):
        """Drain cancelled open polls; an offer the router had already made
        went unanswered until --pull-offer-timeout-ms, delaying its client."""
        self.offer_continue.clear()
        await self._start()
        await asyncio.wait_for(self.offer_started.wait(), 3)
        draining = asyncio.create_task(self.agent.drain())
        await asyncio.sleep(0.05)
        self.offer_continue.set()
        await asyncio.wait_for(draining, 3)
        self.assertTrue(self.assignment_rejected.is_set())
        self.assertEqual(self.state, "expired")
        self.assertEqual(self.execution_bodies, [])

    async def test_drain_stops_waiting_for_a_poll_the_router_never_answers(self):
        """Waiting for open polls is bounded by poll_wait_ms + control_timeout."""
        self.offer_continue.clear()
        await self._start(poll_wait_ms=100)
        await asyncio.wait_for(self.offer_started.wait(), 3)
        await asyncio.wait_for(self.agent.drain(), 3)
        self.assertEqual(self.execution_bodies, [])

    async def test_offer_arriving_after_readiness_loss_is_rejected(self):
        """An open acquire must not dispatch new work after P starts draining."""
        ready = True
        self.offer_continue.clear()
        await self._start(ready=lambda: ready)
        await asyncio.wait_for(self.offer_started.wait(), 3)
        ready = False
        self.offer_continue.set()
        await asyncio.wait_for(self.assignment_rejected.wait(), 3)
        self.assertEqual(self.state, "expired")
        self.assertEqual(self.reservations, {})
        self.assertFalse(self.accept_started.is_set())
        self.assertEqual(self.execution_bodies, [])

    async def test_atomic_admission_lost_reply_revokes_before_execution(self):
        original_budget = self._budget

        async def lost_reply(**kwargs):
            result = await original_budget(**kwargs)
            if kwargs["action"] == "reserve_and_bind":
                raise TimeoutError("admission reply lost after binding")
            return result

        self._budget = lost_reply
        await self._start()
        await asyncio.wait_for(self.reservation_released.wait(), 3)
        await asyncio.wait_for(self.outcome_finished.wait(), 3)
        self.assertEqual(list(self.reservations.values()), ["revoked"])
        self.assertFalse(self.accept_started.is_set())
        self.assertEqual(self.execution_bodies, [])

    async def test_readiness_lost_during_bind_revokes_before_accept(self):
        """Readiness can change after an offer while its reservation is binding."""
        ready = True
        bound = asyncio.Event()
        resume_bind = asyncio.Event()
        original_budget = self._budget

        async def delayed_bind(**kwargs):
            result = await original_budget(**kwargs)
            if kwargs["action"] == "reserve_and_bind":
                bound.set()
                await resume_bind.wait()
            return result

        self._budget = delayed_bind
        await self._start(ready=lambda: ready)
        try:
            await asyncio.wait_for(bound.wait(), 3)
            ready = False
            resume_bind.set()
            await asyncio.wait_for(self.assignment_rejected.wait(), 3)
            await asyncio.wait_for(self.reservation_released.wait(), 3)
            self.assertEqual(self.state, "expired")
            self.assertEqual(list(self.reservations.values()), ["revoked"])
            self.assertFalse(self.accept_started.is_set())
            self.assertEqual(self.execution_bodies, [])
        finally:
            resume_bind.set()

    async def test_drain_waits_for_accept_execution_and_outcome(self):
        """Shutdown must wait for a committed claim before local intake exists."""
        self.accept_continue.clear()
        self.delay_intake = True
        self.fail_outcome = True
        self.local_status = 200
        self.local_response = b"{}"
        await self._start(max_inflight=2)
        await asyncio.wait_for(self.accept_started.wait(), 3)
        await asyncio.wait_for(self.longpoll_started.wait(), 3)
        claim_loops = [task for tasks in self.agent._routers.values() for task in tasks]
        draining = asyncio.create_task(self.agent.drain())
        # Drain lets open polls finish; this one answers as its wait ends.
        self.longpoll_continue.set()
        try:
            await asyncio.wait_for(
                asyncio.gather(*claim_loops, return_exceptions=True), 3
            )
            self.assertFalse(draining.done())
            self.assertEqual(self.execution_bodies, [])
            self.assertEqual(self.state, "committed")

            self.accept_continue.set()
            await asyncio.wait_for(self.intake_started.wait(), 3)
            self.assertFalse(draining.done())
            self.assertFalse(self.aborted.is_set())

            self.intake_continue.set()
            await asyncio.wait_for(self.outcome_attempted.wait(), 3)
            self.assertFalse(draining.done())
            self.assertEqual(self.executed, ["router-engine-rid"])

            self.fail_outcome = False
            await asyncio.wait_for(draining, 3)
            self.assertEqual(self.state, "completed")
            self.assertFalse(self.aborted.is_set())
            self.assertFalse(self.assignment_rejected.is_set())
            self.assertEqual(self.agent._assignments, {})
        finally:
            self.accept_continue.set()
            self.intake_continue.set()
            self.fail_outcome = False
            if not draining.done():
                await self.agent.close()
            await asyncio.gather(draining, return_exceptions=True)

    async def test_claims_from_every_router_and_reports_to_the_claiming_one(self):
        """Routers keep separate queues; an outcome sent to another router would
        leave the claiming router's client waiting until its deadline."""
        other_polls = []
        other_outcomes = []

        async def other(request):
            body = await request.json()
            action = request.match_info["action"]
            if action == "acquire":
                other_polls.append(body["poll_id"])
                await asyncio.sleep(0.01)
                return web.json_response({"status": "empty"})
            if action == "outcome":
                other_outcomes.append(body)
            return web.json_response({"status": "expired"})

        app = web.Application()
        app.router.add_post("/internal/pull/{action}", other)
        runner = web.AppRunner(app)
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        other_url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        await self._start(max_inflight=2, other_routers=(other_url,))
        await asyncio.wait_for(self.outcome_finished.wait(), 3)
        self.assertEqual(self.executed, ["router-engine-rid"])
        self.assertTrue(other_polls)
        self.assertEqual(other_outcomes, [])

    async def test_empty_router_long_poll_holds_no_reservation(self):
        """With one request slot, an empty router's long poll that held a
        reservation starved every other router's claims for its whole wait."""
        polling = asyncio.Event()

        async def empty(request):
            if request.match_info["action"] == "acquire":
                polling.set()
                await asyncio.sleep(30)
            return web.json_response({"status": "empty"})

        app = web.Application()
        app.router.add_post("/internal/pull/{action}", empty)
        # Cleanup must not wait for the parked long poll to finish.
        runner = web.AppRunner(app, shutdown_timeout=0.1)
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        empty_url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        self.agent = PrefillPullAgent(
            PrefillPullAgentConfig(
                router_urls=(empty_url,),
                worker_url="http://registered-prefill:30000",
                local_url=self.url,
                max_inflight=1,
                retry_interval=0.01,
            ),
            budget=self._budget,
            abort=self._abort,
            ready=lambda: True,
        )
        await self.agent.start()
        await asyncio.wait_for(polling.wait(), 3)
        self.assertNotIn("reserved", self.reservations.values())

    async def test_outcome_reaches_a_draining_router_for_as_long_as_it_answers(self):
        """A rolling update removes a router from DNS while it still serves the
        client, possibly for longer than any fixed grace; giving up while it
        still reported the assignment committed left that client to time out."""
        self.fail_outcome = True
        await self._start(router_unreachable_grace=0.05)
        await asyncio.wait_for(self.outcome_attempted.wait(), 3)
        await self.agent._drop_router(self.url)
        # Well past the grace, but the router answers status throughout.
        await asyncio.sleep(0.3)
        self.fail_outcome = False
        await asyncio.wait_for(self.outcome_finished.wait(), 3)
        self.assertEqual(self.state, "completed")

    async def test_unreachable_listed_router_frees_its_inflight_slot(self):
        """A fixed IP or https router is never removed from the list; while its
        outcome retried forever, it held the only in-flight slot and no other
        claim could start."""
        self.fail_outcome = True
        await self._start(max_inflight=1, router_unreachable_grace=0.05)
        await asyncio.wait_for(self.outcome_attempted.wait(), 3)
        self.fail_status = True
        async with asyncio.timeout(3):
            while self.agent._assignments:
                await asyncio.sleep(0.01)
        self.assertIn(self.url, self.agent._routers)
        self.assertEqual(self.state, "committed")
        # The freed slot lets claims resume.
        await asyncio.wait_for(self.longpoll_started.wait(), 3)

    async def test_router_leaves_only_after_repeated_missing_resolutions(self):
        """A transient DNS gap must not stop claims or outcome reporting for a
        router that is still serving clients."""
        self.agent = PrefillPullAgent(
            PrefillPullAgentConfig(
                router_urls=("http://routers.example:8000",),
                worker_url="http://registered-prefill:30000",
                local_url=self.url,
                max_inflight=1,
                retry_interval=0.01,
                router_missing_refreshes=2,
            ),
            budget=self._budget,
            abort=self._abort,
            # Never ready: the claim loops idle without touching the network.
            ready=lambda: False,
        )
        both = {"http://10.0.0.1:8000", "http://10.0.0.2:8000"}
        answers = [both, {"http://10.0.0.1:8000"}, {"http://10.0.0.1:8000"}]

        async def resolve(url):
            return answers.pop(0)

        self.agent._resolve = resolve
        await self.agent._refresh_routers()
        self.assertEqual(self.agent._listed, both)
        await self.agent._refresh_routers()
        self.assertEqual(self.agent._listed, both)
        await self.agent._refresh_routers()
        self.assertEqual(self.agent._listed, {"http://10.0.0.1:8000"})
        # Unlisted is not abandoned: its loops drain its queue while it answers.
        self.assertEqual(set(self.agent._routers), both)

    async def test_a_router_that_left_dns_still_has_its_queue_claimed(self):
        """A router leaving a rolling update drains: requests it queued but
        nobody claimed yet timed out with 504 once the agent stopped claiming
        from it on DNS removal."""
        ready = False
        await self._start(ready=lambda: ready)
        await self.agent._drop_router(self.url)
        self.assertNotIn(self.url, self.agent._listed)
        ready = True
        await asyncio.wait_for(self.outcome_finished.wait(), 3)
        self.assertEqual(self.executed, ["router-engine-rid"])

    async def test_a_stalled_local_scheduler_does_not_retire_a_departed_router(self):
        """Local budget timeouts were counted as the router being unreachable:
        a router that left DNS was dropped while it answered, before a single
        acquire, and the stalled scheduler's recovery never claimed again."""
        self.stall_scheduler = True
        await self._start(router_unreachable_grace=0.05)
        await self.agent._drop_router(self.url)
        # Past the grace, with every peek timing out (control_timeout=1).
        await asyncio.sleep(1.5)
        self.assertIn(self.url, self.agent._routers)
        self.assertEqual(self.poll_ids, [])
        self.stall_scheduler = False
        await asyncio.wait_for(self.outcome_finished.wait(), 5)
        self.assertEqual(self.executed, ["router-engine-rid"])

    async def test_presence_does_not_depend_on_capacity_and_stops_on_drain(self):
        """A saturated worker must stay eligible without reserving or claiming
        work; stopping intake must also stop advertising its presence."""
        self.peek_gate = asyncio.Event()
        await self._start(heartbeat_interval=0.01)
        for _ in range(2):
            heartbeat = await asyncio.wait_for(self.heartbeats.get(), 1)
            self.assertEqual(heartbeat["worker_epoch"], self.agent.worker_epoch)
            self.assertEqual(heartbeat["worker_url"], self.agent.config.worker_url)
            self.assertEqual(heartbeat["max_tokens"], 0)
            self.assertEqual(heartbeat["wait_ms"], 0)
        self.assertEqual(self.poll_ids, [])
        self.assertEqual(self.reservations, {})
        self.assertEqual(self.executed, [])
        self.peek_gate.set()
        await asyncio.wait_for(self.agent.drain(), 2)
        self.assertTrue(all(task.done() for task in self.agent._heartbeats.values()))
        self.assertEqual(self.executed, [])

    async def test_an_unreachable_unlisted_router_stops_being_claimed_from(self):
        """Claiming from a departed router lasts only while it answers."""
        import socket

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            dead = f"http://127.0.0.1:{sock.getsockname()[1]}"
        self.agent = PrefillPullAgent(
            PrefillPullAgentConfig(
                router_urls=(dead,),
                worker_url="http://registered-prefill:30000",
                local_url=self.url,
                max_inflight=1,
                retry_interval=0.01,
                router_unreachable_grace=0.05,
            ),
            budget=self._budget,
            abort=self._abort,
            ready=lambda: True,
        )
        await self.agent.start()
        await self.agent._drop_router(dead)
        async with asyncio.timeout(3):
            while dead in self.agent._routers:
                await asyncio.sleep(0.01)

    async def test_a_finished_assignment_wakes_the_claim_loop_at_once(self):
        """A full worker slept retry_interval before claiming again, so freed
        room sat idle for half of it on average."""
        await self._start(retry_interval=5)
        await asyncio.wait_for(self.outcome_finished.wait(), 3)
        # The next claim starts long before retry_interval has passed.
        await asyncio.wait_for(self.longpoll_started.wait(), 2)

    async def test_budget_freed_mid_request_is_claimed_without_retry_interval(self):
        """Compute budget frees when a request's last chunk is allocated, which
        no local event signals; a worker without room slept retry_interval."""
        self.peeks_without_room = 3
        await self._start(retry_interval=5)
        await asyncio.wait_for(self.outcome_finished.wait(), 2)

    async def test_a_full_worker_peeks_once_per_interval_however_many_loops_ask(
        self,
    ):
        """Loops waking at staggered times each sent their own peek, a TP
        collective, so a full worker peeked claim loops x 20 times a second."""
        self.peeks_without_room = 100
        await self._start(ready=lambda: False, no_capacity_retry_interval=10)
        first = await self.agent._peek()
        await asyncio.sleep(0.01)
        second = await self.agent._peek()
        self.assertEqual((first, second), (first, first))
        self.assertEqual(self.peek_calls, 1)

    async def test_an_open_long_poll_asks_again_once_room_grows(self):
        """A long poll kept the max_tokens it began with: room freed while it
        was open left a fitting queued request waiting out poll_wait_ms."""
        self.peek_max_tokens, self.offer_needs_tokens = 2, 3
        await self._start(poll_refresh_interval=0.05, no_capacity_retry_interval=0)
        while not self.poll_ids:
            await asyncio.sleep(0.01)
        self.peek_max_tokens = 64
        await asyncio.wait_for(self.outcome_finished.wait(), 2)
        # Asked again under the same poll ID, so a lost offer cannot duplicate.
        self.assertEqual(set(self.poll_ids), {self.poll_ids[0]})

    async def test_a_held_worker_peeks_again_without_retry_interval(self):
        """A worker held for a starved request kept its stale grant through a
        whole long poll, then slept retry_interval before peeking again."""
        self.empty_polls = 3
        self.empty_reply = {"status": "empty", "held": True}
        await self._start(retry_interval=5)
        await asyncio.wait_for(self.outcome_finished.wait(), 2)

    async def test_a_poll_that_waited_out_wait_ms_does_not_also_sleep(self):
        """Every empty poll slept retry_interval, even one that had already
        waited wait_ms; requests arriving meanwhile went unclaimed."""
        self.empty_polls, self.empty_delay = 1, 0.2
        await self._start(retry_interval=5, poll_wait_ms=200)
        await asyncio.wait_for(self.outcome_finished.wait(), 2)

    async def test_a_long_poll_outlasting_control_timeout_is_not_a_timeout(self):
        """A poll_wait_ms above control_timeout timed out a router that was
        still legitimately holding the poll, counting it as unreachable."""
        self.empty_polls, self.empty_delay = 1, 1.3
        await self._start(poll_wait_ms=2000)
        await asyncio.wait_for(self.outcome_finished.wait(), 4)
        # The held poll was answered, not retried under the same poll ID.
        self.assertNotEqual(self.poll_ids[0], self.poll_ids[1])

    async def test_zero_wait_polls_back_off_on_empty(self):
        """With poll_wait_ms=0 an empty answer never counted as early, so the
        agent re-acquired at network RTT instead of every retry_interval."""
        self.empty_polls = 1000
        await self._start(retry_interval=0.2, poll_wait_ms=0)
        await asyncio.sleep(0.3)
        self.assertLessEqual(len(self.poll_ids), 3)

    async def test_claim_loops_share_one_scheduler_peek(self):
        """Every claim loop ran its own peek, multiplying scheduler round
        trips (each a TP all-reduce) by claim_concurrency."""
        self.peek_gate = asyncio.Event()
        await self._start(claim_concurrency=4)
        for _ in range(20):
            await asyncio.sleep(0)
        self.peek_gate.set()
        self.assertEqual(self.peek_calls, 1)

    async def test_a_router_refusing_claims_is_not_unreachable(self):
        """A 4xx counted as unreachable: an answering router that left DNS
        was retired, and every loop logged a traceback each retry_interval."""
        self.acquire_status = 401
        with self.assertLogs(
            "sglang.srt.managers.prefill_pull_agent", level="DEBUG"
        ) as logs:
            await self._start(
                router_unreachable_grace=0.05, rejected_retry_interval=0.2
            )
            await self.agent._drop_router(self.url)
            await asyncio.sleep(0.5)
        self.assertIn(self.url, self.agent._routers)
        # Backed off, not retried every retry_interval (0.01).
        self.assertLessEqual(len(self.poll_ids), 4)
        warnings = [r for r in logs.records if r.levelname == "WARNING"]
        self.assertEqual(len(warnings), 1)
        self.assertFalse(warnings[0].exc_info)

    async def test_large_successful_prefill_response_still_reports_success(self):
        """Logprobs or hidden states can make a 200 body exceed the outcome
        limit; relaying it turned a successful prefill into a 502."""
        self.local_status = 200
        self.local_response = b'{"meta_info": "' + b"x" * 1024 + b'"}'
        await self._start(max_response_bytes=64)
        await asyncio.wait_for(self.outcome_finished.wait(), 3)
        self.assertEqual(self.outcomes[0]["status_code"], 200)
        self.assertEqual(self.outcomes[0]["body"], "{}")

    async def test_offers_from_several_routers_respect_max_inflight(self):
        """Every router's loop passes the pre-poll check while its poll is open;
        admitting each returned offer exceeded max_inflight."""
        release = asyncio.Event()
        rejected = []

        async def other(request):
            body = await request.json()
            action = request.match_info["action"]
            if action == "acquire":
                if body["max_tokens"] == 0:
                    return web.json_response({"status": "empty"})
                if rejected:
                    await asyncio.sleep(30)
                await release.wait()
                return web.json_response(
                    {
                        "status": "offer",
                        "assignment_id": "assignment-b",
                        "request_id": "other-rid",
                        "path": "/generate",
                        "input_tokens": 3,
                        "body": {"input_ids": [1, 2, 3]},
                        "expires_in_ms": 30000,
                    }
                )
            if action == "reject":
                rejected.append(body)
            return web.json_response({"status": "expired"})

        app = web.Application()
        app.router.add_post("/internal/pull/{action}", other)
        runner = web.AppRunner(app, shutdown_timeout=0.1)
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        other_url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        self.delay_intake = True
        await self._start(max_inflight=1, other_routers=(other_url,))
        await asyncio.wait_for(self.intake_started.wait(), 3)
        release.set()
        async with asyncio.timeout(3):
            while not rejected:
                await asyncio.sleep(0.01)
        self.assertEqual([r["assignment_id"] for r in rejected], ["assignment-b"])
        self.assertNotIn("hold_remaining_ms", rejected[0])
        self.assertEqual(list(self.agent._assignments), ["assignment-a"])

    async def test_a_successful_assignment_sends_no_release(self):
        """Each release is a scheduler IPC plus a TP collective. A 2xx prefill
        already consumed its grant, yet still sent one (once sent up to three)."""
        self.local_status = 200
        self.local_response = b"{}"
        await self._start()
        await asyncio.wait_for(self.outcome_finished.wait(), 3)
        async with asyncio.timeout(3):
            while self.agent._assignments:
                await asyncio.sleep(0.005)
        self.assertEqual(self.release_calls, 0)

    async def test_a_failed_assignment_releases_its_grant_once(self):
        """A non-2xx intake may not have consumed its grant, so it must still be
        revoked, exactly once."""
        await self._start()
        await asyncio.wait_for(self.outcome_finished.wait(), 3)
        async with asyncio.timeout(3):
            while self.agent._assignments:
                await asyncio.sleep(0.005)
        self.assertEqual(self.release_calls, 1)

    async def test_local_redirect_cannot_replay_or_orphan_a_bound_grant(self):
        """Following a local redirect replayed the POST and left the grant
        bound when the target returned success without consuming it."""
        self.local_status = 307
        await self._start()
        await asyncio.wait_for(self.outcome_finished.wait(), 3)
        self.assertEqual(len(self.execution_bodies), 1)
        self.assertEqual(self.outcomes[0]["status_code"], 502)
        self.assertEqual(list(self.reservations.values()), ["revoked"])
        self.assertEqual(self.release_calls, 1)

    async def test_shutdown_releases_a_running_assignment_once(self):
        """Shutdown released a running assignment's grant again after its own
        cleanup had already done so: another scheduler IPC and TP collective."""
        self.delay_intake = True
        await self._start()
        await asyncio.wait_for(self.intake_started.wait(), 3)
        await self.agent.close()
        self.assertEqual(self.release_calls, 1)

    async def test_shutdown_does_not_release_an_assignment_that_ended_meanwhile(self):
        """Close listed the assignments, awaited the claim loops' shutdown, then
        read which had started: one ending in between was on the list but no
        longer started, so its grant was released a second time."""
        self.delay_intake = True
        await self._start()
        await asyncio.wait_for(self.intake_started.wait(), 3)
        stop_claims = self.agent._stop_claims

        async def finish_the_assignment_then_stop(**kwargs):
            self.intake_continue.set()
            async with asyncio.timeout(3):
                while self.agent._assignments:
                    await asyncio.sleep(0.005)
            await stop_claims(**kwargs)

        self.agent._stop_claims = finish_the_assignment_then_stop
        await self.agent.close()
        self.assertEqual(self.release_calls, 1)

    async def test_an_outcome_retry_does_not_hold_a_request_slot(self):
        """An assignment retrying an unacknowledged outcome kept its request
        slot, so a router slow to acknowledge outcomes cut concurrency."""
        other_polls = []

        async def other(request):
            body = await request.json()
            action = request.match_info["action"]
            if action != "acquire":
                return web.json_response({"status": "committed"})
            if body["max_tokens"] == 0:
                return web.json_response({"status": "empty"})
            other_polls.append(body["poll_id"])
            if len(other_polls) == 1:
                # Offered only once assignment-a is reporting, so the agent
                # holds one reporting and one executing assignment.
                await self.outcome_attempted.wait()
                return self._offer("assignment-b", "other-rid")
            await asyncio.sleep(30)
            return web.json_response({"status": "empty"})

        other_url = await self._serve_router(other)
        self.fail_outcome = True
        self.blocked_rids.add("other-rid")
        await self._start(max_inflight=2, other_routers=(other_url,))
        async with asyncio.timeout(3):
            while len(other_polls) < 2:
                await asyncio.sleep(0.005)
        self.assertEqual(
            sorted(self.agent._assignments), ["assignment-a", "assignment-b"]
        )

    async def test_short_hold_expires_while_owner_long_polls(self):
        """Another router must get a backfill turn before the next hold."""
        self.empty_reply = {"status": "empty", "held": True, "hold_remaining_ms": 100}
        self.empty_polls = 1
        self.offer_continue.clear()
        other_url, outcomes = await self._serve_healthy_router(self.offer_started)
        await self._start(held_pause=10.0, other_routers=(other_url,))
        await asyncio.wait_for(self.offer_started.wait(), 3)
        async with asyncio.timeout(1):
            while not outcomes:
                await asyncio.sleep(0.005)
        self.assertEqual(self.executed, ["other-rid"])
        self.assertFalse(self.offer_continue.is_set())

    async def test_lost_acquire_response_does_not_extend_backfill(self):
        """Retries must reuse the poll ID while reducing the remaining time
        advertised to a peer that may already have processed the first poll."""
        polls = []

        async def peer(request):
            polls.append(await request.json())
            if len(polls) == 1:
                await asyncio.sleep(0.02)
                request.transport.close()
            return web.json_response({"status": "empty"})

        peer_url = await self._serve_router(peer)
        await self._start(ready=lambda: False)
        self.agent._note_hold(
            self.url, {"held": True, "hold_remaining_ms": 0, "hold_window_ms": 5000}
        )
        await self.agent._acquire_once(peer_url, {"poll_id": "same", "wait_ms": 10000})
        self.assertEqual([p["poll_id"] for p in polls], ["same", "same"])
        first, retry = (p["backfill_remaining_ms"] for p in polls)
        self.assertTrue(0 < retry < first <= 5000)

    async def test_staggered_router_holds_leave_a_worker_backfill_window(self):
        """A second router renewed its hold as the first ended, so a third
        router's fitting offer was rejected on every turn."""
        self.empty_polls = 1
        self.empty_reply = {
            "status": "empty",
            "held": True,
            "hold_remaining_ms": 40,
            "hold_window_ms": 5000,
        }
        # The first router parks its next poll after the remaining 40 ms.
        self.offer_continue.clear()
        second_holding = asyncio.Event()
        polls = 0

        async def second(request):
            nonlocal polls
            if not (await request.json())["max_tokens"]:
                return web.json_response({"status": "empty"})
            await self.offer_started.wait()
            polls += 1
            if polls == 2:
                # Its first hold has reached the agent. Let the third router
                # return an offer while this one continues renewing.
                second_holding.set()
            return web.json_response({**self.empty_reply, "hold_remaining_ms": 4500})

        second_url = await self._serve_router(second)
        third_url, outcomes = await self._serve_healthy_router(second_holding)
        await self._start(other_routers=(second_url, third_url))
        async with asyncio.timeout(2):
            while not outcomes:
                await asyncio.sleep(0.005)
        self.assertEqual(self.executed, ["other-rid"])
        self.assertFalse(self.offer_continue.is_set())

    async def test_a_hold_from_one_router_pauses_claims_from_the_others(self):
        """A router holding this worker for a starved request only paused its
        own claims; the other routers kept taking the room it waited for."""
        self.empty_reply = {"status": "empty", "held": True}
        self.empty_polls = 10**6
        other_polls = []
        rejected = []

        async def other(request):
            body = await request.json()
            action = request.match_info["action"]
            if action == "reject":
                rejected.append(body)
                if len(rejected) == 1:
                    # The retry to the owner must not restart the hold.
                    return web.json_response(
                        {"status": "expired", "router_instance_id": "another"}
                    )
                return web.json_response({"status": "expired"})
            if action != "acquire" or body["max_tokens"] == 0:
                return web.json_response({"status": "empty"})
            other_polls.append(body["poll_id"])
            if len(other_polls) == 1:
                # An offer from a poll opened before the hold began.
                while not self.agent._held_until:
                    await asyncio.sleep(0.005)
                return self._offer("assignment-b", "other-rid")
            await asyncio.sleep(0.01)
            return web.json_response({"status": "empty"})

        other_url = await self._serve_router(other)
        await self._start(max_inflight=2, other_routers=(other_url,))
        async with asyncio.timeout(3):
            while len(rejected) < 2:
                await asyncio.sleep(0.005)
        self.assertEqual([r["assignment_id"] for r in rejected], ["assignment-b"] * 2)
        first, retry = (r["hold_remaining_ms"] for r in rejected)
        self.assertTrue(0 < retry < first <= 1000)
        await asyncio.sleep(0.2)
        self.assertEqual(len(other_polls), 1)
        self.assertNotIn("other-rid", self.executed)
        # Once the hold ends, the other router is claimed from again.
        self.empty_polls = 0
        async with asyncio.timeout(3):
            while len(other_polls) < 2:
                await asyncio.sleep(0.005)

    async def test_a_holding_routers_offer_is_admitted_while_another_holds(self):
        """The agent cleared a router's own hold on its offer before admitting
        it, so with a second router holding, the first one's executable offer
        was rejected and both starved requests waited."""
        self.empty_reply = {"status": "empty", "held": True}
        self.empty_polls = 10**6

        async def holder(request):
            if request.match_info["action"] == "acquire":
                return web.json_response({"status": "empty", "held": True})
            return web.json_response({"status": "expired"})

        holder_url = await self._serve_router(holder)
        await self._start(max_inflight=2, other_routers=(holder_url,))
        async with asyncio.timeout(3):
            while len(self.agent._held_until) < 2:
                await asyncio.sleep(0.005)
        # The main router's next poll offers the request it was holding for.
        self.empty_polls = 0
        await asyncio.wait_for(self.outcome_finished.wait(), 3)
        self.assertEqual(self.executed, ["router-engine-rid"])
        self.assertFalse(self.assignment_rejected.is_set())

    async def _serve_healthy_router(self, offered_after: asyncio.Event):
        # Offers one request once `offered_after` is set and acknowledges its
        # outcome; returns the URL and the outcomes it received.
        outcomes = []

        async def healthy(request):
            body = await request.json()
            action = request.match_info["action"]
            if action == "acquire":
                if body["max_tokens"] == 0 or outcomes:
                    return web.json_response({"status": "empty"})
                await offered_after.wait()
                return self._offer("assignment-b", "other-rid")
            if action == "outcome":
                outcomes.append(body)
                return web.json_response({"status": "completed"})
            return web.json_response({"status": "committed"})

        return await self._serve_router(healthy), outcomes

    async def test_one_routers_outcome_backlog_does_not_block_another(self):
        """The outcome backlog was capped across routers: with max_inflight=1,
        one router failing to acknowledge an outcome rejected every offer from
        the healthy routers too."""
        self.fail_outcome = True
        healthy_url, outcomes = await self._serve_healthy_router(self.outcome_attempted)
        await self._start(max_inflight=1, other_routers=(healthy_url,))
        async with asyncio.timeout(3):
            while not outcomes:
                await asyncio.sleep(0.005)
        self.assertIn("other-rid", self.executed)

    async def test_a_failed_execution_frees_its_slot_while_reporting(self):
        """Only the normal path freed the request slot before reporting: after
        an execution error, the outcome retries kept the worker full."""
        self.fail_outcome = True
        self.offer_continue.clear()
        healthy_url, outcomes = await self._serve_healthy_router(self.outcome_attempted)
        await self._start(max_inflight=1, other_routers=(healthy_url,))
        execute = self.agent._execute

        async def fail_the_first(body, headers):
            if body["rid"] == "router-engine-rid":
                raise RuntimeError("local /generate failed")
            return await execute(body, headers)

        self.agent._execute = fail_the_first
        self.offer_continue.set()
        async with asyncio.timeout(3):
            while not outcomes:
                await asyncio.sleep(0.005)
        self.assertEqual(self.outcomes[0]["status_code"], 502)
        self.assertEqual(outcomes[0]["assignment_id"], "assignment-b")

    async def test_finished_execution_wins_a_tie_with_the_monitor(self):
        """When /generate returns in the same round the monitor gives up, the
        monitor branch won: a successful prefill was aborted and reported 499."""
        self.local_status = 200
        self.local_response = b"{}"
        tie = asyncio.Event()

        async def execute(body, headers):
            await tie.wait()
            return 200, "{}"

        async def monitor(router, identity):
            await tie.wait()

        await self._start()
        self.agent._execute = execute
        self.agent._monitor = monitor
        await asyncio.wait_for(self._wait_committed(), 3)
        tie.set()
        await asyncio.wait_for(self.outcome_finished.wait(), 3)
        self.assertEqual(self.outcomes[0]["status_code"], 200)
        self.assertFalse(self.aborted.is_set())

    async def _wait_committed(self):
        while self.state != "committed":
            await asyncio.sleep(0.005)

    async def test_dual_stack_router_name_is_one_router(self):
        """A name with A and AAAA records (localhost, dual-stack pods) counted
        each router twice and doubled its claim loops."""
        import socket

        agent = PrefillPullAgent(
            PrefillPullAgentConfig(
                router_urls=("http://routers.example:8000",),
                worker_url="http://registered-prefill:30000",
                local_url=self.url,
                max_inflight=1,
            ),
            budget=self._budget,
            abort=self._abort,
            ready=lambda: False,
        )

        async def getaddrinfo(host, port, **kwargs):
            return [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.1", port)),
                (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("fd00::1", port, 0, 0)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.2", port)),
            ]

        loop = asyncio.get_running_loop()
        original = loop.getaddrinfo
        loop.getaddrinfo = getaddrinfo
        try:
            routers = await agent._resolve("http://routers.example:8000")
        finally:
            loop.getaddrinfo = original
        self.assertEqual(routers, {"http://10.0.0.1:8000", "http://10.0.0.2:8000"})

    async def test_invalid_utf8_cannot_expand_beyond_outcome_limit(self):
        """Decoding replacement bytes must not create an unreportable outcome."""
        self.local_response = b"\xff" * 32
        with self.assertLogs("sglang.srt.managers.prefill_pull_agent", level="WARNING"):
            await self._start(max_response_bytes=64)
            await asyncio.wait_for(self.outcome_finished.wait(), 3)
        self.assertEqual(self.executed, ["router-engine-rid"])
        self.assertEqual(self.outcomes[0]["status_code"], 502)
        self.assertLessEqual(len(self.outcomes[0]["body"].encode("utf-8")), 64)

    async def test_retry_empty_does_not_sleep_retry_interval(self):
        """An undone claim before publish returned plain empty and stalled the
        loop for retry_interval instead of polling again after a brief backoff."""
        self.empty_polls = 3
        self.empty_reply = {"status": "empty", "retry": True}
        await self._start(retry_interval=5, no_capacity_retry_interval=0.01)
        await asyncio.wait_for(self.outcome_finished.wait(), 2)

    async def test_consecutive_retry_empties_back_off_to_retry_interval(self):
        """A decode at its admission limit undoes every claim; answering each
        retry after no_capacity_retry_interval re-claimed the same request
        about every 50 ms instead of every retry_interval."""
        self.empty_polls = 1000
        self.empty_reply = {"status": "empty", "retry": True}
        await self._start(retry_interval=0.2, no_capacity_retry_interval=0.01)
        await asyncio.sleep(0.6)
        # Doubling from 0.01 s reaches 0.2 s by the sixth retry: about 7 polls,
        # where a fixed 0.01 s backoff made dozens.
        self.assertLessEqual(len(self.poll_ids), 10)

    async def test_pending_bind_tokens_subtracted_from_cached_peek_and_invalidated_after_bind(
        self,
    ):
        """Offers admitted before reserve_and_bind were invisible to sibling
        polls sharing the cached peek, so concurrent loops advertised the same
        unbound headroom and raced on bind."""
        # Only the manually admitted offer below should compete for the peek.
        self.offer_continue.clear()
        bind_entered = asyncio.Event()
        bind_release = asyncio.Event()
        original_budget = self._budget

        async def gated_budget(*, action, reservation_id, **kwargs):
            if action == "reserve_and_bind":
                bind_entered.set()
                await bind_release.wait()
            return await original_budget(
                action=action, reservation_id=reservation_id, **kwargs
            )

        self.peek_max_tokens = 100
        self.agent = PrefillPullAgent(
            PrefillPullAgentConfig(
                router_urls=(self.url,),
                worker_url="http://registered-prefill:30000",
                local_url=self.url,
                max_inflight=2,
                claim_concurrency=1,
                api_key="local-key",
                router_api_key="router-key",
                retry_interval=0.01,
                no_capacity_retry_interval=5.0,
                status_interval=0.01,
                control_timeout=1,
            ),
            budget=gated_budget,
            abort=self._abort,
            ready=lambda: True,
        )
        await self.agent.start()
        # Prime the shared peek cache, then admit an offer that blocks in bind.
        first_poll = await self.agent._next_poll(self.url)
        self.assertEqual(first_poll["max_tokens"], 100)
        peeks_before = self.peek_calls
        await self.agent._admit_offer(
            self.url,
            "res-1",
            {
                "status": "offer",
                "assignment_id": "pending-1",
                "request_id": "rid-1",
                "path": "/generate",
                "input_tokens": 40,
                "body": {"input_ids": [1] * 40, "bootstrap_room": 123},
                "expires_in_ms": 30000,
            },
        )
        await asyncio.wait_for(bind_entered.wait(), 2)
        # While bind is in flight, a sibling poll reuses the cached peek minus 40.
        sibling_poll = await self.agent._next_poll(self.url)
        self.assertEqual(self.peek_calls, peeks_before)
        self.assertEqual(sibling_poll["max_tokens"], 60)

        # After bind completes, the cached peek is invalidated so the next poll
        # queries the scheduler again instead of serving the pre-bind cache.
        self.peek_max_tokens = 55
        bind_release.set()
        async with asyncio.timeout(2):
            while "pending-1" in self.agent._pending_bind_tokens:
                await asyncio.sleep(0.005)
        after_bind_poll = await self.agent._next_poll(self.url)
        self.assertGreater(self.peek_calls, peeks_before)
        self.assertEqual(after_bind_poll["max_tokens"], 55)

    async def test_pending_bind_deducts_work_tokens_and_blocks_oversized_across_routers(
        self,
    ):
        """A sibling poll across routers must deduct pending bind tokens from
        max_work_tokens (not only KV) and drop allow_oversized_work so concurrent
        routers cannot bypass the compute watermark."""
        self.offer_continue.clear()
        bind_entered = asyncio.Event()
        bind_release = asyncio.Event()

        async def gated_budget(*, action, reservation_id, **kwargs):
            if action == "peek":
                self.peek_calls += 1
                return {
                    "success": True,
                    "data": {
                        "max_tokens": 10000,
                        "max_work_tokens": 64,
                        "allow_oversized_work": True,
                        "max_requests": 4,
                    },
                }
            if action == "reserve_and_bind":
                bind_entered.set()
                await bind_release.wait()
                return {"success": False, "error": "no_capacity"}
            return await self._budget(
                action=action, reservation_id=reservation_id, **kwargs
            )

        self.agent = PrefillPullAgent(
            PrefillPullAgentConfig(
                router_urls=(self.url,),
                worker_url="http://registered-prefill:30000",
                local_url=self.url,
                max_inflight=4,
                claim_concurrency=1,
                api_key="local-key",
                router_api_key="router-key",
                retry_interval=0.01,
                no_capacity_retry_interval=5.0,
                status_interval=0.01,
                control_timeout=1,
            ),
            budget=gated_budget,
            abort=self._abort,
            ready=lambda: True,
        )
        await self.agent.start()
        first_poll = await self.agent._next_poll(self.url)
        self.assertEqual(first_poll["max_tokens"], 10000)
        self.assertEqual(first_poll["max_work_tokens"], 64)
        self.assertTrue(first_poll["allow_oversized_work"])

        # Admit a 40-token offer: sibling sees 24 work tokens and cannot claim oversized.
        await self.agent._admit_offer(
            self.url,
            "res-1",
            {
                "status": "offer",
                "assignment_id": "pending-1",
                "request_id": "rid-1",
                "path": "/generate",
                "input_tokens": 40,
                "body": {"input_ids": [1] * 40, "bootstrap_room": 123},
                "expires_in_ms": 30000,
            },
        )
        await asyncio.wait_for(bind_entered.wait(), 2)
        sibling = await self.agent._next_poll("http://other-router:8000")
        self.assertEqual(sibling["max_work_tokens"], 24)
        self.assertFalse(sibling["allow_oversized_work"])

        # Admit another 24-token offer: effective work tokens hits 0 -> back off, no poll.
        self.agent._pending_bind_tokens["pending-2"] = 24
        exhausted = await self.agent._next_poll("http://other-router:8000")
        self.assertIsInstance(exhausted, float)
        self.agent._pending_bind_tokens.pop("pending-2", None)
        bind_release.set()

    async def test_notify_capacity_ready_wakes_poll_refresh_without_waiting_interval(
        self,
    ):
        """Scheduler capacity recovery wakes both a no-capacity waiter and an
        open long poll without waiting for poll_refresh_interval (500ms)."""
        room = {
            "max_tokens": 1000,
            "max_work_tokens": 10,
            "allow_oversized_work": False,
            "max_requests": 4,
        }

        async def dynamic_budget(*, action, reservation_id, **kwargs):
            if action == "peek":
                self.peek_calls += 1
                return {"success": True, "data": dict(room)}
            return await self._budget(
                action=action, reservation_id=reservation_id, **kwargs
            )

        self.agent = PrefillPullAgent(
            PrefillPullAgentConfig(
                router_urls=(self.url,),
                worker_url="http://registered-prefill:30000",
                local_url=self.url,
                max_inflight=4,
                claim_concurrency=1,
                api_key="local-key",
                router_api_key="router-key",
                retry_interval=10.0,
                no_capacity_retry_interval=10.0,
                poll_refresh_interval=10.0,
                status_interval=0.01,
                control_timeout=1,
            ),
            budget=dynamic_budget,
            abort=self._abort,
            ready=lambda: True,
        )
        # Prime cache with busy room, then start _room_grows waiting on 10s interval.
        await self.agent._peek()
        grow_task = asyncio.create_task(self.agent._room_grows(1000, 10, False))
        await asyncio.sleep(0.01)
        self.assertFalse(grow_task.done())

        # Scheduler frees compute queue (oversized becomes allowed) and notifies.
        room["max_work_tokens"] = 64
        room["allow_oversized_work"] = True
        self.agent.notify_capacity_ready()
        result = await asyncio.wait_for(grow_task, 1.0)
        self.assertEqual(result, (1000, 64, True))


if __name__ == "__main__":
    unittest.main()
