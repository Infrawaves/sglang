"""Unit tests for the shared theoretical 2-hour prompt-cache ledger.

The Redis script tests need a disposable Redis >= 6.2 (they FLUSHDB it):
    SGLANG_TEST_REDIS_URL=redis://127.0.0.1:6379/15 python -m pytest <this file>
"""

import asyncio
import importlib.util
import os
import random
import unittest
from array import array
from unittest.mock import patch

from sglang.srt.cache_accounting import gt
from sglang.srt.cache_accounting.gt import (
    GT_KEY_PREFIX,
    GT_WINDOW_MS,
    CacheGtAccountant,
    CacheGtError,
    GtResult,
    RedisGtStore,
    build_gt_keys,
    chain_page_digests,
    format_gt_header,
)
from sglang.srt.cache_accounting.page_cache import (
    _DOMAIN,
    CacheMediaSpan,
    _text,
    build_page_cache_plan,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

NS = '{"deployment":"test","model":"m"}'
_REDIS_URL = os.environ.get("SGLANG_TEST_REDIS_URL")
_HAS_REDIS = importlib.util.find_spec("redis") is not None


def _random_case(rng):
    length = rng.choice([0, 1, 255, 256, 257, 511, 512, 1000, 3000])
    ids = [rng.randrange(0, 1 << 32) for _ in range(length)]
    spans = []
    position = 0
    while length and rng.random() < 0.7:
        start = position + rng.randrange(0, 600)
        if start >= length:
            break
        end = min(length, start + rng.choice([1, 2, 63, 256, 300, 700]))
        pad = -rng.randrange(1, 1 << 40)  # media pad ids may lie outside uint32
        for index in range(start, end):
            ids[index] = pad
        spans.append(CacheMediaSpan(start, end, "%064x" % rng.getrandbits(256)))
        position = end + rng.choice([0, 1, 300])
    return ids, spans


class TestChainDigests(CustomTestCase):
    def test_page_digests_match_the_ledger_encoding(self):
        """The page-wise chain is byte-identical to build_page_cache_plan."""
        rng = random.Random(7)
        identity = _text("cache_user_id", "user") + _text("namespace", NS)
        for case in range(300):
            ids, spans = _random_case(rng)
            with self.subTest(case=case, length=len(ids), spans=len(spans)):
                plan = build_page_cache_plan(
                    ids, "user", NS, 256, 300, media_spans=spans
                )
                expected = [key.rsplit(":", 1)[1] for key in plan.page_keys]
                actual = chain_page_digests(ids, _DOMAIN, identity, spans)
                self.assertEqual([digest.hex() for digest in actual], expected)

    def test_keys_are_shared_by_users_and_separate_from_the_ledger(self):
        ids = list(range(1000))
        keys = build_gt_keys(ids, NS)
        self.assertEqual(len(keys), 3)
        for key in keys:
            self.assertTrue(key.startswith(GT_KEY_PREFIX))
            self.assertEqual(len(key), len(GT_KEY_PREFIX) + 16)
        self.assertEqual(build_gt_keys(ids, NS), keys)
        self.assertNotEqual(build_gt_keys(ids, NS + " "), keys)
        ledger = build_page_cache_plan(ids, "user", NS, 256, 300).page_keys
        ledger_prefixes = {bytes.fromhex(key.rsplit(":", 1)[1])[:16] for key in ledger}
        self.assertFalse({key[len(GT_KEY_PREFIX) :] for key in keys} & ledger_prefixes)

    def test_a_longer_prompt_extends_the_same_chain(self):
        ids = list(range(2000))
        self.assertEqual(build_gt_keys(ids, NS)[:3], build_gt_keys(ids[:900], NS))
        self.assertEqual(build_gt_keys(ids[:255], NS), ())

    def test_final_input_snapshot_matches_a_list(self):
        ids = list(range(600))
        for index in range(300, 340):
            ids[index] = -7
        spans = [CacheMediaSpan(300, 340, "ab" * 32)]
        self.assertEqual(
            build_gt_keys(array("q", ids), NS, spans), build_gt_keys(ids, NS, spans)
        )

    def test_media_identity_changes_blocks_from_its_page_on(self):
        ids = list(range(1024))
        for index in range(600, 700):
            ids[index] = -5
        first = build_gt_keys(ids, NS, [CacheMediaSpan(600, 700, "aa" * 32)])
        second = build_gt_keys(ids, NS, [CacheMediaSpan(600, 700, "bb" * 32)])
        self.assertEqual(first[:2], second[:2])
        self.assertTrue(all(a != b for a, b in zip(first[2:], second[2:])))

    def test_rejects_text_tokens_outside_uint32(self):
        for ids in ([-1] + [0] * 300, [1 << 32] + [0] * 300, [0] * 300 + [-1]):
            with self.subTest(first=ids[0], last=ids[-1]):
                with self.assertRaises(ValueError):
                    build_gt_keys(ids, NS)
        ids = [0] * 512
        ids[10] = -9
        self.assertEqual(
            len(build_gt_keys(ids, NS, [CacheMediaSpan(10, 11, "cd" * 32)])), 2
        )


class TestHeader(CustomTestCase):
    def test_header_values(self):
        ok = GtResult("ok", 1000, 768, 256, 512, 256).to_meta()
        self.assertEqual(
            format_gt_header(ok), "v=1;st=ok;p=1000;h=768;c=256;h1=512;m5=256"
        )
        for status in ("late", "err", "media", "skip"):
            self.assertEqual(
                format_gt_header(GtResult(status).to_meta()), f"v=1;st={status}"
            )
        for meta in (
            None,
            {},
            {"st": "bogus"},
            {"st": "ok", "p": 1},
            {"st": "ok", "p": -1, "h": 0, "c": 0, "h1": 0, "m5": 0},
            {"st": "ok", "p": True, "h": 0, "c": 0, "h1": 0, "m5": 0},
        ):
            with self.subTest(meta=meta):
                self.assertIsNone(format_gt_header(meta))


class _FakeStore:
    def __init__(self, result=None, delay=0.0, error=None, warm_error=None):
        self.result = result
        self.delay = delay
        self.error = error
        self.warm_error = warm_error
        self.calls = []
        self.warmups = 0
        self.closed = False

    async def warm_up(self):
        self.warmups += 1
        if self.warm_error is not None:
            raise self.warm_error

    async def account(self, keys, *, elapsed_ms):
        self.calls.append((tuple(keys), elapsed_ms))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return self.result(keys) if callable(self.result) else self.result

    async def aclose(self):
        self.closed = True


class _Metrics:
    def __init__(self):
        self.results = []
        self.redis = []
        self.late = 0

    def observe_result(self, result):
        self.results.append(result.status)

    def observe_redis(self, outcome, seconds):
        self.redis.append(outcome)

    def observe_late(self):
        self.late += 1


def _all_hit(keys):
    return (len(keys), len(keys), 0, len(keys), len(keys))


class TestAccountant(CustomTestCase):
    def _run(self, coro):
        return asyncio.run(coro)

    async def _text_request(self, accountant, length, arrival=None):
        request = accountant.track(
            arrival=arrival, supported=True, multimodal=False, namespace=NS
        )
        accountant.prepare_text(request, array("q", range(length)))
        return request

    async def _decide(self, accountant, request, prompt_tokens, **start):
        accountant.start(
            request,
            prompt_tokens=prompt_tokens,
            completion_tokens=start.pop("completion_tokens", 1),
            finish_reason=start.pop("finish_reason", None),
            **start,
        )
        meta = {}
        await accountant.attach(request, meta)
        return meta.get("cache_gt")

    def test_ok_result_reaches_the_first_output(self):
        async def case():
            store = _FakeStore(result=lambda keys: (len(keys), 3, 1, 2, 1))
            metrics = _Metrics()
            accountant = CacheGtAccountant(store, wait_seconds=1.0, metrics=metrics)
            request = await self._text_request(accountant, 1100, gt._clock() - 3.0)
            self.assertEqual(
                await self._decide(accountant, request, 1100),
                {"st": "ok", "p": 1100, "h": 768, "c": 256, "h1": 512, "m5": 256},
            )
            keys, elapsed_ms = store.calls[0]
            self.assertEqual(keys, build_gt_keys(list(range(1100)), NS))
            self.assertGreaterEqual(elapsed_ms, 3000)
            self.assertLess(elapsed_ms, 60000)
            self.assertIsNone(request.keys_task, "keys are released with the decision")
            self.assertEqual((metrics.results, metrics.redis), (["ok"], ["success"]))

        self._run(case())

    def test_elapsed_time_is_capped_at_the_window(self):
        async def case():
            store = _FakeStore(result=_all_hit)
            accountant = CacheGtAccountant(store, wait_seconds=1.0)
            # A native /generate client can supply received_time itself.
            request = await self._text_request(
                accountant, 512, arrival=gt._clock() - 3 * 3600
            )
            await self._decide(accountant, request, 512)
            self.assertEqual(store.calls[0][1], GT_WINDOW_MS)

        self._run(case())

    def test_late_result_is_bounded_and_later_outputs_get_it(self):
        async def case():
            release = asyncio.Event()

            class BlockingStore(_FakeStore):
                async def account(self, keys, *, elapsed_ms):
                    self.calls.append((tuple(keys), elapsed_ms))
                    await release.wait()
                    return _all_hit(keys)

            metrics = _Metrics()
            accountant = CacheGtAccountant(
                BlockingStore(), wait_seconds=0.05, metrics=metrics
            )
            request = await self._text_request(accountant, 512)
            accountant.start(
                request, prompt_tokens=512, completion_tokens=1, finish_reason=None
            )
            first = {}
            # Redis has not answered: the wait must end on its own (a hang fails).
            await asyncio.wait_for(accountant.attach(request, first), timeout=5)
            self.assertEqual(first["cache_gt"], {"st": "late"})
            self.assertFalse(request.task.done(), "the decision is not cancelled")
            second = {}
            with patch.object(
                gt.asyncio, "wait_for", side_effect=AssertionError("waited twice")
            ):
                await accountant.attach(request, second)
            self.assertEqual(second["cache_gt"], {"st": "late"})
            release.set()
            await request.task
            final = {}
            await accountant.attach(request, final)
            self.assertEqual(final["cache_gt"]["st"], "ok")
            self.assertEqual((metrics.results, metrics.late), (["ok"], 1))

        self._run(case())

    def test_only_the_first_successful_output_starts_one_decision(self):
        async def case():
            store = _FakeStore(result=_all_hit)
            accountant = CacheGtAccountant(store, wait_seconds=1.0)
            request = await self._text_request(accountant, 300)
            accountant.start(
                request, prompt_tokens=300, completion_tokens=0, finish_reason=None
            )
            accountant.start(
                request,
                prompt_tokens=300,
                completion_tokens=1,
                finish_reason={"type": "abort"},
            )
            self.assertIsNone(request.task)
            unstarted = {}
            await accountant.attach(request, unstarted)
            self.assertEqual(unstarted, {})
            accountant.start(
                request,
                prompt_tokens=300,
                completion_tokens=0,
                finish_reason={"type": "stop", "stop_excluded": True},
            )
            self.assertEqual(
                (await self._decide(accountant, request, 300, completion_tokens=5))[
                    "st"
                ],
                "ok",
            )
            self.assertEqual(len(store.calls), 1)

        self._run(case())

    def test_unsupported_requests_report_skip_without_redis(self):
        async def case():
            store = _FakeStore(result=_all_hit)
            metrics = _Metrics()
            accountant = CacheGtAccountant(store, wait_seconds=1.0, metrics=metrics)
            unsupported = accountant.track(
                arrival=None, supported=False, multimodal=False, namespace=NS
            )
            accountant.prepare_text(unsupported, array("q", range(600)))
            no_input_ids = accountant.track(
                arrival=None, supported=True, multimodal=False, namespace=NS
            )
            accountant.prepare_text(no_input_ids, None)
            for request in (unsupported, no_input_ids):
                self.assertIsNone(request.keys_task)
                self.assertEqual(
                    await self._decide(accountant, request, 600), {"st": "skip"}
                )
            self.assertEqual((store.calls, metrics.results), ([], ["skip", "skip"]))

        self._run(case())

    def test_invalid_or_mismatched_plans_report_err_without_redis(self):
        async def case():
            store = _FakeStore(result=_all_hit)
            accountant = CacheGtAccountant(store, wait_seconds=1.0)
            invalid = accountant.track(
                arrival=None, supported=True, multimodal=False, namespace=NS
            )
            accountant.prepare_text(invalid, [-1] * 300)
            mismatched = await self._text_request(accountant, 600)
            for request, prompt_tokens in ((invalid, 300), (mismatched, 900)):
                self.assertEqual(
                    await self._decide(accountant, request, prompt_tokens),
                    {"st": "err"},
                )
            self.assertEqual(store.calls, [])

        self._run(case())

    def test_redis_failure_reports_err_and_pauses(self):
        async def case():
            store = _FakeStore(error=CacheGtError("ConnectionError"))
            metrics = _Metrics()
            accountant = CacheGtAccountant(store, wait_seconds=1.0, metrics=metrics)
            for _ in range(2):
                request = await self._text_request(accountant, 512)
                self.assertEqual(
                    await self._decide(accountant, request, 512), {"st": "err"}
                )
            self.assertEqual(len(store.calls), 1)
            self.assertEqual(metrics.redis, ["error"])

        self._run(case())

    def test_first_request_warms_up_the_store_once(self):
        async def case():
            store = _FakeStore(result=_all_hit)
            accountant = CacheGtAccountant(store, wait_seconds=1.0)
            for _ in range(3):
                request = await self._text_request(accountant, 512)
                self.assertEqual(
                    (await self._decide(accountant, request, 512))["st"], "ok"
                )
            self.assertEqual(store.warmups, 1)

        self._run(case())

    def test_redis_failure_warms_up_again_after_the_pause(self):
        """The store may have dropped its client; reconnect before deciding."""
        now = [1000.0]

        async def case():
            store = _FakeStore(error=CacheGtError("ReadOnlyError"))
            accountant = CacheGtAccountant(store, wait_seconds=1.0)
            request = await self._text_request(accountant, 512)
            self.assertEqual(
                await self._decide(accountant, request, 512), {"st": "err"}
            )
            now[0] += 1  # still paused: neither a warm-up nor a Redis call
            request = await self._text_request(accountant, 512)
            self.assertEqual(
                await self._decide(accountant, request, 512), {"st": "err"}
            )
            self.assertEqual((store.warmups, len(store.calls)), (1, 1))
            store.error, store.result = None, _all_hit
            now[0] += 5
            request = await self._text_request(accountant, 512)
            self.assertEqual((await self._decide(accountant, request, 512))["st"], "ok")
            self.assertEqual(store.warmups, 2)

        with patch.object(gt, "_clock", lambda: now[0]):
            self._run(case())

    def test_failed_warm_up_pauses_and_is_retried_after_the_pause(self):
        now = [1000.0]

        async def case():
            store = _FakeStore(
                result=_all_hit, warm_error=CacheGtError("TimeoutError")
            )
            metrics = _Metrics()
            accountant = CacheGtAccountant(store, wait_seconds=1.0, metrics=metrics)
            with self.assertLogs(gt.logger, level="WARNING") as logs:
                request = await self._text_request(accountant, 512)
                await asyncio.sleep(0)
            self.assertIn("Cache GT Redis warm-up failed", logs.output[0])
            self.assertEqual(
                await self._decide(accountant, request, 512), {"st": "err"}
            )
            self.assertEqual((store.calls, metrics.redis), ([], []))
            store.warm_error = None
            now[0] += 5
            request = await self._text_request(accountant, 512)
            self.assertEqual((await self._decide(accountant, request, 512))["st"], "ok")
            self.assertEqual(store.warmups, 2)

        with patch.object(gt, "_clock", lambda: now[0]):
            self._run(case())

    def test_prompts_shorter_than_a_block_need_no_redis(self):
        async def case():
            store = _FakeStore(error=CacheGtError("ConnectionError"))
            metrics = _Metrics()
            accountant = CacheGtAccountant(store, wait_seconds=1.0, metrics=metrics)
            paused = await self._text_request(accountant, 512)
            self.assertEqual(await self._decide(accountant, paused, 512), {"st": "err"})
            short = await self._text_request(accountant, 100)
            self.assertEqual(
                await self._decide(accountant, short, 100),
                {"st": "ok", "p": 100, "h": 0, "c": 0, "h1": 0, "m5": 0},
            )
            self.assertEqual((len(store.calls), metrics.redis), (1, ["error"]))

        self._run(case())

    def test_unexpected_store_errors_never_fail_the_response(self):
        async def case():
            store = _FakeStore(error=RuntimeError("unexpected"))
            accountant = CacheGtAccountant(store, wait_seconds=1.0)
            request = await self._text_request(accountant, 512)
            result = await self._decide(accountant, request, 512)
            self.assertEqual(result, {"st": "err"})

        self._run(case())

    def test_multimodal_keys_come_from_the_final_input(self):
        async def case():
            store = _FakeStore(result=_all_hit)
            accountant = CacheGtAccountant(store, wait_seconds=1.0)
            ids = list(range(700))
            for index in range(100, 400):
                ids[index] = -3
            spans = [(100, 400, "ef" * 32)]
            snapshot = {"input_ids": array("q", ids), "media_spans": spans}
            request = accountant.track(
                arrival=None, supported=True, multimodal=True, namespace=NS
            )
            self.assertTrue(request.needs_input_metadata)
            accountant.prepare_text(request, [1, 2, 3])
            self.assertIsNone(request.keys_task)
            result = await self._decide(
                accountant, request, 700, input_metadata=snapshot
            )
            self.assertEqual(result["st"], "ok")
            self.assertEqual(
                store.calls[0][0], build_gt_keys(ids, NS, [CacheMediaSpan(*spans[0])])
            )
            for bad in (
                None,
                {"error": "invalid_multimodal_metadata"},
                {"input_ids": array("q", ids), "media_spans": []},
                {"input_ids": array("q", ids[:-1]), "media_spans": spans},
            ):
                with self.subTest(snapshot=bad):
                    request = accountant.track(
                        arrival=None, supported=True, multimodal=True, namespace=NS
                    )
                    self.assertEqual(
                        await self._decide(
                            accountant, request, 700, input_metadata=bad
                        ),
                        {"st": "media"},
                    )
            self.assertEqual(len(store.calls), 1)

        self._run(case())

    def test_close_waits_for_decisions_and_stops_new_ones(self):
        async def case():
            store = _FakeStore(result=_all_hit, delay=0.05)
            accountant = CacheGtAccountant(store, wait_seconds=0.0)
            request = await self._text_request(accountant, 512)
            accountant.start(
                request, prompt_tokens=512, completion_tokens=1, finish_reason=None
            )
            await accountant.aclose()
            self.assertTrue(store.closed)
            self.assertEqual(request.result.status, "ok")
            later = await self._text_request(accountant, 512)
            self.assertIsNone(later.keys_task)
            accountant.start(
                later, prompt_tokens=512, completion_tokens=1, finish_reason=None
            )
            self.assertIsNone(later.task)

        self._run(case())

    def test_close_does_not_wait_past_its_limit_for_a_stuck_decision(self):
        """A decision that never returns cannot hold the shutdown that follows."""

        async def case():
            store = _FakeStore(result=_all_hit, delay=3600)
            accountant = CacheGtAccountant(
                store, wait_seconds=0.0, close_wait_seconds=0.01
            )
            request = await self._text_request(accountant, 512)
            accountant.start(
                request, prompt_tokens=512, completion_tokens=1, finish_reason=None
            )
            await asyncio.wait_for(accountant.aclose(), timeout=5)
            self.assertTrue(store.closed)
            self.assertFalse(request.task.done())  # left running, not cancelled

        self._run(case())

    def test_close_survives_a_failing_redis_close(self):
        """Shutdown continues (scheduler release, sidecars) if closing fails."""

        class _FailingCloseStore(_FakeStore):
            async def aclose(self):
                raise TimeoutError("connection close timed out")

        async def case():
            accountant = CacheGtAccountant(
                _FailingCloseStore(result=_all_hit), wait_seconds=0.0
            )
            with self.assertLogs(gt.logger, level="WARNING") as logs:
                await accountant.aclose()
            self.assertIn("Cache GT Redis close failed", logs.output[0])

        self._run(case())

    def test_store_without_redis_fails_closed(self):
        async def case():
            store = RedisGtStore("redis://127.0.0.1:1/0", timeout_seconds=0.2)
            self.assertEqual(await store.account((), elapsed_ms=0), (0, 0, 0, 0, 0))
            with self.assertRaises(CacheGtError):
                await store.account(build_gt_keys(list(range(256)), NS), elapsed_ms=0)
            await store.aclose()

        self._run(case())

    def test_store_refuses_a_redis_cluster(self):
        """The multi-key script fails on a cluster; name the cause, never run it."""
        from redis.exceptions import NoPermissionError

        class _Redis:
            def __init__(self, info):
                self._info = info

            async def info(self, section):
                if isinstance(self._info, Exception):
                    raise self._info
                return self._info

        script_calls = []

        async def script(*, keys, args):
            script_calls.append(len(keys))
            return [len(keys), 0, 0, 0, 0]

        async def case(info):
            store = RedisGtStore("redis://unused")
            store._redis, store._script = _Redis(info), script
            keys = build_gt_keys(list(range(256)), NS)
            return await store.account(keys, elapsed_ms=0)

        with self.assertRaisesRegex(CacheGtError, "Redis Cluster is unsupported"):
            self._run(case({"cluster_enabled": 1}))
        self.assertEqual(script_calls, [])
        # A standalone Redis, or an ACL that denies INFO, still runs the script.
        for info in ({"cluster_enabled": 0}, NoPermissionError("NOPERM")):
            with self.subTest(info=info):
                self.assertEqual(self._run(case(info)), (1, 0, 0, 0, 0))
        self.assertEqual(script_calls, [1, 1])

    @unittest.skipUnless(_HAS_REDIS, "needs redis-py")
    def test_a_failed_call_never_reuses_its_connections(self):
        """After a failover, a connection left on the old primary answers
        READONLY to every write; the next call must reconnect instead."""
        from redis.exceptions import ReadOnlyError

        class _Client:
            closed = False

            async def info(self, section):
                return {}

            async def aclose(self):
                self.closed = True

        script_calls = []

        async def readonly(*, keys, args):
            script_calls.append(len(keys))
            raise ReadOnlyError("You can't write against a read only replica.")

        async def case():
            store = RedisGtStore("redis://127.0.0.1:1/0", timeout_seconds=0.2)
            old = _Client()
            store._redis, store._script = old, readonly
            keys = build_gt_keys(list(range(256)), NS)
            with self.assertRaisesRegex(CacheGtError, "ReadOnlyError"):
                await store.account(keys, elapsed_ms=0)
            self.assertTrue(old.closed)
            # The next call connects through the URL (nothing listens there).
            with self.assertRaisesRegex(CacheGtError, "ConnectionError"):
                await store.account(keys, elapsed_ms=0)
            self.assertEqual(script_calls, [1])
            await store.aclose()

        self._run(case())

    def test_a_late_failure_keeps_the_client_a_newer_call_opened(self):
        class _Client:
            closed = False

            async def info(self, section):
                return {}

            async def aclose(self):
                self.closed = True

        failing = asyncio.Event()

        async def broken(*, keys, args):
            await failing.wait()
            raise ConnectionError("Connection closed by server.")

        async def fine(*, keys, args):
            return [len(keys), 0, 0, 0, 0]

        async def case():
            store = RedisGtStore("redis://unused")
            store._standalone_checked = True
            old, newer = _Client(), _Client()
            store._redis, store._script = old, broken
            keys = build_gt_keys(list(range(256)), NS)
            in_flight = asyncio.create_task(store.account(keys, elapsed_ms=0))
            await asyncio.sleep(0)
            store._redis, store._script = newer, fine  # reconnected meanwhile
            failing.set()
            with self.assertRaisesRegex(CacheGtError, "ConnectionError"):
                await in_flight
            self.assertFalse(newer.closed)
            self.assertEqual(await store.account(keys, elapsed_ms=0), (1, 0, 0, 0, 0))

        self._run(case())


@unittest.skipUnless(_REDIS_URL, "set SGLANG_TEST_REDIS_URL to a disposable Redis")
class TestRedisGtStore(CustomTestCase):
    def setUp(self):
        import redis

        self.redis = redis.Redis.from_url(_REDIS_URL)
        self.redis.flushdb()
        self.addCleanup(self.redis.close)
        self.addCleanup(self.redis.flushdb)

    def _account(self, keys, elapsed_ms=0):
        async def run():
            store = RedisGtStore(_REDIS_URL, timeout_seconds=2.0)
            try:
                return await store.account(keys, elapsed_ms=elapsed_ms)
            finally:
                await store.aclose()

        return asyncio.run(run())

    def test_first_request_writes_and_repeats_hit(self):
        keys = build_gt_keys(list(range(1024)), NS)
        self.assertEqual(self._account(keys), (4, 0, 0, 0, 0))
        for key in keys:
            self.assertGreater(self.redis.pttl(key), GT_WINDOW_MS - 10000)
        self.assertEqual(self._account(keys), (4, 4, 0, 4, 4))
        self.assertEqual(self._account(keys[:1]), (1, 1, 0, 1, 1))
        longer = build_gt_keys(list(range(2048)), NS)
        self.assertEqual(self._account(longer), (8, 4, 0, 4, 4))

    def test_blocks_written_after_arrival_count_as_concurrent(self):
        keys = build_gt_keys(list(range(768)), NS)
        self._account(keys[:2])  # another request wrote two blocks just now
        self.assertEqual(self._account(keys, elapsed_ms=60000), (3, 2, 2, 2, 2))
        self.assertEqual(self._account(keys), (3, 3, 0, 3, 3))

    def test_last_appearance_selects_the_1h_and_5m_prefixes(self):
        keys = build_gt_keys(list(range(1024)), NS)
        self._account(keys)
        self.redis.pexpire(keys[1], GT_WINDOW_MS - 10 * 60000)
        self.redis.pexpire(keys[2], GT_WINDOW_MS - 70 * 60000)
        self.redis.pexpire(keys[3], GT_WINDOW_MS - 70 * 60000)
        self.assertEqual(self._account(keys), (4, 4, 0, 2, 1))
        for key in keys:
            self.assertGreater(self.redis.pttl(key), GT_WINDOW_MS - 10000)

    def test_a_missing_block_ends_the_prefix_and_is_rewritten(self):
        keys = build_gt_keys(list(range(1024)), NS)
        self._account(keys)
        self.redis.delete(keys[1])
        self.assertEqual(self._account(keys), (4, 1, 0, 1, 1))
        self.assertTrue(all(self.redis.exists(key) for key in keys))
        self.assertEqual(self._account(keys), (4, 4, 0, 4, 4))

    def test_warm_up_connects_and_loads_the_script_before_requests(self):
        """The first concurrent requests neither connect nor hit NOSCRIPT, and
        no connection adds an error reply on the server."""
        self.redis.script_flush()
        keys = build_gt_keys(list(range(512)), NS)

        def server_counts():
            stats = self.redis.info("stats")
            errors = self.redis.info("errorstats")
            return (
                stats["total_connections_received"],
                errors.get("errorstat_NOSCRIPT", {}).get("count", 0),
                errors.get("errorstat_ERR", {}).get("count", 0),
            )

        async def run():
            store = RedisGtStore(_REDIS_URL, timeout_seconds=2.0)
            try:
                before = server_counts()
                await store.warm_up()
                warmed = server_counts()
                results = await asyncio.gather(
                    store.account(keys, elapsed_ms=0),
                    store.account(keys[:1], elapsed_ms=0),
                )
                return before, warmed, server_counts(), results
            finally:
                await store.aclose()

        before, warmed, after, results = asyncio.run(run())
        self.assertGreater(warmed[0], before[0] + 1)  # several connections
        self.assertEqual(warmed, after)
        self.assertEqual(before[1:], after[1:])
        self.assertEqual(sorted(result[0] for result in results), [1, 2])

    def test_connections_the_server_closed_are_replaced_without_an_error(self):
        """Sentinel kills a demoted primary's clients; nothing reports err."""
        keys = build_gt_keys(list(range(512)), NS)
        admin = self.redis.client_id()

        async def run():
            store = RedisGtStore(_REDIS_URL, timeout_seconds=2.0)
            try:
                await store.warm_up()
                for client in self.redis.client_list():
                    if int(client["id"]) != admin:
                        self.redis.client_kill_filter(_id=client["id"])
                await asyncio.sleep(0.2)  # the loop sees the closed sockets
                return await asyncio.gather(
                    store.account(keys, elapsed_ms=0),
                    store.account(keys[:1], elapsed_ms=0),
                )
            finally:
                await store.aclose()

        results = asyncio.run(run())
        self.assertEqual(sorted(result[0] for result in results), [1, 2])

    def test_foreign_values_are_treated_as_missing(self):
        keys = build_gt_keys(list(range(512)), NS)
        self.redis.set(keys[0], b"not-a-number", px=GT_WINDOW_MS)
        self.redis.set(keys[1], b"123")  # no TTL
        self.assertEqual(self._account(keys), (2, 0, 0, 0, 0))
        for key in keys:
            self.assertGreater(self.redis.pttl(key), GT_WINDOW_MS - 10000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
