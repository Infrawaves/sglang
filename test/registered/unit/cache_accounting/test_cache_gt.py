"""Unit tests for the shared theoretical 2-hour prompt-cache ledger.

The Redis script tests need a disposable Redis >= 6.2 (they FLUSHDB it):
    SGLANG_TEST_REDIS_URL=redis://127.0.0.1:6379/15 python -m pytest <this file>
"""

import asyncio
import os
import random
import unittest
from array import array
from unittest.mock import patch

from sglang.srt.cache_accounting import gt
from sglang.srt.cache_accounting.gt import (
    GT_KEY_PREFIX,
    GT_OFF_KEY,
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
        self.assertNotIn(GT_OFF_KEY, keys)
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
        for status in ("late", "err", "off", "media", "skip"):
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
    def __init__(self, result=None, delay=0.0, error=None):
        self.result = result
        self.delay = delay
        self.error = error
        self.calls = []
        self.closed = False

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

    def test_off_switch_reports_off_and_pauses(self):
        async def case():
            store = _FakeStore(result=None)
            accountant = CacheGtAccountant(store, wait_seconds=1.0)
            for _ in range(2):
                request = await self._text_request(accountant, 512)
                self.assertEqual(
                    await self._decide(accountant, request, 512), {"st": "off"}
                )
            self.assertEqual(len(store.calls), 1)

        self._run(case())

    def test_an_error_never_shortens_an_off_window(self):
        async def case():
            class RacingStore(_FakeStore):
                entered = asyncio.Event()
                fail = asyncio.Event()

                async def account(self, keys, *, elapsed_ms):
                    self.calls.append((tuple(keys), elapsed_ms))
                    if len(self.calls) > 1:
                        return None  # the operator's off key
                    self.entered.set()
                    await self.fail.wait()
                    raise CacheGtError("TimeoutError")

            store = RacingStore()
            accountant = CacheGtAccountant(store, wait_seconds=1.0)
            in_flight = await self._text_request(accountant, 512)
            accountant.start(
                in_flight, prompt_tokens=512, completion_tokens=1, finish_reason=None
            )
            await store.entered.wait()  # in_flight passed the pause check
            off = await self._text_request(accountant, 512)
            self.assertEqual(await self._decide(accountant, off, 512), {"st": "off"})
            store.fail.set()
            await in_flight.task  # fails after "off" was seen
            later = await self._text_request(accountant, 512)
            self.assertEqual(await self._decide(accountant, later, 512), {"st": "off"})
            self.assertEqual(len(store.calls), 2)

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

    def test_foreign_values_are_treated_as_missing(self):
        keys = build_gt_keys(list(range(512)), NS)
        self.redis.set(keys[0], b"not-a-number", px=GT_WINDOW_MS)
        self.redis.set(keys[1], b"123")  # no TTL
        self.assertEqual(self._account(keys), (2, 0, 0, 0, 0))
        for key in keys:
            self.assertGreater(self.redis.pttl(key), GT_WINDOW_MS - 10000)

    def test_off_key_disables_accounting_without_writes(self):
        self.redis.set(GT_OFF_KEY, b"1")
        keys = build_gt_keys(list(range(512)), NS)
        self.assertIsNone(self._account(keys))
        self.assertFalse(any(self.redis.exists(key) for key in keys))


if __name__ == "__main__":
    unittest.main(verbosity=2)
