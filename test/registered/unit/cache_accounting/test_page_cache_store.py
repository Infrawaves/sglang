"""Redis tests for the billing prompt-cache ledger's client.

They need disposable servers (they flush them): a standalone Redis >= 6.2 and
a Redis Cluster, e.g.
    SGLANG_TEST_REDIS_URL=redis://127.0.0.1:6379/15 \
    SGLANG_TEST_REDIS_CLUSTER_URL=redis://127.0.0.1:7001/0 \
    python -m pytest <this file>
"""

import asyncio
import os
import unittest

from sglang.srt.cache_accounting.page_cache import (
    RedisPageCacheStore,
    build_page_cache_plan,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

NS = '{"deployment":"test","model":"m"}'
_REDIS_URL = os.environ.get("SGLANG_TEST_REDIS_URL")
_CLUSTER_URL = os.environ.get("SGLANG_TEST_REDIS_CLUSTER_URL")


def _plan(user):
    return build_page_cache_plan(list(range(512)), f"user-{user}", NS, 256, 300)


async def _decide(store, users):
    return await asyncio.gather(
        *(store.account(_plan(user)) for user in users), return_exceptions=True
    )


@unittest.skipUnless(_CLUSTER_URL, "set SGLANG_TEST_REDIS_CLUSTER_URL to run")
class TestRedisPageCacheStoreCluster(CustomTestCase):
    def setUp(self):
        from redis.cluster import RedisCluster

        self.redis = RedisCluster.from_url(_CLUSTER_URL, protocol=2)
        self.redis.flushall(target_nodes=RedisCluster.PRIMARIES)
        self.addCleanup(self.redis.close)
        self.addCleanup(self.redis.flushall, target_nodes=RedisCluster.PRIMARIES)

    def _server_counts(self):
        from redis.cluster import RedisCluster

        moved = hello = 0
        infos = self.redis.info("all", target_nodes=RedisCluster.ALL_NODES)
        for info in infos.values():
            moved += info.get("errorstat_MOVED", {}).get("count", 0)
            hello += info.get("cmdstat_hello", {}).get("calls", 0)
        return moved, hello

    def _decide_on_a_new_store(self, users):
        async def run():
            store = RedisPageCacheStore(_CLUSTER_URL, timeout_seconds=2.0, cluster=True)
            try:
                return await _decide(store, users)
            finally:
                await store.aclose()

        return asyncio.run(run())

    def test_concurrent_first_decisions_on_a_new_client_all_succeed(self):
        moved_before, _ = self._server_counts()
        results = self._decide_on_a_new_store(range(32))
        self.assertEqual([r for r in results if isinstance(r, BaseException)], [])
        self.assertEqual({r.write_tokens for r in results}, {512})
        # Every call went straight to the node that owns its slot.
        self.assertEqual(self._server_counts()[0], moved_before)

    def test_connections_do_not_negotiate_resp3(self):
        # Under RESP3, redis-py 8 sends CLIENT MAINT_NOTIFICATIONS on every new
        # connection, which open-source Redis answers with ERR.
        _, hello_before = self._server_counts()
        results = self._decide_on_a_new_store(range(8))
        self.assertEqual([r for r in results if isinstance(r, BaseException)], [])
        self.assertEqual(self._server_counts()[1], hello_before)


@unittest.skipUnless(_REDIS_URL, "set SGLANG_TEST_REDIS_URL to run")
class TestRedisPageCacheStoreStandalone(CustomTestCase):
    def setUp(self):
        import redis

        self.redis = redis.Redis.from_url(_REDIS_URL, protocol=2)
        self.redis.flushdb()
        self.addCleanup(self.redis.close)
        self.addCleanup(self.redis.flushdb)

    def test_connections_the_server_closed_are_replaced_without_an_error(self):
        def client_ids():
            return {client["id"] for client in self.redis.client_list()}

        async def run():
            store = RedisPageCacheStore(_REDIS_URL, timeout_seconds=2.0)
            try:
                existing = client_ids()
                warm = await _decide(store, (f"warm-{i}" for i in range(8)))
                # Close only the connections the store opened.
                for client_id in client_ids() - existing:
                    self.redis.client_kill_filter(_id=client_id)
                await asyncio.sleep(0.2)
                return warm, await _decide(store, (f"after-{i}" for i in range(8)))
            finally:
                await store.aclose()

        warm, after = asyncio.run(run())
        self.assertEqual([r for r in warm if isinstance(r, BaseException)], [])
        self.assertEqual([r for r in after if isinstance(r, BaseException)], [])


if __name__ == "__main__":
    unittest.main()
