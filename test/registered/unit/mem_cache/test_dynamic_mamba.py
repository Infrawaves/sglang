"""State-free checkpoint scheduling with delayed D2H and storage ACKs."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from sglang.srt.mem_cache.unified_cache import dynamic_mamba as dm
from sglang.srt.speculative.spec_utils import prepare_mamba_track_for_verify
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestDynamicMamba(unittest.TestCase):
    def setUp(self):
        table = SimpleNamespace(
            mamba_allocator=MambaSlotAllocator(82, "cpu"),
            mamba_pool=SimpleNamespace(size=82),
            device="cpu",
        )
        self.slots = table.mamba_allocator
        self.live = self.slots.alloc(80)
        self.tracker = dm.DynamicMamba(table)
        self.cache = Mock(
            page_size=512, enable_storage=True, dynamic_mamba=self.tracker
        )
        self.pool = self.cache.host_pool_group.get_pool.return_value
        self.pool.alloc.return_value = torch.tensor([3])
        self.req = self.request()
        self.event = Mock()
        self.event.query.return_value = False
        for name, value in (
            ("submit_mamba_backup", self.event),
            ("mamba_track_grid", 512),
            ("max_speculative_num_draft_tokens", 5),
        ):
            p = patch.object(dm, name, return_value=value)
            p.start()
            self.addCleanup(p.stop)

    def request(self):
        req = Mock(is_retracted=False, decode_batch_idx=1)
        req.finished.return_value = False
        req.kv.kv_committed_len = 510
        return req

    def batch(self, plain=False, reqs=None):
        reqs = reqs or [self.req]
        return ScheduleBatch(
            reqs=reqs,
            tree_cache=self.cache,
            device="cpu",
            enable_overlap=True,
            spec_algorithm=SimpleNamespace(is_none=lambda: plain),
            mamba_track_mask_cpu=[True] * len(reqs) if plain else None,
            mamba_decode_batch_idx_cpu=[1] * len(reqs) if plain else None,
        )

    def test_verify_snapshot_and_overshoot_share_one_lease(self):
        batch = self.batch()
        self.tracker.plan(batch)
        prev = batch.copy()
        self.tracker.plan(batch)
        self.assertEqual(prev.mamba_dynamic_slots[0].tolist(), [81])
        self.assertEqual(batch.mamba_track_indices.tolist(), [81])
        with patch("sglang.srt.speculative.spec_utils.get_exec") as config:
            config.return_value.mamba.enable_mamba_extra_buffer = True
            config.return_value.mamba.enable_mamba_extra_buffer_lazy = False
            prepare_mamba_track_for_verify(batch)
            self.assertEqual(batch.mamba_track_indices.tolist(), [81])
        self.req.kv.kv_committed_len = 515
        self.tracker.settle(self.cache, prev, [[1, 2, 3, 4, 5]])
        self.assertEqual(self.tracker.host[self.req].boundary, 512)
        self.assertEqual(dm.submit_mamba_backup.call_args.args[2].item(), 81)
        self.event.synchronize.assert_not_called()
        self.req.finished.return_value = True
        self.tracker.settle(self.cache, batch, [[1]])
        self.assertEqual(self.slots.free_slots.tolist(), [82])
        self.tracker.discard(self.cache, self.req)
        self.pool.free.assert_not_called()
        self.assertEqual(self.tracker.ready(), 0)
        self.event.query.return_value = True
        self.tracker.reap(self.cache, self.tracker.ready())
        self.pool.free.assert_called_once()
        self.assertEqual(sorted(self.slots.free_slots.tolist()), [81, 82])

    def test_copy_retires_before_overlapping_verify(self):
        batch = self.batch()
        self.tracker.plan(batch)
        prev = batch.copy()
        self.tracker.plan(batch)
        self.req.kv.kv_committed_len = 512
        self.tracker.settle(self.cache, prev, [[1, 2]])
        self.event.query.return_value = True
        self.tracker.reap(self.cache, self.tracker.ready())
        self.assertEqual(self.slots.available_size(), 1)
        self.assertEqual(self.tracker.leases[self.req].refs, 1)
        self.req.kv.kv_committed_len = 513
        self.tracker.settle(self.cache, batch, [[3]])
        self.assertEqual(self.slots.available_size(), 2)
        self.assertFalse(self.tracker.leases)
        dm.submit_mamba_backup.assert_called_once()

    def test_queued_admission_and_pause_drain(self):
        batch = self.batch(reqs=[self.req, self.request()])
        self.tracker.plan(batch, queued_rows=1)
        self.assertEqual(batch.mamba_track_indices.tolist(), [81, -1])
        self.assertEqual(self.slots.alloc(1).item(), 82)
        self.req.kv.kv_committed_len = 512
        self.tracker.settle(self.cache, batch, [[1, 2], [1, 2]])
        self.tracker.drain(self.cache)
        self.event.synchronize.assert_called_once()
        self.assertFalse(self.tracker.leases)
        self.assertEqual(self.slots.alloc(1).item(), 81)
        self.assertIn(self.req, self.tracker.host)

    def test_live_and_tracking_share_capacity(self):
        transfer = self.slots.alloc(2)
        batch = self.batch(plain=True)
        self.tracker.plan(batch)
        self.assertEqual(batch.mamba_track_indices.tolist(), [0])
        self.assertEqual(batch.mamba_track_mask.tolist(), [False])
        self.slots.free(transfer)
        self.tracker.plan(batch)
        self.assertEqual(batch.mamba_track_indices.tolist(), [81])
        self.assertEqual(self.slots.alloc(1).item(), 82)
        self.req.kv.kv_committed_len = 512
        self.tracker.settle(self.cache, batch, [[1]])
        self.assertIsNone(self.slots.alloc(1))
        self.event.query.return_value = True
        self.tracker.reap(self.cache, self.tracker.ready())
        self.assertEqual(self.slots.alloc(1).item(), 81)

    def test_plain_overlap_and_reuse_host(self):
        batch = self.batch(plain=True)
        for boundary in (512, 1024):
            self.req.kv.kv_committed_len = boundary + 1
            self.req.decode_batch_idx = 2
            self.tracker.plan(batch)
            self.tracker.settle(self.cache, batch, [[1]])
            self.assertEqual(self.tracker.host[self.req].boundary, boundary)
            self.tracker.plan(batch)
            self.assertEqual(batch.mamba_track_mask.tolist(), [False])
            self.event.query.return_value = True
            self.tracker.reap(self.cache, self.tracker.ready())
        self.pool.alloc.assert_called_once()
        self.tracker.discard(self.cache, self.req)
        self.pool.free.assert_called_once()

    def test_early_verify_does_not_starve_actual_crossing(self):
        reqs = [self.req, self.request()]
        for req in reqs:
            req.kv.kv_committed_len = 502
        batch = self.batch(reqs=reqs)
        self.tracker.plan(batch)
        early = batch.copy()
        self.tracker.plan(batch)
        self.assertEqual(early.mamba_dynamic_slots, batch.mamba_dynamic_slots)
        for req in reqs:
            req.kv.kv_committed_len = 507
        self.tracker.settle(self.cache, early, [[1] * 5] * 2)
        self.assertFalse(self.slots.free_slots.tolist())
        for req in reqs:
            req.kv.kv_committed_len = 512
        self.tracker.settle(self.cache, batch, [[1] * 5] * 2)
        self.assertEqual(len(self.tracker.pending), 2)
        self.assertEqual(dm.submit_mamba_backup.call_count, 2)
        self.tracker.reset(self.cache)
        self.assertEqual(self.slots.available_size(), 2)

    def test_pressure_and_no_crossing(self):
        reqs = [self.req, self.request(), self.request()]
        batch = self.batch(reqs=reqs)
        self.tracker.plan(batch)
        self.assertEqual(batch.mamba_track_indices.tolist(), [81, 82, -1])
        self.assertEqual(self.tracker.stats["no_gpu_slot"], 1)
        self.tracker.settle(self.cache, batch, [[1], [2], [3]])
        self.assertEqual(self.slots.available_size(), 2)
        self.pool.alloc.assert_not_called()

    def test_streaming_session_discards_pending_snapshot(self):
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        batch = self.batch()
        self.tracker.plan(batch)
        self.req.kv.kv_committed_len = 512
        self.tracker.settle(self.cache, batch, [[1, 2]])
        self.cache.session.try_cache_finished_req.return_value = True
        self.assertTrue(UnifiedRadixCache.claim_kv_row(self.cache, self.req))
        self.assertFalse(self.tracker.host)
        self.pool.free.assert_not_called()
        self.event.query.return_value = True
        self.tracker.reap(self.cache, self.tracker.ready())
        self.pool.free.assert_called_once()

    def test_failed_submission_invalidates_host_and_preserves_fifo(self):
        batch = self.batch()
        self.tracker.plan(batch)
        self.req.kv.kv_committed_len = 512
        dm.submit_mamba_backup.side_effect = RuntimeError("submission failed")
        with self.assertRaisesRegex(RuntimeError, "submission failed"):
            self.tracker.settle(self.cache, batch, [[1, 2]])
        self.assertFalse(self.tracker.host)
        self.pool.free.assert_called_once()
        self.assertEqual(self.tracker.ready(), 1)
        self.tracker.reset(self.cache)
        self.assertFalse(self.tracker.leases)
        self.assertEqual(sorted(self.slots.free_slots.tolist()), [81, 82])

    def test_host_exhaustion_preserves_fifo(self):
        self.pool.alloc.return_value = None
        batch = self.batch()
        self.tracker.plan(batch)
        self.req.kv.kv_committed_len = 512
        self.tracker.settle(self.cache, batch, [[1, 2]])
        self.assertEqual(self.tracker.ready(), 1)
        self.assertFalse(self.tracker.host)
        self.tracker.reap(self.cache, 0)
        self.assertTrue(self.tracker.leases[self.req].busy)
        self.tracker.reap(self.cache, 1)
        self.assertFalse(self.tracker.leases)
        self.assertEqual(self.slots.available_size(), 2)
        dm.submit_mamba_backup.assert_not_called()


if __name__ == "__main__":
    unittest.main()
