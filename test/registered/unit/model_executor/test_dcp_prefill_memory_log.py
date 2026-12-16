import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.eager_runner import EagerRunner
from sglang.srt.model_executor.runner_utils import dcp_prefill_memory_log as mlog
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20
LOGGER = mlog.__name__


class FakeCudaAllocator:
    """CPU stand-in for torch._C._cuda_memoryStats: same nested layout, one device."""

    def __init__(self, reserved_mib: int, allocated_mib: int = 0) -> None:
        self.reserved = reserved_mib * MIB
        self.allocated = allocated_mib * MIB
        self.peak_allocated = self.allocated
        self.alloc_retries = 0
        self.reads = []

    def grow(self, reserved_mib: int, transient_mib: int = 0) -> None:
        # A temporary that forces new segments, then returns to the pool.
        self.reserved += reserved_mib * MIB
        self.peak_allocated = max(
            self.peak_allocated, self.allocated + transient_mib * MIB
        )

    def release(self, reserved_mib: int) -> None:
        self.reserved -= reserved_mib * MIB

    def memory_stats_as_nested_dict(self, device=None):
        self.reads.append(device)

        def stat(current, peak=None):
            pools = {"current": current, "peak": current if peak is None else peak}
            return {"all": pools, "large_pool": pools, "small_pool": dict(pools)}

        return {
            "num_alloc_retries": self.alloc_retries,
            "num_ooms": 0,
            "reserved_bytes": stat(self.reserved),
            "allocated_bytes": stat(self.allocated, self.peak_allocated),
            "active_bytes": stat(self.allocated),
            "inactive_split_bytes": stat(self.reserved - self.allocated),
        }


def _batch(mode=ForwardMode.EXTEND, seq_lens=(300_000, 1_000)):
    seq_lens_cpu = torch.tensor(seq_lens)
    return ForwardBatch(
        forward_mode=mode,
        batch_size=len(seq_lens),
        input_ids=torch.zeros(8, dtype=torch.long),
        req_pool_indices=torch.arange(len(seq_lens)),
        seq_lens=seq_lens_cpu.clone(),
        seq_lens_cpu=seq_lens_cpu,
        out_cache_loc=torch.arange(8),
        seq_lens_sum=int(seq_lens_cpu.sum()),
        positions=torch.arange(8),
        extend_num_tokens=8,
    )


def _log(dcp_rank=0, threshold_mib=512):
    return mlog.DcpPrefillMemoryLog(
        threshold_bytes=threshold_mib * MIB,
        device_index=dcp_rank,
        dcp_rank=dcp_rank,
        dcp_size=8,
        dsa_prefill="prims_ts",
    )


def _observe(memory_log, allocator, growth_mib, batch=None):
    batch = batch or _batch()
    before = memory_log.begin(forward_batch=batch, cp_active=False)
    allocator.grow(growth_mib)
    memory_log.end(before=before, forward_batch=batch, backend_name="DSABackend")


class TestDcpPrefillMemoryLog(CustomTestCase):
    def setUp(self):
        self.allocator = FakeCudaAllocator(reserved_mib=40_000, allocated_mib=30_000)
        patcher = patch.object(
            torch.cuda.memory,
            "memory_stats_as_nested_dict",
            self.allocator.memory_stats_as_nested_dict,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _runner(self, memory_log):
        runner = EagerRunner.__new__(EagerRunner)
        runner._dcp_prefill_memory_log = memory_log
        model_runner = MagicMock(device_timer=None, device="cpu")
        model_runner._extend_forward_kwargs.return_value = {}
        model_runner.attn_backend = SimpleNamespace(
            init_forward_metadata=lambda batch: self.allocator.grow(
                2266, transient_mib=2266
            ),
            resolve_prefill_shared_read_ends=lambda *args, **kwargs: None,
        )
        runner.model_runner = model_runner
        return runner

    def _execute(self, runner, batch):
        with (
            envs.SGLANG_EAGER_INPUT_NO_COPY.override(True),
            get_parallel().override(attn_dcp_size=1),
            forward_context(
                ForwardContext(attn_backend=runner.model_runner.attn_backend)
            ),
        ):
            runner._execute_extend(batch)

    def test_eager_extend_reports_planning_growth(self):
        """An allocation made by prefill planning must appear in the batch delta."""
        runner = self._runner(_log(dcp_rank=3))
        with self.assertLogs(LOGGER, level="INFO") as logs:
            self._execute(runner, _batch())
        self.assertEqual(self.allocator.reads, [3, 3])
        (line,) = logs.output
        self.assertIn("(window) on dcp_rank 3/8 cuda:3", line)
        self.assertIn("window=eager EXTEND planning and model forward", line)
        self.assertIn("backend=SimpleNamespace, dsa_prefill=prims_ts", line)
        self.assertIn("reserved 40000.0 -> 42266.0 MiB (+2266.0)", line)
        self.assertIn("allocated 30000.0 -> 30000.0 MiB", line)
        self.assertIn("lifetime peak allocated 30000.0 -> 32266.0 MiB", line)
        self.assertIn(
            "batch_size=2 context_rows=301000 extend_rows=8 max_seq_len=300000", line
        )

    def test_disabled_and_non_extend_paths_read_nothing(self):
        with self.assertNoLogs(LOGGER, level="DEBUG"):
            self._execute(self._runner(None), _batch())
            memory_log = _log()
            for mode in (
                ForwardMode.TARGET_VERIFY,
                ForwardMode.DRAFT_EXTEND_V2,
                ForwardMode.DECODE,
            ):
                batch = _batch(mode=mode)
                self.assertIsNone(
                    memory_log.begin(forward_batch=batch, cp_active=False)
                )
            self.assertIsNone(memory_log.begin(forward_batch=_batch(), cp_active=True))
            with patch.object(mlog, "get_in_autotune_dummy_run", return_value=True):
                self.assertIsNone(
                    memory_log.begin(forward_batch=_batch(), cp_active=False)
                )
        self.assertEqual(self.allocator.reads, [])

    def test_maybe_create_requires_opt_in_sharded_dsa_target(self):
        parallel = SimpleNamespace(attn_dcp_rank=1, attn_dcp_size=8)
        kwargs = dict(device="cuda", device_index=1, is_draft_worker=False)
        with (
            patch.object(mlog, "get_parallel", return_value=parallel),
            patch.object(mlog, "dsa_shards_index_k", return_value=True),
        ):
            with envs.SGLANG_LOG_DCP_PREFILL_RESERVED_GROWTH_MIB.override(0):
                self.assertIsNone(mlog.DcpPrefillMemoryLog.maybe_create(**kwargs))
            with envs.SGLANG_LOG_DCP_PREFILL_RESERVED_GROWTH_MIB.override(512):
                self.assertIsNotNone(mlog.DcpPrefillMemoryLog.maybe_create(**kwargs))
                self.assertIsNone(
                    mlog.DcpPrefillMemoryLog.maybe_create(
                        **{**kwargs, "is_draft_worker": True}
                    )
                )
                with patch.object(mlog, "dsa_shards_index_k", return_value=False):
                    self.assertIsNone(mlog.DcpPrefillMemoryLog.maybe_create(**kwargs))
        self.assertEqual(self.allocator.reads, [])

    def test_counter_trace_bounds_events(self):
        """Small steps accumulate into one event; large steps are never deferred."""
        memory_log = _log(threshold_mib=512)
        with self.assertLogs(LOGGER, level="INFO") as logs:
            for _ in range(20):
                _observe(memory_log, self.allocator, 0)
            for _ in range(6):
                _observe(memory_log, self.allocator, 100)
            _observe(memory_log, self.allocator, 2266)
            _observe(memory_log, self.allocator, 2266)
            for _ in range(20):
                _observe(memory_log, self.allocator, 0)
            self.allocator.release(4532)
            _observe(memory_log, self.allocator, 600)
        self.assertEqual(len(logs.output), 4)
        accumulated, first, second, regrowth = logs.output
        self.assertIn("(accumulated)", accumulated)
        self.assertIn("+600.0 MiB over watermark across 26 windows", accumulated)
        for line in (first, second):
            self.assertIn("(window)", line)
            self.assertIn("(+2266.0)", line)
            self.assertIn("+2266.0 MiB over watermark across 1 windows", line)
        self.assertIn("reserved 40600.0 -> 41200.0 MiB (+600.0)", regrowth)

    def test_growth_outside_windows_is_separated(self):
        memory_log = _log(threshold_mib=512)
        _observe(memory_log, self.allocator, 0)
        self.allocator.grow(1000)
        with self.assertLogs(LOGGER, level="INFO") as logs:
            _observe(memory_log, self.allocator, 0)
        (line,) = logs.output
        self.assertIn("(accumulated)", line)
        self.assertIn("+1000.0 MiB over watermark across 2 windows (+0.0", line)

    def test_only_growing_rank_logs(self):
        quiet = FakeCudaAllocator(reserved_mib=40_000)
        ranks = {0: (quiet, _log(dcp_rank=0)), 5: (self.allocator, _log(dcp_rank=5))}
        with self.assertLogs(LOGGER, level="INFO") as logs:
            for rank, (allocator, memory_log) in ranks.items():
                with patch.object(
                    torch.cuda.memory,
                    "memory_stats_as_nested_dict",
                    allocator.memory_stats_as_nested_dict,
                ):
                    _observe(memory_log, allocator, 2266 if rank == 5 else 0)
        (line,) = logs.output
        self.assertIn("dcp_rank 5/8 cuda:5", line)


if __name__ == "__main__":
    unittest.main()
