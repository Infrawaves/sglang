"""CPU tests for the embedded Mooncake host allocator. No device or server needed."""

import ctypes
import importlib.util
import json
import mmap
import os
import platform
import sys
import unittest
from contextlib import ExitStack, nullcontext
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[2] / "python/sglang/srt"
THREADS = "SGLANG_HICACHE_MOONCAKE_PRIVATE_THREADS"


def load_file(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class HostModules:
    """Use the production allocator and environment, without booting a scheduler."""

    def __init__(self):
        self.memory = SimpleNamespace(
            enable_mla_hicache_per_node=False,
            enable_kda_hicache_node_aggregate=False,
            hicache_draft_node_merge=False,
            hicache_host_memory_fraction=0.5,
            hicache_storage_backend="mooncake",
            hicache_host_memory_mode="buffer_only",
            hicache_storage_backend_extra_config='{"extra_backend_tag":"isolated"}',
        )
        self.disagg = SimpleNamespace(disaggregation_mode="prefill")
        self.original = object()
        self.prefault = load_file("prefault", "mem_cache/storage/mmap/prefault.py")
        self.modules = {
            "sglang.srt.environ": load_file("environment", "environ.py"),
            "sglang.srt.utils": SimpleNamespace(is_hip=lambda: False),
            "sglang.srt.runtime_context": SimpleNamespace(
                get_parallel=lambda: SimpleNamespace(dp_size=1),
                get_memory=lambda: self.memory,
                get_disagg=lambda: self.disagg,
            ),
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store": SimpleNamespace(
                MooncakeHostTensorAllocator=lambda: self.original,
            ),
        }
        with patch.dict(sys.modules, self.modules):
            self.mm = load_file("allocator", "mem_cache/storage/mmap/mmap_allocator.py")
            self.modules["sglang.srt.mem_cache.storage.mmap"] = self.mm
            self.modules["sglang.srt.mem_cache.storage.mmap.mmap_allocator"] = self.mm
            with patch.dict(sys.modules, self.modules):
                self.common = load_file("host", "mem_cache/pool_host/common.py")
                self.modules["sglang.srt.mem_cache.pool_host.common"] = self.common

    def allocator(self):
        with patch.dict(sys.modules, self.modules):
            return self.common.get_allocator_from_storage("mooncake")


def _check_prefault_ranks(rank, rendezvous):
    dist = torch.distributed
    store = dist.FileStore(rendezvous, 2)
    dist.init_process_group(
        "gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=20)
    )
    try:
        host = HostModules()
        world = SimpleNamespace(world_size=2, cpu_group=dist.group.WORLD)
        host.modules["sglang.srt.runtime_context"].get_parallel = lambda: (
            SimpleNamespace(world_group=world, dp_size=1, attn_dp_size=2)
        )
        page = mmap.PAGESIZE
        snapshots = []

        def sample(*, auto_size):
            if rank == 1:
                store.wait(["sampled0"], timedelta(seconds=10))
            store.set(f"sampled{rank}", "1")
            return 4 * page

        def allocate(size, *args, **kwargs):
            assert store.check(["sampled0", "sampled1"])
            return mmap.mmap(-1, size)

        host.modules["sglang.srt.mem_cache.pool_host.base"] = SimpleNamespace(
            host_memory_budget_bytes=sample,
            host_memory_budget_scope=lambda n: nullcontext(snapshots.append(n)),
        )
        with (
            patch.dict(sys.modules, host.modules),
            patch.object(host.common, "_mooncake_private_threads", return_value=1),
            patch.object(host.mm, "_mmap_private_parallel_prefaulted", allocate),
        ):
            for peer_plan in ([page], [], [2 * page + 1]):
                with ExitStack() as startup:
                    active = host.prefault.maybe_start_prefault(
                        startup=startup,
                        plan=peer_plan if rank else [2 * page],
                        memory=host.memory,
                    )
                    assert active == (peer_plan == [page])
                    if active:
                        size = page if rank else 2 * page
                        with host.prefault.take_mapping(size) as mapping:
                            assert len(mapping) == size
            for error in (
                KeyError("active_file"),
                ValueError("cgroup"),
                OSError("affinity"),
            ):
                probe = Mock(side_effect=error) if rank else sample
                with (
                    patch.object(
                        host.modules["sglang.srt.mem_cache.pool_host.base"],
                        "host_memory_budget_bytes",
                        probe,
                    ),
                    ExitStack() as startup,
                ):
                    assert not host.prefault.maybe_start_prefault(
                        startup=startup,
                        plan=[page],
                        memory=host.memory,
                    )
            with ExitStack() as startup:
                try:
                    host.prefault.maybe_start_prefault(
                        startup=startup,
                        plan=["invalid"] if rank else [page],
                        memory=host.memory,
                    )
                except ValueError as exc:
                    assert "positive integers" in str(exc)
                else:
                    raise AssertionError("All ranks must reject a malformed plan")
            assert snapshots == [4 * page]
    finally:
        dist.destroy_process_group()


class TestHostPrefault(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.host = HostModules()
        stack.enter_context(patch.dict(os.environ, {THREADS: "2"}, clear=True))
        stack.enter_context(patch.object(platform, "machine", return_value="x86_64"))
        stack.enter_context(patch.object(platform, "system", return_value="Linux"))
        stack.enter_context(patch.object(torch.version, "cuda", "13.0"))
        stack.enter_context(
            patch.object(os, "sched_getaffinity", return_value={1, 2}, create=True)
        )

    def test_default_and_invalid_threads(self):
        for v in (None, "0", "-3"):
            if v is None:
                os.environ.pop(THREADS)
            else:
                os.environ[THREADS] = v
            self.assertIs(self.host.allocator(), self.host.original)

    def test_thp_guard_uses_rank_local_free_pages(self):
        node = Mock()
        files = {
            "cpulist": "0-3,8,10-11\n",
            "meminfo": "Node 1 MemTotal: 1000 kB\nNode 1 MemFree: 200 kB\nNode 1 FilePages: 500 kB\n",
        }
        node.__truediv__ = Mock(
            side_effect=lambda name: SimpleNamespace(read_text=lambda: files[name])
        )
        with patch.object(Path, "glob", return_value=[node]):
            self.assertTrue(self.host.mm._local_thp_headroom(150 * 1024))
            self.assertFalse(self.host.mm._local_thp_headroom(151 * 1024))
            with patch.object(os, "sched_getaffinity", return_value={1, 7}):
                self.assertFalse(self.host.mm._local_thp_headroom(4096))
            files["meminfo"] = "incomplete"
            self.assertFalse(self.host.mm._local_thp_headroom(4096))

    def test_explicit_base_page_hint_is_private_only(self):
        mm = self.host.mm
        libc = Mock()
        libc.madvise.return_value = 0
        with (
            patch.object(mm, "_libc", libc),
            patch.object(mm, "_local_thp_headroom", return_value=True),
            patch.dict(os.environ, {"SGLANG_HICACHE_MOONCAKE_DISABLE_THP": "1"}),
        ):
            for private in (True, False):
                with mm._mmap_private_parallel_prefaulted(
                    mmap.PAGESIZE, 1, touch_pages=private
                ):
                    hint = libc.madvise.call_args.args[2]
                    self.assertEqual(
                        hint, mm._MADV_NOHUGEPAGE if private else mm._MADV_HUGEPAGE
                    )

    def test_reservations_require_private_pools_and_known_budget(self):
        """A shared pool must not coexist with an unclaimable private reservation."""
        pre = self.host.prefault
        budget = Mock(return_value=2 * mmap.PAGESIZE)
        self.host.modules["sglang.srt.mem_cache.pool_host.base"] = SimpleNamespace(
            host_memory_budget_bytes=budget, host_memory_budget_scope=nullcontext
        )
        with (
            ExitStack() as startup,
            patch.dict(sys.modules, self.host.modules),
            patch.object(
                self.host.mm,
                "_mmap_private_parallel_prefaulted",
                side_effect=lambda n, *a, **kw: mmap.mmap(-1, n),
            ) as allocate,
        ):

            def reserve(size=128):
                return pre.maybe_start_prefault(
                    startup=startup, plan=[size], memory=self.host.memory
                )

            for flag in (
                "enable_mla_hicache_per_node",
                "enable_kda_hicache_node_aggregate",
                "hicache_draft_node_merge",
            ):
                with (
                    self.subTest(flag=flag),
                    patch.object(self.host.memory, flag, True),
                ):
                    self.assertFalse(reserve())
                    self.assertIsNone(pre.take_mapping(mmap.PAGESIZE))
            # Each independent replica can see the full host budget even
            # when its own WORLD contains just one scheduler.
            with patch.object(
                self.host.modules["sglang.srt.runtime_context"],
                "get_parallel",
                return_value=SimpleNamespace(dp_size=2, attn_dp_size=1),
            ):
                self.assertFalse(reserve())
                self.assertIsNone(pre.take_mapping(mmap.PAGESIZE))
            budget.side_effect = RuntimeError("cgroup unavailable")
            self.assertFalse(reserve())
            allocate.assert_not_called()
            budget.side_effect = None
            # A plan just over the fractional cap rounds up to two pages.
            self.assertFalse(reserve(mmap.PAGESIZE + 1))
            allocate.assert_not_called()
            self.assertTrue(reserve(mmap.PAGESIZE))
            with pre.take_mapping(mmap.PAGESIZE) as mapping:
                self.assertEqual(len(mapping), mmap.PAGESIZE)

    @unittest.skipUnless(torch.distributed.is_gloo_available(), "requires Gloo")
    def test_prefault_waits_for_peer_budget_and_skips_together(self):
        """A slower peer must sample before first touch, even with unequal plans."""
        with TemporaryDirectory() as tmp:
            torch.multiprocessing.spawn(
                _check_prefault_ranks, args=(str(Path(tmp) / "store"),), nprocs=2
            )

    def test_safe_route(self):
        self.assertEqual(self.host.allocator().private_threads, 2)
        os.environ[THREADS] = "128"
        self.assertEqual(self.host.allocator().private_threads, 2)
        self.assertIsNone(
            self.host.common.get_allocator_from_storage("default").private_threads
        )
        with patch.object(torch.version, "cuda", None):
            self.assertIs(self.host.allocator(), self.host.original)
        with patch.object(platform, "machine", return_value="riscv64"):
            self.assertIs(self.host.allocator(), self.host.original)

    def test_arm64_private_pool_with_kda_aggregation(self):
        self.host.memory.enable_kda_hicache_node_aggregate = True
        for arch in ("aarch64", "arm64"):
            with patch.object(platform, "machine", return_value=arch):
                self.assertEqual(self.host.allocator().private_threads, 2)
                with patch.dict(os.environ, {"MOONCAKE_STANDALONE_STORAGE": "1"}):
                    self.assertIs(self.host.allocator(), self.host.original)

    def test_thp_alignment_from_kernel(self):
        mm = self.host.mm
        for value, expected in (
            ("536870912\n", 512 << 20),
            ("0", mmap.PAGESIZE**2 // 8),
        ):
            mm._thp_size.cache_clear()
            with patch.object(Path, "read_text", return_value=value):
                self.assertEqual(mm._thp_size(), expected)

    def test_prefault_ranges_align_virtual_addresses(self):
        self.assertEqual(
            self.host.mm._prefault_ranges(256 << 20, 768 << 20, 2, 512 << 20),
            [(0, 256 << 20), (256 << 20, 512 << 20)],
        )
        for page, pmd in ((4096, 2 << 20), (16384, 32 << 20), (65536, 512 << 20)):
            for base in (pmd, pmd + page, 2 * pmd - page):
                for size in (page, pmd, 3 * pmd + page, 16 * pmd):
                    ranges = self.host.mm._prefault_ranges(base, size, 4, pmd)
                    self.assertLessEqual(len(ranges), 4)
                    if size == 16 * pmd:
                        self.assertEqual(len(ranges), 4)
                    pos = 0
                    for offset, length in ranges:
                        self.assertEqual(offset, pos)
                        self.assertGreater(length, 0)
                        if offset:
                            self.assertEqual((base + offset) % pmd, 0)
                        pos += length
                    self.assertEqual(pos, size)

    def test_rejected_base_page_hint_warns_and_continues(self):
        mm = self.host.mm
        libc = Mock()
        libc.madvise.side_effect = [0, -1]
        with (
            patch.object(mm, "_libc", libc),
            patch.dict(os.environ, {"SGLANG_HICACHE_MOONCAKE_DISABLE_THP": "1"}),
            self.assertLogs(mm.logger, "WARNING") as logs,
            mm._mmap_private_parallel_prefaulted(
                mmap.PAGESIZE, 1, touch_pages=True
            ) as mapping,
        ):
            self.assertEqual(mapping[0], 0)
        self.assertIn("Continuing with kernel page policy", logs.output[0])

    def test_arm64_base_page_stride_and_tail(self):
        mm = self.host.mm
        libc = Mock()
        libc.madvise.return_value = 0
        with (
            patch.object(mm, "_libc", libc),
            patch.dict(os.environ, {"SGLANG_HICACHE_MOONCAKE_DISABLE_THP": "1"}),
            patch.object(mm, "_thp_size", side_effect=AssertionError),
        ):
            for page in (4096, 16384, 65536):
                size = 5 * page
                raw = mmap.mmap(-1, size + page)
                offset = (-ctypes.addressof(ctypes.c_char.from_buffer(raw))) % page
                with (
                    raw,
                    memoryview(raw)[offset : offset + size] as mapping,
                    patch.object(mmap, "PAGESIZE", page),
                    patch.object(mmap, "mmap", return_value=mapping),
                ):
                    mapping[:] = b"X" * size
                    mm._mmap_private_parallel_prefaulted(size, 2, touch_pages=True)
                    self.assertEqual(mapping[::page], bytes(5))
                    self.assertEqual(mapping[1::page], b"X" * 5)
                    self.assertEqual(
                        libc.madvise.call_args.args[2], mm._MADV_NOHUGEPAGE
                    )

    def test_incompatible_environments(self):
        for name, val in (
            ("MOONCAKE_STANDALONE_STORAGE", "1"),
            ("MOONCAKE_CLIENT", "localhost:50052"),
            ("SGLANG_HICACHE_MOONCAKE_CONFIG_PATH", "/config.json"),
            ("MOONCAKE_ENABLE_SSD_OFFLOAD", "1"),
            ("MOONCAKE_PROTOCOL", "tcp"),
            ("MC_FORCE_TCP", "1"),
            ("MC_STORE_USE_HUGEPAGE", "1"),
            ("MC_STORE_REGISTER_SPDK", "1"),
            ("SGLANG_HUGEPAGE_SIZE", "2MB"),
        ):
            with self.subTest(name=name), patch.dict(os.environ, {name: val}):
                self.assertIs(self.host.allocator(), self.host.original)

    def test_isolated_store_with_rdma_pd(self):
        key = "hicache_storage_backend_extra_config"
        cfg = dict(
            protocol="tcp",
            master_server_address="127.0.0.1:55051",
            metadata_server="P2PHANDSHAKE",
        )
        setattr(self.host.memory, key, json.dumps(cfg))
        self.assertIs(self.host.allocator(), self.host.original)
        with patch.dict(os.environ, {"MOONCAKE_LOCAL_HOSTNAME": "127.0.0.1"}):
            self.assertEqual(self.host.allocator().private_threads, 2)
            for override in (
                {"master_server_address": "192.0.2.1:55051"},
                {"master_server_address": "127.0.0.1:55051,192.0.2.1:55051"},
                {"metadata_server": "http://192.0.2.1"},
                {"standalone_storage": True},
            ):
                setattr(self.host.memory, key, json.dumps({**cfg, **override}))
                self.assertIs(self.host.allocator(), self.host.original)

    def test_incompatible_configuration(self):
        for value in (
            "not-json",
            "[]",
            json.dumps({"standalone_storage": True}),
            json.dumps({"client_server_address": "localhost:50052"}),
            json.dumps({"enable_ssd_offload": True}),
            json.dumps({"protocol": "tcp"}),
        ):
            with self.subTest(value=value):
                self.host.memory.hicache_storage_backend_extra_config = value
                self.assertIs(self.host.allocator(), self.host.original)
        self.host.memory.hicache_storage_backend_extra_config = None
        self.host.disagg.disaggregation_mode = "decode"
        self.assertIs(self.host.allocator(), self.host.original)
        self.host.disagg.disaggregation_mode = "prefill"
        self.host.memory.hicache_host_memory_mode = "cache"
        self.assertIs(self.host.allocator(), self.host.original)

    def test_failure_falls_back_to_prefaulted_shared(self):
        def shared(fd, size, flags):
            return mmap.mmap(-1, size)

        with (
            patch.object(
                self.host.mm,
                "_mmap_private_parallel_prefaulted",
                side_effect=OSError("no DONTFORK"),
            ),
            patch.object(
                self.host.mm, "_mmap_prefaulted", side_effect=shared
            ) as fallback,
        ):
            t = self.host.allocator().allocate((65, 19), torch.float32, "cpu")
            fallback.assert_called_once()
            self.assertEqual(t.shape, (65, 19))
            self.assertTrue(t.is_contiguous())
            self.assertEqual(t._sglang_host_mapping, "shared_anon")

    def test_original_registration_and_unlock_order(self):
        host = self.host.common
        events = []
        cudart = Mock()
        cudart.cudaHostRegister.side_effect = lambda *a: events.append("register") or 0
        cudart.cudaHostUnregister.side_effect = lambda *a: (
            events.append("unregister") or 0
        )
        with (
            patch.object(torch.cuda, "cudart", return_value=cudart),
            patch.object(
                host, "_mlock_host_buffer", side_effect=lambda t: events.append("lock")
            ),
            patch.object(
                host,
                "_munlock_host_buffer",
                side_effect=lambda t: events.append("unlock"),
            ),
        ):
            t = torch.empty(2049, dtype=torch.uint8, device="cpu")
            host._cuda_host_register(t)
            cudart.cudaHostRegister.assert_called_once_with(t.data_ptr(), 2049, 0)
            host._cuda_host_unregister(t)
            host._cuda_host_unregister(t)
            self.assertEqual(events, ["register", "lock", "unregister", "unlock"])

    @unittest.skipUnless(sys.platform == "linux", "Linux mmap policies")
    def test_each_page_resident_before_pin_even_without_thp(self):
        with patch.object(self.host.mm, "_MADV_HUGEPAGE", mmap.MADV_NOHUGEPAGE):
            t = self.host.allocator().allocate((9 * 2**20 + 1,), torch.uint8, "cpu")
        pages = (t.nbytes + mmap.PAGESIZE - 1) // mmap.PAGESIZE
        vec = (ctypes.c_ubyte * pages)()
        rc = ctypes.CDLL(None).mincore(
            ctypes.c_void_p(t.data_ptr()), ctypes.c_size_t(t.nbytes), vec
        )
        self.assertEqual(rc, 0)
        self.assertTrue(all(v & 1 for v in vec))

    @unittest.skipUnless(sys.platform == "linux", "Linux mmap policies")
    def test_pool_policy_does_not_leak(self):
        with patch.object(
            self.host.mm,
            "_mmap_private_parallel_prefaulted",
            wraps=self.host.mm._mmap_private_parallel_prefaulted,
        ) as allocate:
            os.environ["SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS"] = "1"
            self.host.allocator().allocate((4096,), torch.uint8, "cpu")
            self.host.common.HostTensorAllocator().allocate((4096,), torch.uint8, "cpu")
            self.assertEqual(allocate.call_count, 2)
            self.assertTrue(allocate.call_args_list[0].kwargs["touch_pages"])
            self.assertFalse(allocate.call_args_list[1].kwargs["touch_pages"])
            self.assertEqual(allocate.call_args_list[1].args[1], 1)

    @unittest.skipUnless(sys.platform == "linux", "Linux mmap policies")
    def test_mapping_lifetime_and_partial_final_page(self):
        for dtype in (torch.uint8, torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                base = self.host.allocator().allocate((8193, 513), dtype, "cpu")
                self.assertEqual(base.dtype, dtype)
                self.assertTrue(base.is_contiguous())
                self.assertEqual(base.sum().item(), 0)
                view = base.view(-1)
                del base
                view[-1] = 13
                self.assertEqual(view[-1].item(), 13)
                self.assertEqual(view[0].item(), 0)


if __name__ == "__main__":
    unittest.main()
