"""CPU tests of the early HiCache reservation scope, without loading CUDA."""

import importlib.util
import mmap
import threading
import unittest
from pathlib import Path

path = (
    Path(__file__).resolve().parents[2]
    / "python/sglang/srt/mem_cache/storage/mmap/prefault.py"
)
spec = importlib.util.spec_from_file_location("prefault", path)
pre = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pre)


class TestPrefaultScope(unittest.TestCase):
    def setUp(self):
        self.maps = []

    def allocate(self, size):
        self.assertIsNot(threading.current_thread(), threading.main_thread())
        buf = mmap.mmap(-1, size)
        self.maps.append(buf)
        self.addCleanup(buf.close)
        return buf

    def test_exact_sizes_transfer_ownership_once(self):
        with pre.prefault_scope([4096, 8192], 12288, self.allocate):
            a = pre.take_mapping(4096)
            b = pre.take_mapping(8192)
            self.assertIsNone(pre.take_mapping(8192))
        self.assertEqual([len(a), len(b)], [4096, 8192])
        self.assertEqual([a, b], self.maps)
        self.assertIsNone(pre.take_mapping(4096))

    def test_partial_claim_and_mismatched_geometry(self):
        with pre.prefault_scope([4096, 8192, 4096], 16384, self.allocate):
            a = pre.take_mapping(4096)
            self.assertIsNone(pre.take_mapping(12288))
            self.assertIsNone(pre.take_mapping(4096))
        self.assertFalse(a.closed)
        self.assertTrue(all(b.closed for b in self.maps[1:]))

    def test_failure_during_capture(self):
        started = threading.Event()

        def allocate(size):
            started.set()
            return self.allocate(size)

        with self.assertRaisesRegex(RuntimeError, "graph failed"):
            with pre.prefault_scope([4096, 4096], 8192, allocate):
                self.assertTrue(started.wait(3))
                raise RuntimeError("graph failed")
        self.assertTrue(self.maps and all(m.closed for m in self.maps))
        self.assertIsNone(pre.take_mapping(4096))

    def test_failed_mapping_retries_synchronously(self):
        def fail(size):
            raise OSError("no mapping")

        with pre.prefault_scope([4096], 4096, fail):
            with self.assertLogs(pre.logger, level="WARNING"):
                self.assertIsNone(pre.take_mapping(4096))

    def test_no_cross_scope_theft(self):
        with pre.prefault_scope([4096], 4096, self.allocate):
            with self.assertRaises(ValueError):
                with pre.prefault_scope([4096], 4096, self.allocate):
                    self.fail()
            self.assertIsNotNone(pre.take_mapping(4096))

    def test_invalid_or_excessive_plan_never_allocates(self):
        for sizes in ([], [0], [-1], [4096, 4096]):
            with self.subTest(sizes=sizes), self.assertRaises(ValueError):
                with pre.prefault_scope(sizes, 4096, self.allocate):
                    self.fail()
        self.assertEqual(self.maps, [])


if __name__ == "__main__":
    unittest.main()
