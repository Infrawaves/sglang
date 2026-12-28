"""CPU-only checks for the prefill registration lifetime, no SGLang install needed."""

import gc
import importlib.util
import threading
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

source = (
    Path(__file__).resolve().parents[3]
    / "python/sglang/srt/disaggregation/mooncake/preregister.py"
)
spec = importlib.util.spec_from_file_location("preregister", source)
reg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reg)


class TestPreregistration(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            engine_rank=5,
            kv_data_ptrs=[10, 20, 30],
            kv_data_lens=[2, 4, 0],
            aux_data_ptrs=[70, 20],
            aux_data_lens=[4, 4],
            state_data_ptrs=[[10, 40], [50, 60]],
            state_data_lens=[[2, 4], [6, 0]],
        )
        self.engine = Mock(pd_registration_failed=False)
        self.engine.batch_register.return_value = 0
        self.engine.batch_deregister.return_value = 0
        self.bind = Mock()

    def attempt(self):
        return reg.preregister(self.engine, self.args, 5, self.bind)

    def test_overlap_and_handoff(self):
        started, release = threading.Event(), threading.Event()

        def register(ptrs, sizes):
            if len(ptrs) > 1:
                self.bind.assert_called_once_with(5)
                self.assertNotEqual(threading.current_thread(), threading.main_thread())
                started.set()
                self.assertTrue(release.wait(3))
            return 0

        self.engine.batch_register.side_effect = register
        with self.attempt() as pending:
            self.assertTrue(started.wait(3))
            self.assertFalse(pending.future.done())
            release.set()
            pending.finish(self.engine, self.args)
            with self.assertRaisesRegex(RuntimeError, "already consumed"):
                pending.finish(self.engine, self.args)
        self.assertEqual(
            [c.args for c in self.engine.batch_register.call_args_list],
            [([10, 20, 40, 50], [2, 4, 4, 6]), ([70], [4])],
        )
        self.assertEqual(
            reg.registerable_regions(self.args),
            [(10, 2), (20, 4), (70, 4), (40, 4), (50, 6)],
        )
        self.engine.batch_deregister.assert_not_called()

    def test_init_failure_waits_and_rolls_back(self):
        with self.assertRaisesRegex(ValueError, "cache"):
            with self.attempt() as pending:
                raise ValueError("cache")
        self.assertTrue(pending.future.done())
        self.engine.batch_deregister.assert_called_once_with([10, 20, 40, 50])

    def test_staging_failed_release_keeps_only_unconfirmed_owners(self):
        """An engine can outlive both the manager and the last local buffer."""

        class Buffer:
            pass

        self.engine.pd_staging_owners = {}
        refs = []
        staging = reg.StagingRegistrations(self.engine)
        for ptr in (100, 200, 300, 400):
            owner = Buffer()
            refs.append(weakref.ref(owner))
            staging.register(ptr, 64, owner)
        del owner
        self.engine.batch_deregister.side_effect = [0, -1, OSError("transport"), 0]
        with (
            self.assertLogs(reg.logger, level="ERROR"),
            self.assertRaisesRegex(RuntimeError, "restart required"),
        ):
            staging.release()
        del staging
        gc.collect()
        self.assertEqual(
            [ref() is not None for ref in refs], [False, True, True, False]
        )
        with self.assertRaisesRegex(RuntimeError, "restart required"):
            reg.register_pd_regions(self.engine, [(500, 64)])

    def test_no_aux(self):
        self.args.aux_data_ptrs = self.args.aux_data_lens = []
        with self.attempt() as pending:
            pending.finish(self.engine, self.args)
        self.assertEqual(self.engine.batch_register.call_count, 1)

    def test_unconsumed(self):
        with self.assertRaisesRegex(RuntimeError, "Unconsumed"):
            with self.attempt():
                pass
        self.engine.batch_deregister.assert_called_once()

    def test_error_code_is_fatal(self):
        self.engine.batch_register.return_value = -1
        with self.assertRaisesRegex(RuntimeError, "registration failed"):
            with self.attempt() as pending:
                pending.finish(self.engine, self.args)
        with self.assertRaisesRegex(RuntimeError, "restart required"):
            reg.register_pd_regions(self.engine, reg.registerable_regions(self.args))
        self.engine.batch_register.assert_called_once()
        self.engine.batch_deregister.assert_not_called()

    def test_aux_failure_rolls_back(self):
        self.engine.batch_register.side_effect = [0, -1]
        with self.assertRaisesRegex(RuntimeError, "registration failed"):
            with self.attempt() as pending:
                pending.finish(self.engine, self.args)
        self.engine.batch_deregister.assert_called_once_with([10, 20, 40, 50])

    def test_different_pool(self):
        with self.assertRaisesRegex(RuntimeError, "regions changed"):
            with self.attempt() as pending:
                self.args.state_data_lens[1][0] += 1
                pending.finish(self.engine, self.args)
        self.engine.batch_deregister.assert_called_once_with([10, 20, 40, 50])

    def test_different_engine(self):
        with self.assertRaisesRegex(RuntimeError, "engine"):
            with self.attempt() as pending:
                pending.finish(Mock(), self.args)
        self.engine.batch_deregister.assert_called_once()

    def test_device_failure_propagates(self):
        self.bind.side_effect = ValueError("device")
        with self.assertRaisesRegex(ValueError, "device"):
            with self.attempt() as pending:
                pending.finish(self.engine, self.args)
        self.engine.batch_register.assert_not_called()
        self.engine.batch_deregister.assert_not_called()

    def test_empty(self):
        self.args.kv_data_lens = [0, 0, 0]
        self.args.state_data_lens = [[0, 0], [0, 0]]
        with self.attempt() as pending:
            self.assertIsNone(pending)
        self.engine.batch_register.assert_not_called()


if __name__ == "__main__":
    unittest.main()
