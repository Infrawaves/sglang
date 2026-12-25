"""Check multicast control flow and buffer layout without CUDA or a process group."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention.dsa import prefill_multicast_workspace as workspace
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestPrefillMulticastWorkspace(unittest.TestCase):
    def setUp(self):
        ranks = list(range(8, 16))
        self.tp = SimpleNamespace(
            ranks=ranks,
            world_size=8,
            rank_in_group=3,
            cpu_group=SimpleNamespace(group_name="tp"),
            all_gather_object=mock.Mock(side_effect=lambda value: [value] * 8),
        )
        self.parallel = SimpleNamespace(
            attn_tp_group=self.tp, dcp_group=self.tp, attn_dcp_rank=3, dcp_rank=3
        )
        self.enterContext(
            mock.patch.object(
                workspace.dist, "get_process_group_ranks", return_value=ranks
            )
        )
        self.capture = self.enterContext(
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            )
        )
        self.stream = self.enterContext(mock.patch.object(torch.cuda, "current_stream"))
        self.stream.return_value.cuda_stream = 1
        self.enterContext(mock.patch.object(workspace, "_KEY_BYTES", 8192))
        self.memory = torch.zeros(8192 + 4 * 2048 * 20 // 8, dtype=torch.uint8)
        self.calls = mock.Mock()
        self.handle = SimpleNamespace(
            barrier=self.calls.barrier,
            rank=3,
            multicast_ptr=65536,
            buffer_ptrs=[self.memory.data_ptr() - 256] * 8,
            buffer_size=self.memory.numel() + 256,
        )
        self.symm_mem = mock.Mock()
        self.symm_mem.rendezvous.return_value = self.handle
        self.reserve = self.enterContext(
            mock.patch.object(
                workspace,
                "_reserve",
                return_value=(self.memory, self.symm_mem, self.calls),
            )
        )

    def get(self):
        return workspace.get_workspace(self.parallel, self.memory.device)

    def test_capture_does_not_initialize_or_disable_workspace(self):
        self.capture.return_value = True
        self.assertIsNone(self.get())
        self.tp.all_gather_object.assert_not_called()
        self.capture.return_value = False
        self.assertIs(self.get(), self.get())
        self.symm_mem.rendezvous.assert_called_once()
        self.stream.return_value.cuda_stream = 2
        with self.assertRaises(RuntimeError):
            self.get()

    def test_wrong_rank_order_never_reserves(self):
        self.parallel.dcp_rank = 2
        self.assertIsNone(self.get())
        self.reserve.assert_not_called()

    def test_local_build_failure_is_shared(self):
        self.reserve.side_effect = RuntimeError("JIT failed")
        self.assertIsNone(self.get())
        self.tp.all_gather_object.assert_called_with(False)
        self.symm_mem.rendezvous.assert_not_called()

    def test_remote_failure_disables_rendezvous_for_group_lifetime(self):
        self.tp.all_gather_object.side_effect = lambda value: (
            [True] * 7 + [False] if value is True else [value] * 8
        )
        self.assertIsNone(self.get())
        self.assertIsNone(self.get())
        self.reserve.assert_called_once()
        self.symm_mem.rendezvous.assert_not_called()

    def test_missing_multicast_disables_workspace(self):
        self.handle.multicast_ptr = 0
        self.assertIsNone(self.get())
        self.tp.all_gather_object.assert_called_with(None)
        self.calls.barrier.assert_not_called()

    def test_different_allocation_offsets_disable_workspace(self):
        self.tp.all_gather_object.side_effect = lambda value: (
            [value] * 7 + [0] if value == 256 else [value] * 8
        )
        self.assertIsNone(self.get())
        self.calls.barrier.assert_not_called()

    def test_index_width_reserves_padding_sentinel(self):
        for width, expected in (
            (65535, 16),
            (65536, 17),
            (131071, 17),
            (131072, 18),
            (262143, 18),
            (262144, 20),
            (524288, 20),
        ):
            self.assertEqual(workspace._index_bits(width), expected)
        for width in (0, 524289):
            with self.assertRaises(ValueError):
                workspace._index_bits(width)

    def test_disjoint_buffers_and_barriers(self):
        state = self.get()
        lengths = torch.tensor([24], dtype=torch.int32)
        table = torch.zeros((1, 1), dtype=torch.int32)
        cache = torch.empty(1, 8448, dtype=torch.uint8)
        keys, scales = state.gather_pages(cache, table, lengths, 24, 24)
        self.assertEqual(keys.shape, (24, 128))
        self.assertEqual(scales.shape, (24, 4))
        self.assertEqual(scales.data_ptr(), self.memory.data_ptr() + 24 * 128)
        ptr = self.handle.multicast_ptr + 256
        self.calls.multicast_pages.assert_called_once_with(
            cache, table, lengths, ptr, 24, 3, 24
        )

        indices = torch.empty(2, 2048, dtype=torch.int32)
        output = torch.empty(4, 2048, dtype=torch.int32)
        state.collect_topk(indices, 1, output, 100000)
        self.calls.multicast_topk.assert_called_once_with(indices, ptr + 8192, 1, 4, 17)
        packed, dst, bits = self.calls.unpack_topk.call_args.args
        self.assertEqual(packed.data_ptr(), self.memory.data_ptr() + 8192)
        self.assertEqual(packed.nbytes, 4 * 2048 * 17 // 8)
        self.assertIs(dst, output)
        self.assertEqual(bits, 17)
        self.assertEqual(
            [call[0] for call in self.calls.mock_calls],
            [
                "barrier",
                "multicast_pages",
                "barrier",
                "barrier",
                "multicast_topk",
                "barrier",
                "unpack_topk",
            ],
        )


if __name__ == "__main__":
    unittest.main()
