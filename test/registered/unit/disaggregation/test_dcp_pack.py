import queue
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import KVPoll, StateType
from sglang.srt.disaggregation.common.dcp_pack import (
    dcp_pack_buffer_bytes,
    init_dcp_pack_buffers,
)
from sglang.srt.disaggregation.common.utils import (
    build_dcp_token_transfer_plan,
    dcp_pack_windows,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.nixl.conn import NixlKVManager, NixlKVSender
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.transport.base import Result, Status
from sglang.srt.disaggregation.utils import TransferBackend
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


def _plan(*, src, dst, page_size, dcp_size, dcp_rank, **kwargs):
    return build_dcp_token_transfer_plan(
        np.asarray(src, dtype=np.int32),
        np.asarray(dst, dtype=np.int32),
        physical_page_size=page_size,
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
        **kwargs,
    )


class TestDcpCollapsedDraftPlan(CustomTestCase):
    def test_collapsed_draft_takes_the_target_rows(self):
        # Rank 2 owns positions 2 and 6: rows 4, 8 map to 14, 15 on page 7.
        plan = _plan(
            src=[5, 2, 11, 4],
            dst=[7],
            page_size=2,
            dcp_size=4,
            dcp_rank=2,
            num_kv_tokens=8,
            draft_rows_collapsed=True,
        )
        self.assertEqual(plan.target_src_token_indices.tolist(), [4, 8])
        self.assertEqual(plan.target_dst_token_indices.tolist(), [14, 15])
        self.assertEqual(plan.draft_src_token_indices.tolist(), [4, 8])
        self.assertEqual(plan.draft_dst_token_indices.tolist(), [14, 15])


class TestDcpPackWindows(CustomTestCase):
    def test_windows_split_the_chunk_from_its_first_token(self):
        page_size, dcp_size, max_tokens, prefix = 64, 4, 256, 256
        # Not the first send: tokens [prefix + 128, prefix + 828), last page partial.
        src_page_offset, num_kv_tokens = 2, 700
        src = np.arange(100, 111)
        dst = np.arange(500, 504)
        windows = dcp_pack_windows(
            src_page_offset,
            num_kv_tokens,
            page_size=page_size,
            max_tokens=max_tokens,
        )
        self.assertEqual(
            windows,
            [
                (slice(0, 4), 2, 256),
                (slice(4, 8), 6, 256),
                (slice(8, 11), 10, 188),
            ],
        )
        for dcp_rank in range(dcp_size):
            with self.subTest(dcp_rank=dcp_rank):
                kwargs = dict(
                    dst=dst,
                    page_size=page_size,
                    dcp_size=dcp_size,
                    dcp_rank=dcp_rank,
                    decode_prefix_len=prefix,
                )
                whole = _plan(
                    src=src,
                    src_page_offset=src_page_offset,
                    num_kv_tokens=num_kv_tokens,
                    **kwargs,
                )
                parts = [
                    _plan(
                        src=src[pages],
                        src_page_offset=offset,
                        num_kv_tokens=tokens,
                        **kwargs,
                    )
                    for pages, offset, tokens in windows
                ]
                for field in (
                    "target_src_token_indices",
                    "target_dst_token_indices",
                    "draft_src_token_indices",
                    "draft_dst_token_indices",
                ):
                    np.testing.assert_array_equal(
                        np.concatenate([getattr(p, field) for p in parts]),
                        getattr(whole, field),
                    )

    def test_no_limit_is_one_window(self):
        self.assertEqual(
            dcp_pack_windows(3, 700, page_size=64, max_tokens=None),
            [(slice(None), 3, 700)],
        )


class TestDcpCachedPrefixSend(CustomTestCase):
    def test_cached_prefix_fits_pack_capacity_and_preserves_pages_and_state(self):
        """Bound DCP sends by the allocation without splitting TP sends on the same worker."""
        total, page_size, token_bytes = 2055, 64, 16
        mgr = object.__new__(NixlKVManager)
        mgr.kv_args = SimpleNamespace(
            kv_item_lens=[page_size * token_bytes],
            num_draft_entries=0,
            page_size=page_size,
            gpu_id=0,
            kv_data_ptrs=[0x2000],
            state_sub_pools=[None, None],
            state_types=[StateType.MAMBA, StateType.DSA],
        )
        mgr._dcp_pack_buffers = None
        mgr._dcp_pack_max_tokens = None
        mgr.transfer_queues = [queue.Queue()]
        mgr.disaggregation_mode = DisaggregationMode.PREFILL
        mgr.enable_staging = False
        mgr.state_item_lens_sums = [8, 16]
        mgr._register_staging_memory = Mock()
        mgr.request_status = {}
        mgr._deferred_ack_targets = {}
        mgr._deferred_ack_poisoned_rooms = set()
        mgr._staging_outstanding = {}
        mgr.is_dummy_cp_rank = False
        mgr.enable_all_cp_ranks_for_transfer = False

        def allocate(size, *args, **kwargs):
            return SimpleNamespace(
                buffer=torch.empty(size, dtype=torch.uint8),
                get_ptr=lambda: 0x1000,
                get_size=lambda: size,
                fits=lambda n: n <= size,
                get_gather_stream=Mock(),
                producer_stream=Mock(),
            )

        with (
            get_context().override_server_args(chunked_prefill_size=250, device="cuda"),
            patch(
                "sglang.srt.disaggregation.common.staging_handler._get_custom_mem_pool",
                return_value=(None, None),
            ),
            patch(
                "sglang.srt.disaggregation.common.dcp_pack.StagingBuffer",
                side_effect=allocate,
            ),
        ):
            mgr._init_dcp_pack_buffers_once(dcp_size=4)
        self.assertEqual(mgr._dcp_pack_max_tokens, 256)
        mgr._register_staging_memory.assert_called_once_with(0x1000, 256 * token_bytes)
        mgr.decode_kv_args_table = {
            "dcp": SimpleNamespace(
                dst_dcp_size=4,
                dst_dcp_rank=2,
                dst_draft_rows_dcp_collapsed=False,
                dcp_token_item_lens=[token_bytes],
                requires_dcp_relayout=True,
            ),
            "tp": SimpleNamespace(requires_dcp_relayout=False),
        }
        for peer, prefix in (("dcp", 0), ("dcp", 256), ("tp", 0), ("tp", 256)):
            with (
                self.subTest(peer=peer, decode_prefix=prefix),
                get_context().override_server_args(dp_size=1),
            ):
                remote = SimpleNamespace(
                    agent_name=peer,
                    dst_port=1234,
                    decode_prefix_len=prefix,
                    dst_kv_indices=np.arange(
                        50, 50 + (total - prefix + 255) // 256, dtype=np.int32
                    ),
                )
                mgr.transfer_infos = {1: {peer: remote}}
                sender = NixlKVSender(mgr, "unused", 1)
                mgr.update_status(1, KVPoll.WaitingForInput)
                sender.init((total - prefix + page_size - 1) // page_size, 3)
                req = SimpleNamespace(
                    rid="cached-prefix",
                    bootstrap_host="127.0.0.1",
                    kv=SimpleNamespace(req_pool_idx=0),
                    origin_input_ids=[0] * total,
                    extend_end=total,
                    start_send_idx=prefix,
                    disagg_decode_prefix_len=prefix,
                    disagg_kv_sender=sender,
                )
                scheduler = SimpleNamespace(
                    enable_staging=False,
                    token_to_kv_pool_allocator=SimpleNamespace(
                        storage=None,
                        page_size=page_size,
                        translate_kv_indices_for_transfer=lambda x: x,
                        state_ids=lambda sub_pool: IdSpace(key=(sub_pool, None)),
                    ),
                    req_to_token_pool=SimpleNamespace(
                        req_to_token=torch.arange(total).reshape(1, -1),
                        req_index_to_mamba_index_mapping=torch.tensor([17]),
                        state_sub_pool="mamba",
                    ),
                    disagg_metadata_buffers=Mock(),
                    disagg_prefill_bootstrap_queue=SimpleNamespace(kv_manager=mgr),
                    disaggregation_mode=DisaggregationMode.PREFILL,
                    transfer_backend=TransferBackend.NIXL,
                    kv_checksum_computer=None,
                )
                SchedulerDisaggregationPrefillMixin._send_kv(scheduler, req, total)
                # Both peers get a single final send. The DCP worker windows only KV.
                chunk = mgr.transfer_queues[0].get_nowait()
                self.assertTrue(mgr.transfer_queues[0].empty())
                self.assertTrue(chunk.is_last_chunk)
                self.assertEqual(chunk.prefill_aux_index, 3)
                self.assertEqual(chunk.num_kv_tokens, total - prefix)
                pages = np.arange(prefix // page_size, 33)
                self.assertEqual(chunk.index_slice, slice(0, len(pages)))
                np.testing.assert_array_equal(chunk.prefill_kv_indices, pages)
                self.assertEqual(int(chunk.state_indices[0][0]), 17)
                np.testing.assert_array_equal(chunk.state_indices[1], pages)
                if peer == "tp":
                    continue

                # The native sender reads the packed rows asynchronously. A new
                # gather may overwrite this rank's slice only after completion.
                pending = set()
                plans = []

                def gather(ptrs, rows, pack, *args):
                    self.assertFalse(pending)
                    self.assertEqual(pack.storage_offset(), 2 * 64 * token_bytes)
                    self.assertLessEqual(pack.numel(), 64 * token_bytes)
                    self.assertEqual(pack.numel(), rows.numel() * token_bytes)

                def post(name, dst_info, plan, packed, *, pack_buffer):
                    self.assertIsNotNone(packed)
                    self.assertEqual(packed[0], [0x1000 + 2 * 64 * token_bytes])
                    np.testing.assert_array_equal(
                        packed[1], np.arange(len(plan.target_src_token_indices))
                    )
                    plans.append(plan)
                    handle = object()
                    pending.add(handle)
                    return [handle]

                def status(handle):
                    pending.remove(handle)
                    return Result(Status.DONE)

                mgr.send_kvcache_dcp = post
                mgr.transport = SimpleNamespace(status=status)
                with (
                    patch(
                        "sglang.srt.disaggregation.common.dcp_pack.device_stream_context",
                        return_value=nullcontext(),
                    ),
                    patch(
                        "sglang.srt.disaggregation.common.dcp_pack.copy_mla_rows_into_pack",
                        side_effect=gather,
                    ) as copy_rows,
                ):
                    self.assertTrue(
                        mgr._send_kvcache_dcp_windows(chunk, [remote], 0, [])
                    )
                self.assertFalse(pending)
                self.assertEqual(len(plans), (total - prefix + 255) // 256)
                self.assertEqual(copy_rows.call_count, len(plans))
                src = np.arange(prefix + 2, total, 4)
                np.testing.assert_array_equal(
                    np.concatenate([p.target_src_token_indices for p in plans]), src
                )
                np.testing.assert_array_equal(
                    np.concatenate([p.target_dst_token_indices for p in plans]),
                    50 * page_size + np.arange(len(src)),
                )
                np.testing.assert_array_equal(
                    np.concatenate([p.draft_src_token_indices for p in plans]),
                    np.arange(prefix, total),
                )


class TestHostTensorIndicesEvent(CustomTestCase):
    def test_indices_event_comes_from_the_scheduler_device_module(self):
        """The D2H indices event is created and recorded on the scheduler's device.

        A sender that takes host-tensor indices gets a pinned host copy plus an
        event the transfer worker waits on. Building that event with torch.cuda
        crashes every non-CUDA prefill scheduler on its first KV send.
        """
        page_size, total = 64, 128
        stream = object()

        class _Event:
            def record(self, recorded_on):
                self.recorded_on = recorded_on

        sender = SimpleNamespace(
            supports_host_tensor_indices=True,
            kv_mgr=SimpleNamespace(
                enable_all_cp_ranks_for_transfer=False,
                kv_shard_size=1,
                kv_args=SimpleNamespace(state_types=[], state_sub_pools=[]),
            ),
            send=Mock(),
        )
        req = SimpleNamespace(
            rid="host-indices",
            bootstrap_host="127.0.0.1",
            kv=SimpleNamespace(req_pool_idx=0),
            origin_input_ids=[0] * (total + 1),
            extend_end=total,
            start_send_idx=0,
            disagg_decode_prefix_len=0,
            disagg_kv_sender=sender,
        )
        scheduler = SimpleNamespace(
            enable_staging=False,
            tree_cache=SimpleNamespace(supports_prefix_sharing=lambda: False),
            device_module=SimpleNamespace(Event=_Event, current_stream=lambda: stream),
            token_to_kv_pool_allocator=SimpleNamespace(
                storage=None,
                page_size=page_size,
                translate_kv_indices_for_transfer=lambda x: x,
            ),
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.arange(total).reshape(1, -1)
            ),
        )
        SchedulerDisaggregationPrefillMixin._send_kv(scheduler, req, total)
        event = sender.send.call_args.kwargs["indices_event"]
        self.assertIsNone(sender.send.call_args.args[1])
        self.assertIsInstance(event, _Event)
        self.assertIs(event.recorded_on, stream)
        np.testing.assert_array_equal(sender.send.call_args.args[0], [0, 1])

    def test_sharded_sender_gets_completed_indices_before_filtering(self):
        # CP-TP sharing does not set enable_all_cp_ranks_for_transfer. Shard
        # filtering still runs in send(), before a worker could wait for D2H.
        page_size, total = 64, 5
        manager = SimpleNamespace(
            enable_all_cp_ranks_for_transfer=False,
            kv_shard_size=4,
            kv_args=SimpleNamespace(state_types=[], state_sub_pools=[]),
        )
        sender = SimpleNamespace(
            supports_host_tensor_indices=True,
            kv_mgr=manager,
            send=Mock(),
        )
        req = SimpleNamespace(
            rid="sharded-host-indices",
            bootstrap_host="10.0.0.1",
            kv=SimpleNamespace(req_pool_idx=0),
            origin_input_ids=[0] * total,
            extend_end=total,
            start_send_idx=0,
            disagg_kv_sender=sender,
        )
        scheduler = SimpleNamespace(
            enable_staging=False,
            token_to_kv_pool_allocator=SimpleNamespace(
                page_size=page_size,
                translate_kv_indices_for_transfer=lambda x: x,
                storage=None,
            ),
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.arange(5 * page_size, 5 * page_size + total).reshape(
                    1, -1
                )
            ),
            disagg_metadata_buffers=Mock(),
            disagg_prefill_bootstrap_queue=SimpleNamespace(kv_manager=manager),
            disaggregation_mode=DisaggregationMode.PREFILL,
            transfer_backend=TransferBackend.NIXL,
            kv_checksum_computer=None,
        )
        with patch(
            "sglang.srt.disaggregation.prefill.async_d2h",
            side_effect=AssertionError("shard filtering cannot read an async copy"),
        ):
            SchedulerDisaggregationPrefillMixin._send_kv(scheduler, req, total)
        self.assertIsInstance(sender.send.call_args.args[0], np.ndarray)
        np.testing.assert_array_equal(sender.send.call_args.args[0], [5])
        self.assertNotIn("indices_event", sender.send.call_args.kwargs)


class TestDcpPackBufferBytes(CustomTestCase):
    def test_sizes_fixed_regions_for_each_dcp_rank(self):
        self.assertEqual(
            dcp_pack_buffer_bytes(
                [64 * 16, 64 * 16],
                page_size=64,
                max_tokens=10,
                dcp_size=4,
            ),
            4 * 3 * (16 + 16),
        )

    def test_rejects_invalid_item_lens(self):
        with self.assertRaisesRegex(ValueError, "at least one page"):
            dcp_pack_buffer_bytes([0], page_size=64, max_tokens=8)
        with self.assertRaisesRegex(ValueError, "page-aligned"):
            dcp_pack_buffer_bytes([100], page_size=64, max_tokens=8)


class TestInitDcpPackBuffers(CustomTestCase):
    """XPU falls back to per-token copies; indexed CUDA uses the rank's GPU."""

    _KV_ARGS = SimpleNamespace(
        kv_item_lens=[64 * 16], page_size=64, num_draft_entries=0, gpu_id=3
    )

    def test_non_triton_device_gets_no_buffers(self):
        register_fn = Mock()
        with patch(
            "sglang.srt.disaggregation.common.dcp_pack.StagingBuffer"
        ) as staging_buffer:
            buffers = init_dcp_pack_buffers(
                register_fn, self._KV_ARGS, 2, 4, 64, device_type="xpu"
            )

        self.assertEqual(buffers, [])
        staging_buffer.assert_not_called()
        register_fn.assert_not_called()

    def test_cuda_buffers_use_the_bare_device_type_and_gpu_id(self):
        with (
            patch(
                "sglang.srt.disaggregation.common.dcp_pack.StagingBuffer"
            ) as staging_buffer,
            patch(
                "sglang.srt.disaggregation.common.staging_handler._get_custom_mem_pool",
                return_value=(None, None),
            ),
        ):
            buffers = init_dcp_pack_buffers(
                Mock(), self._KV_ARGS, 2, 4, 64, device_type="cuda:0"
            )

        self.assertEqual(len(buffers), 2)
        self.assertEqual(staging_buffer.call_args.args[1], "cuda:3")


class TestTryDcpPack(CustomTestCase):
    def test_try_pack_uses_requested_region_and_dense_indices(self):
        """A gather must fit its rank region even when the total buffer has space."""
        dim = 4
        kv = torch.arange(16 * dim, dtype=torch.float32).view(16, 1, dim)
        item_len = int(kv[0].nbytes)
        pack = torch.zeros(8 * item_len, dtype=torch.uint8)
        gather_stream = Mock()
        buf = type(
            "Buf",
            (),
            {
                "buffer": pack,
                "fits": lambda self, n: n <= pack.numel(),
                "get_ptr": lambda self: 0x1000,
                "get_size": lambda self: pack.numel(),
                "get_gather_stream": lambda self: gather_stream,
                "producer_stream": lambda self: Mock(),
            },
        )()
        src = np.array([1, 5, 9, 13], dtype=np.int64)
        pack_offset = 4 * item_len
        mgr = object.__new__(NixlKVManager)
        mgr.kv_args = SimpleNamespace(kv_data_ptrs=[kv.data_ptr()], num_draft_entries=0)
        dst = SimpleNamespace(
            dst_dcp_rank=1, dst_dcp_size=2, dcp_token_item_lens=[item_len]
        )
        with (
            patch(
                "sglang.srt.disaggregation.common.dcp_pack.device_stream_context",
                return_value=nullcontext(),
            ),
            patch(
                "sglang.srt.disaggregation.common.dcp_pack.copy_mla_rows_into_pack"
            ) as copy_mock,
        ):
            packed = mgr._pack_dcp_rank_once(buf, dst, src, {})
            dst.dst_dcp_size = 4
            overflow = mgr._pack_dcp_rank_once(buf, dst, src, {})

        self.assertIsNone(overflow)
        gather_stream.synchronize.assert_called_once_with()
        self.assertIsNotNone(packed)
        ptrs, indices = packed
        self.assertEqual(ptrs, [0x1000 + pack_offset])
        np.testing.assert_array_equal(indices, np.arange(4))
        pack_view = copy_mock.call_args.args[2]
        self.assertEqual(pack_view.storage_offset(), pack_offset)
        self.assertEqual(pack_view.numel(), src.size * item_len)


if __name__ == "__main__":
    unittest.main()
