"""Small CPU-only transport boundary helpers shared by disaggregation tests."""

import threading
from concurrent.futures import Future
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(
    est_time=0,
    suite="base-a-test-cpu",
    disabled="helper module - exported CPU transport boundary, not a test",
)


class CopyTransport:
    """Execute Mooncake transfer descriptors against registered CPU buffers."""

    def __init__(self, sources, destinations):
        self.sources = sources
        self.destinations = destinations
        self.bytes_sent = 0

    @staticmethod
    def _region(buffers, address, size):
        for buffer in buffers:
            raw = np.asarray(buffer).view(np.uint8).reshape(-1)
            offset = address - raw.ctypes.data
            if 0 <= offset and offset + size <= raw.nbytes:
                return raw[offset : offset + size]
        raise AssertionError("transfer descriptor exceeds a registered CPU buffer")

    def __call__(self, _session, blocks):
        for source, destination, size in blocks:
            self._region(self.destinations, destination, size)[:] = self._region(
                self.sources, source, size
            )
            self.bytes_sent += size
        return 0


@contextmanager
def _single_rank(backend="mooncake", *, cpu_group=None):
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_context, get_parallel

    with (
        get_context().override_server_args(
            host="127.0.0.1",
            disaggregation_transfer_backend=backend,
            enable_unified_memory=False,
            disaggregation_bootstrap_port=8998,
            disaggregation_decode_allocation_policy="early",
            enable_trace=False,
        ) as server_args,
        get_parallel().override(
            tp_rank=0,
            dp_rank=0,
            pp_rank=0,
            pp_group=None,
            attn_tp_group=SimpleNamespace(cpu_group=cpu_group),
            attn_tp_rank=0,
            attn_cp_rank=0,
            attn_dcp_rank=0,
            attn_dp_rank=0,
        ),
        envs.SGLANG_DISAGG_STAGING_BUFFER.override(False),
    ):
        yield server_args


def _make_manager(manager_type, mode, backend="mooncake"):
    """Initialize the real protocol state with no registered memory or live peers."""
    from sglang.srt.disaggregation.base.conn import KVArgs
    from sglang.srt.disaggregation.common import conn

    args = KVArgs()
    args.kv_cache_dtype_str = "bfloat16"
    args.page_size = 64
    args.engine_rank = args.pp_rank = args.system_dp_rank = args.gpu_id = 0
    args.num_draft_entries = 0
    args.ib_device = None
    args.kv_data_ptrs, args.kv_data_lens, args.kv_item_lens = [], [], []
    args.aux_data_ptrs, args.aux_data_lens, args.aux_item_lens = [], [], []
    args.state_data_ptrs, args.state_data_lens, args.state_item_lens = [], [], []
    args.state_types = []
    with (
        _single_rank(backend) as server_args,
        patch.object(conn, "get_local_ip_auto", return_value="127.0.0.1"),
        patch.object(
            conn,
            "get_zmq_socket_on_host",
            return_value=(17000, Mock(spec_set=["recv_multipart"])),
        ),
        patch.object(
            conn.requests, "put", return_value=SimpleNamespace(status_code=200)
        ),
    ):
        manager = manager_type(args, mode, server_args)
    # No socket was bound. Tests supply their own send/receive endpoints.
    manager._zmq_ctx.term()
    return manager


def make_prefill_kv_manager():
    from sglang.srt.disaggregation.common.conn import CommonKVManager
    from sglang.srt.disaggregation.mode import DisaggregationMode

    return _make_manager(CommonKVManager, DisaggregationMode.PREFILL)


def make_decode_kv_manager(test_case, **overrides):
    return test_case.enterContext(decode_kv_manager(**overrides))


@contextmanager
def decode_kv_manager(**overrides):
    from sglang.srt.disaggregation.common.conn import CommonKVManager
    from sglang.srt.disaggregation.mode import DisaggregationMode

    mgr = _make_manager(CommonKVManager, DisaggregationMode.DECODE)
    with mgr._bootstrap_executor, mgr._parallel_info_executor:
        for name, value in overrides.items():
            setattr(mgr, name, value)
        yield mgr


def make_mooncake_manager(*, decode_for=None):
    from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager

    return make_transport_manager(MooncakeKVManager, decode_for=decode_for)


def make_transport_manager(manager_type, *, decode_for=None):
    """Build a backend with empty registrations. Tests drive the worker loops."""
    from contextlib import ExitStack

    from sglang.srt.disaggregation.mode import DisaggregationMode
    from sglang.srt.disaggregation.mooncake import conn as mooncake
    from sglang.srt.disaggregation.nixl import conn as nixl
    from sglang.srt.environ import envs

    mode = (
        DisaggregationMode.PREFILL if decode_for is None else DisaggregationMode.DECODE
    )
    # Only intercept thread launches in the backend under construction. Other
    # executors and the test's own threads use the standard threading module.
    workers = SimpleNamespace(
        Lock=threading.Lock,
        RLock=threading.RLock,
        Event=threading.Event,
        Thread=lambda **kwargs: SimpleNamespace(start=lambda: None),
    )
    with ExitStack() as stack:
        if manager_type is mooncake.MooncakeKVManager:
            conn, backend = mooncake, "mooncake"
            stack.enter_context(
                patch.object(conn, "get_mooncake_transfer_engine", return_value=None)
            )
        elif manager_type is nixl.NixlKVManager:
            conn, backend = nixl, "nixl"
            stack.enter_context(
                patch.object(
                    conn.NixlTransport,
                    "create",
                    return_value=conn.NixlTransport(agent=None),
                )
            )
        else:
            # Imported only inside the calling test's mori_stub scope.
            from sglang.srt.disaggregation.mori import conn

            assert manager_type is conn.MoriKVManager
            backend = "mori"
            engine = SimpleNamespace(get_engine_desc=lambda: b"cpu")
            stack.enter_context(
                patch.object(
                    conn.MoriTransport,
                    "create",
                    return_value=conn.MoriTransport(engine=engine),
                )
            )
            stack.enter_context(
                patch.object(conn, "get_local_ip_auto", return_value="127.0.0.1")
            )
        stack.enter_context(patch.object(conn, "threading", workers))
        stack.enter_context(
            patch.object(
                manager_type, "_start_heartbeat_checker_thread", return_value=None
            )
        )
        stack.enter_context(envs.SGLANG_DISAGGREGATION_QUEUE_SIZE.override(1))
        stack.enter_context(envs.SGLANG_ENABLE_FAILED_SESSION_PROBE.override(False))
        manager = _make_manager(manager_type, mode, backend)
    # Only explicitly started listeners belong to the test's join set.
    if hasattr(manager, "_worker_threads"):
        manager._worker_threads.clear()
    if decode_for is not None:
        decode_for.addCleanup(manager._bootstrap_executor.shutdown, wait=True)
        decode_for.addCleanup(manager._parallel_info_executor.shutdown, wait=True)
    return manager


def make_transfer_queue(
    *, metadata_buffers=None, batch_result_processor=None, tree=None, cpu_group=None
):
    from sglang.srt.disaggregation.decode import DecodeTransferQueue
    from sglang.srt.disaggregation.utils import ReqToMetadataIdxAllocator
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.test.scheduler_test_utils import leaving_retirer

    scheduler = SimpleNamespace(
        spec_algorithm=SpeculativeAlgorithm.NONE,
        feed_watchdog=lambda: None,
        output_streamer=SimpleNamespace(
            stream_output=lambda reqs, return_logprob: None
        ),
        enable_hisparse=False,
        enable_decode_hicache=False,
        metrics_reporter=SimpleNamespace(enable_metrics=False),
        kv_checksum_computer=None,
        batch_result_processor=batch_result_processor,
    )
    if tree is None:
        tree = SimpleNamespace(
            req_to_token_pool=None,
            token_to_kv_pool_allocator=SimpleNamespace(storage=None),
        )
    with _single_rank(cpu_group=cpu_group):
        return DecodeTransferQueue(
            ReqToMetadataIdxAllocator(4),
            metadata_buffers,
            scheduler,
            leaving_retirer(),
            tree,
        )


def make_prealloc_queue():
    import torch

    from sglang.srt.disaggregation.decode import DecodePreallocQueue
    from sglang.srt.disaggregation.utils import MetadataBuffers, TransferBackend
    from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool

    with _single_rank() as args:
        pool = MHATokenToKVPool(
            size=32,
            page_size=1,
            dtype=torch.float32,
            head_num=1,
            head_dim=8,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
            enable_alt_stream=False,
        )
        allocator = TokenToKVPoolAllocator(
            32, torch.float32, "cpu", pool, need_sort=False
        )
        tree = SimpleNamespace(
            req_to_token_pool=ReqToTokenPool(4, 8, "cpu", False),
            token_to_kv_pool_allocator=allocator,
        )
        transfer = make_transfer_queue(tree=tree)
        scheduler = transfer.scheduler
        scheduler.tp_worker = SimpleNamespace(
            is_hybrid_swa=False,
            model_runner=SimpleNamespace(kv_cache_dtype_str="float32"),
        )
        scheduler.model_config = SimpleNamespace(num_hidden_layers=1)
        scheduler.random_seed = 0
        scheduler.server_args = args
        transfer.metadata_buffers = MetadataBuffers(
            4, 8, torch.float32, max_sampling_mask_tokens=0
        )
        return DecodePreallocQueue(
            req_to_token_pool=tree.req_to_token_pool,
            token_to_kv_pool_allocator=allocator,
            draft_token_to_kv_pool=None,
            req_to_metadata_buffer_idx_allocator=transfer.req_to_metadata_buffer_idx_allocator,
            metadata_buffers=transfer.metadata_buffers,
            scheduler=scheduler,
            request_retirer=transfer.request_retirer,
            transfer_queue=transfer,
            tree_cache=tree,
            gpu_id=0,
            bootstrap_port=8998,
            max_total_num_tokens=32,
            num_reserved_decode_tokens=0,
            transfer_backend=TransferBackend.FAKE,
            draft_kv_ring=None,
        )


def make_handoff_queue(
    metadata_buffers=None, *, logprob_processor=None, think_start_ids=None
):
    """Only the reasoning and logprob processors participate in first-token handoff."""
    from dataclasses import fields

    from sglang.srt.managers.scheduler_components.batch_result_processor import (
        SchedulerBatchResultProcessor,
    )

    components = dict.fromkeys(
        field.name for field in fields(SchedulerBatchResultProcessor)
    )
    components["model_config"] = SimpleNamespace(
        self_opened_think_start_ids=think_start_ids
    )
    components["logprob_result_processor"] = logprob_processor
    return make_transfer_queue(
        metadata_buffers=metadata_buffers,
        batch_result_processor=SchedulerBatchResultProcessor(**components),
    )


def prefill_info_stub(**overrides):
    """What ``try_ensure_parallel_info`` caches for a 1-rank prefill."""
    info = dict(
        attn_tp_size=1,
        attn_cp_size=1,
        pp_size=1,
        target_tp_rank=0,
        target_tp_ranks=[0],
        target_cp_ranks=[0],
        target_pp_ranks=[0],
        required_dst_info_num=1,
        required_prefill_response_num=1,
        decode_allocation_policy="early",
    )
    info.update(overrides)
    return SimpleNamespace(**info)


def complete_receiver_setup(receiver, timeout=5.0):
    """Wait out the receiver's in-flight bootstrap jobs, then let it publish
    the handshake on this (the scheduler's) thread."""
    for _, part in receiver._setup_parts or ():
        if isinstance(part, Future):
            part.result(timeout=timeout)
    receiver._advance_setup()
