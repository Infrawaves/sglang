"""Small CPU-only transport boundary helpers shared by disaggregation tests."""

from concurrent.futures import Future
from types import SimpleNamespace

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
