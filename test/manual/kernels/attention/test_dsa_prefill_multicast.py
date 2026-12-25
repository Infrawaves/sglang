"""Regression checks on eight local SM100 GPUs.

Run with python test/manual/kernels/attention/test_dsa_prefill_multicast.py
"""

import os

import pytest
import torch
import torch.distributed as dist

from sglang.kernels.ops.attention.dsa import prefill_multicast as kernels
from sglang.test.kernels.utils import multigpu_pytest_main

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or any(
        torch.cuda.get_device_capability(i) != (10, 0)
        for i in range(min(8, torch.cuda.device_count()))
    ),
    reason="Requires SM100",
)


@pytest.fixture(scope="module")
def multicast_buffer():
    if os.getenv("WORLD_SIZE") != "8" or os.getenv("LOCAL_WORLD_SIZE") != "8":
        pytest.skip("Run the file directly to launch eight local workers")
    import torch.distributed._symmetric_memory as symm_mem

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    kernels.get_module()
    dist.init_process_group(backend="gloo")
    try:
        buf = symm_mem.empty((256 * 1024,), device=device, dtype=torch.uint8)
        handle = symm_mem.rendezvous(buf, dist.group.WORLD.group_name)
        # All ranks must agree before any rank enters a device barrier.
        offset = buf.data_ptr() - handle.buffer_ptrs[dist.get_rank()]
        offsets = [None] * dist.get_world_size()
        ready = handle.multicast_ptr and handle.rank == dist.get_rank()
        dist.all_gather_object(offsets, offset if ready else None)
        if None in offsets or len(set(offsets)) != 1:
            pytest.skip("Requires a common NVLink multicast mapping")
        yield buf, handle, handle.multicast_ptr + offset
        torch.cuda.synchronize()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("bits", [16, 17, 18, 20])
def test_canonical_topk(multicast_buffer, bits):
    buf, handle, ptr = multicast_buffer
    rank = dist.get_rank()
    rows = 17  # Deliberately uneven splits and nonzero write offsets.
    lo, hi = rows * rank // 8, rows * (rank + 1) // 8
    sentinel = (1 << bits) - 1
    data = torch.randint(
        sentinel,
        (rows, 2048),
        dtype=torch.int32,
        generator=torch.Generator().manual_seed(bits),
    )
    data[:, :3] = torch.tensor([-1, sentinel - 1, 0])
    if bits > 16:
        data[:, 3:5] = torch.tensor([65535, 65536])
    data[0].fill_(-1)
    local = data[lo:hi].cuda()
    buf.fill_(0)
    handle.barrier()
    kernels.multicast_topk(local, ptr, lo, rows, bits)
    handle.barrier()
    result = torch.empty_like(data, device="cuda")
    kernels.unpack_topk(buf[: rows * 2048 * bits // 8], result, bits)
    expected = data.masked_fill(data == -1, sentinel).sort(dim=1).values
    expected.masked_fill_(expected == sentinel, -1)
    torch.testing.assert_close(result.cpu(), expected)


@pytest.mark.parametrize("table_dtype", [None, torch.int32, torch.int64])
def test_index_keys_and_scales(multicast_buffer, table_dtype):
    buf, handle, ptr = multicast_buffer
    rank = dist.get_rank()
    # Each request starts at rank zero. Only one rank uses the second
    # physical page for the first request or gets a row for the second.
    sizes = [513, 1, 803]
    width = sum(sizes)
    lengths = torch.tensor(sizes, dtype=torch.int32, device="cuda")
    data = torch.randint(
        256, (width, 132), dtype=torch.uint8, generator=torch.Generator().manual_seed(7)
    ).cuda()
    shards = [req[rank::8] for req in data.split(sizes)]
    buf.fill_(0)
    if table_dtype is None:
        compact = torch.cat(shards)
        keys = compact[:, :128].contiguous()
        scales = compact[:, 128:].contiguous()
        handle.barrier()
        kernels.multicast_keys(keys, scales, lengths, ptr, width, rank, max(sizes))
    else:
        # Non-monotone page IDs and a wider row stride than the active table.
        pages = [[4, 2, 0], [3, 0, 0], [1, 5, 0]]
        table = torch.tensor(pages, dtype=table_dtype, device="cuda")[:, :2]
        cache = torch.zeros((6, 64 * 132), device="cuda", dtype=torch.uint8)
        for ids, shard in zip(pages, shards):
            for page, chunk in zip(ids, shard.split(64)):
                n = len(chunk)
                cache[page, : 64 * 128].view(64, 128)[:n] = chunk[:, :128]
                cache[page, 64 * 128 :].view(64, 4)[:n] = chunk[:, 128:]
        handle.barrier()
        kernels.multicast_pages(cache, table, lengths, ptr, width, rank, max(sizes))
    handle.barrier()
    keys = buf[: width * 128].view(width, 128)
    scales = buf[width * 128 : width * 132].view(width, 4)
    torch.testing.assert_close(keys, data[:, :128])
    torch.testing.assert_close(scales, data[:, 128:])


def test_visible_indices():
    lengths = torch.tensor([1, 3, 1025, 2047, 2048], dtype=torch.int32, device="cuda")
    offsets = torch.tensor([0, 4, 511, 12345, 100000], dtype=torch.int32, device="cuda")
    output = lengths.new_full((len(lengths) + 2, 2048), -42)
    kernels.fill_visible(lengths, offsets, output)
    cols = torch.arange(2048, dtype=torch.int32, device="cuda")
    expected = torch.where(cols < lengths[:, None], offsets[:, None] + cols, -1)
    torch.testing.assert_close(output[: len(lengths)], expected)
    assert torch.all(output[len(lengths) :] == -42)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(8,))
