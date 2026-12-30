"""Linux CPU-only A/B. Run with no GPU device, two same-node CPUs and 512 MiB memlock.

Reproduce ShmHelper::allocate's normal memfd/ftruncate/MAP_POPULATE path.
The candidate executes SGLang's actual private HostTensorAllocator. Both call
the production mlock and munlock helpers, without CUDA or RDMA registration.
"""

import gc
import json
import math
import mmap
import os
import re
import resource
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_mooncake_host_prefault import HostModules  # noqa: E402

# Example K3.1 host pools, scaled down along the outer dimension only.
SHAPES = (
    ((10229056 // 256, 12, 1, 576), torch.uint8),
    ((159830 // 256, 12, 1, 8448), torch.uint8),
    ((776 // 256, 36, 1, 12, 128, 128), torch.float32),
    ((776 // 256, 36, 1, 3, 4608), torch.bfloat16),
)
MIB = 2**20


def locked_kib():
    return int(re.search(r"VmLck:\s+(\d+)", Path("/proc/self/status").read_text())[1])


def baseline(dims, dtype):
    size = math.prod(dims) * dtype.itemsize
    fd = os.memfd_create("mc-host-control", os.MFD_CLOEXEC)
    try:
        os.ftruncate(fd, size)
        buf = mmap.mmap(
            fd,
            size,
            flags=mmap.MAP_SHARED | mmap.MAP_POPULATE,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
        )
    finally:
        os.close(fd)
    return torch.frombuffer(buf, dtype=dtype).reshape(dims)


def verify(buffers, private):
    # Verify outside the measured region. A VMA may cover adjacent pools.
    addresses = {t.data_ptr() for t in buffers}
    maps = {}
    for line in Path("/proc/self/smaps").read_text().splitlines():
        if "-" in line.split()[0]:
            lo, hi = (int(s, 16) for s in line.split()[0].split("-"))
            selected = any(lo <= p < hi for p in addresses)
            if selected:
                maps[lo] = {}
        elif selected:
            if line.startswith("AnonHugePages:"):
                maps[lo]["thp"] = int(line.split()[1])
            if line.startswith("VmFlags:"):
                flags = line.split()[1:]
                assert "lo" in flags
                if private:
                    assert "dc" in flags, "private buffer lacks DONTFORK"
    placement = {}
    for line in Path("/proc/self/numa_maps").read_text().splitlines():
        if int(line.split()[0], 16) in maps:
            for node, n in re.findall(r"\bN(\d+)=(\d+)", line):
                placement[node] = placement.get(node, 0) + int(n)
    assert maps and placement
    return sum(v["thp"] for v in maps.values()), placement


def guard():
    if Path("/dev/nvidiactl").exists() or Path("/dev/nvidia0").exists():
        raise RuntimeError("Run inside a CPU-only sandbox")
    if len(os.sched_getaffinity(0)) > 2:
        raise RuntimeError("Restrict the sandbox to one or two CPU cores")
    for key, maximum in [("cpu", 5.0), ("io", 0.5), ("memory", 0.5)]:
        pressure = Path(f"/proc/pressure/{key}").read_text()
        if float(pressure.split()[1].split("=")[1]) > maximum:
            raise RuntimeError(f"Stop on {key} pressure")


def run(host, threads, shapes):
    guard()
    buffers = []
    initial = locked_kib()
    if threads:
        # This benchmark measures allocation, not the CUDA eligibility gate.
        allocator = host.common.HostTensorAllocator(private_threads=threads)
    total_alloc = total_lock = 0.0
    for dims, dtype in shapes:
        start = time.perf_counter_ns()
        tensor = (
            allocator.allocate(dims, dtype, "cpu") if threads else baseline(dims, dtype)
        )
        middle = time.perf_counter_ns()
        host.common._mlock_host_buffer(tensor)
        end = time.perf_counter_ns()
        total_alloc += (middle - start) / 1e6
        total_lock += (end - middle) / 1e6
        assert tensor.shape == dims and tensor.dtype == dtype and tensor.is_contiguous()
        buffers.append(tensor)
    del tensor
    expected = sum(math.ceil(t.nbytes / mmap.PAGESIZE) for t in buffers)
    assert (locked_kib() - initial) * 1024 == expected * mmap.PAGESIZE
    huge_kib, placement = verify(buffers, threads)
    assert sum(placement.values()) == expected, (placement, expected)
    for t in buffers:
        flat = t.view(-1)
        assert flat[0].item() == flat[-1].item() == 0
        flat[-1] = 23
        assert flat[-1].item() == 23
    del flat, t
    start = time.perf_counter_ns()
    for t in buffers:
        host.common._munlock_host_buffer(t)
    del t
    buffers.clear()
    free_ms = (time.perf_counter_ns() - start) / 1e6
    assert locked_kib() == initial
    return dict(
        alloc_ms=round(total_alloc, 3),
        lock_ms=round(total_lock, 3),
        total_ms=round(total_alloc + total_lock, 3),
        free_ms=round(free_ms, 3),
        thp_kib=huge_kib,
        pages=placement,
    )


def main():
    guard()
    torch.set_num_threads(1)
    host = HostModules()
    cpu = sorted(os.sched_getaffinity(0))
    modes = (0, 1, 2) if len(cpu) == 2 else (0, 1)
    initial = locked_kib()
    for mode in modes:
        run(host, mode, (((4 * MIB,), torch.uint8),))
    samples = {str(k): [] for k in modes}
    for i in range(6):
        order = modes[i % len(modes) :] + modes[: i % len(modes)]
        for mode in order if i < 3 else order[::-1]:
            samples[str(mode)].append(run(host, mode, SHAPES))
            time.sleep(0.18)
    gc.collect()
    assert locked_kib() == initial
    results = dict(
        cpus=cpu,
        threads_0="native memfd syscall equivalent",
        bytes=sum(math.prod(sh) * dt.itemsize for sh, dt in SHAPES),
        samples=samples,
        locked_delta_kib=locked_kib() - initial,
        max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        torch_version=torch.__version__,
    )
    for k, rows in samples.items():
        medians = {
            name: round(statistics.median(r[name] for r in rows), 3)
            for name in ("alloc_ms", "lock_ms", "total_ms", "free_ms", "thp_kib")
        }
        print("median", k, medians, flush=True)
    print("RESULT", json.dumps(results, separators=(",", ":")))


if __name__ == "__main__":
    main()
