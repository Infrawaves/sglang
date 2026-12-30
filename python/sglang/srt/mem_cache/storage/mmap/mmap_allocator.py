import ctypes
import ctypes.util
import functools
import logging
import math
import mmap
import os
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Load libc once at module level so munmap is callable safely at GC/shutdown time.
# Resolve the SONAME via find_library so the allocator also works on systems
# whose libc is not named "libc.so.6" (e.g. musl / Alpine).
try:
    _libc_name = ctypes.util.find_library("c") or "libc.so.6"
    _libc = ctypes.CDLL(_libc_name, use_errno=True)
    _libc.mmap.restype = ctypes.c_void_p
    _libc.mmap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_long,
    ]
    _libc.munmap.restype = ctypes.c_int
    _libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    _libc.madvise.restype = ctypes.c_int
    _libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    _libc.memset.restype = ctypes.c_void_p
    _libc.memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
except OSError:
    _libc = None

# MAP_POPULATE is in Python's mmap module only since 3.11.
_MAP_POPULATE = getattr(mmap, "MAP_POPULATE", 0x08000)
# MAP_HUGETLB and MAP_HUGE_* are Linux-specific and not in Python's mmap module.
_MAP_HUGETLB = 0x40000
_MAP_HUGE_2MB = 21 << 26  # 0x1400000
_MAP_HUGE_1GB = 30 << 26  # 0x78000000
_MAP_FAILED = ctypes.c_void_p(-1).value
_MADV_POPULATE_WRITE = getattr(mmap, "MADV_POPULATE_WRITE", 23)
_MADV_DONTFORK = getattr(mmap, "MADV_DONTFORK", 10)
_MADV_HUGEPAGE = getattr(mmap, "MADV_HUGEPAGE", 14)
_MADV_NOHUGEPAGE = getattr(mmap, "MADV_NOHUGEPAGE", 15)
_PROT_RW = mmap.PROT_READ | mmap.PROT_WRITE


@functools.cache
def _thp_size() -> int:
    # ARM64 kernels with 16/64 KiB base pages can have much larger PMDs.
    try:
        path = Path("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size")
        size = int(path.read_text())
        if size >= mmap.PAGESIZE and size & (size - 1) == 0:
            return size
    except (OSError, ValueError):
        pass
    # On x86-64 and arm64 one page table contains PAGESIZE / 8 entries.
    return mmap.PAGESIZE * (mmap.PAGESIZE // 8)


@functools.cache
def _has_madv_populate_write() -> bool:
    """Whether this kernel implements MADV_POPULATE_WRITE (Linux 5.14+).

    Probed once on a single page. Probing on the real allocation is not an
    option: the answer decides how that allocation gets pre-faulted.
    """
    try:
        probe = mmap.mmap(
            -1,
            mmap.PAGESIZE,
            flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
            prot=_PROT_RW,
        )
    except OSError:
        return False
    try:
        probe.madvise(_MADV_POPULATE_WRITE)
        return True
    except (OSError, ValueError):
        return False
    finally:
        probe.close()


def _mmap_prefaulted(fileno: int, alloc_bytes: int, flags: int) -> mmap.mmap:
    """mmap `alloc_bytes` with every page already faulted in and writable.

    cudaHostRegister has to pin real, pre-faulted pages, so these mappings can
    never be handed back lazily. MAP_POPULATE and MADV_POPULATE_WRITE each give
    that guarantee on their own, but asking for both makes the kernel walk the
    whole mapping twice. Prefer the madvise, which additionally reports a
    failure (e.g. ENOMEM) instead of leaving pages quietly unpopulated, and fall
    back to MAP_POPULATE only where the kernel lacks it.
    """
    if _has_madv_populate_write():
        mm = mmap.mmap(fileno, alloc_bytes, flags=flags, prot=_PROT_RW)
        mm.madvise(_MADV_POPULATE_WRITE)
        return mm
    return mmap.mmap(fileno, alloc_bytes, flags=flags | _MAP_POPULATE, prot=_PROT_RW)


def _local_thp_headroom(alloc_bytes: int) -> bool:
    """Avoid synchronous THP compaction on a rank's already depleted NUMA node.

    Recheck per pool, after the other ranks' earlier allocations. This is
    a hint only: no reclaim, CPU affinity or NUMA policy changes. Retain
    5% of the node as a margin, and ignore file cache as immediately free
    memory. If locality cannot be established, use normal pages.
    """
    try:
        allowed = os.sched_getaffinity(0)
        for node in Path("/sys/devices/system/node").glob("node[0-9]*"):
            cpus = set()
            for item in (node / "cpulist").read_text().strip().split(","):
                bounds = item.split("-")
                cpus.update(range(int(bounds[0]), int(bounds[-1]) + 1))
            if not allowed.issubset(cpus):
                continue
            stats = {}
            for line in (node / "meminfo").read_text().splitlines():
                fields = line.split()
                if fields[2] in ("MemTotal:", "MemFree:"):
                    stats[fields[2]] = int(fields[3]) * 1024
            return stats["MemFree:"] >= alloc_bytes + stats["MemTotal:"] // 20
    except (AttributeError, IndexError, KeyError, ValueError, OSError):
        pass
    return False


def _prefault_ranges(
    base: int, size: int, threads: int, alignment: int
) -> list[tuple[int, int]]:
    """Split at absolute page boundaries, allowing short first and last pages."""
    # Only strictly interior boundaries can separate two workers. Clamp the
    # nearest split so there is still a boundary for each remaining worker.
    first = base // alignment + 1
    last = (base + size - 1) // alignment
    count = max(1, min(threads, last - first + 2))
    start = 0
    ranges = []
    for i in range(1, count):
        target = base + size * i // count
        nearest = (target + alignment // 2) // alignment
        split = max(first, min(nearest, last - (count - i - 1)))
        end = split * alignment - base
        ranges.append((start, end - start))
        start = end
        first = split + 1
    ranges.append((start, size - start))
    return ranges


def _mmap_private_parallel_prefaulted(
    alloc_bytes: int, num_threads: int, *, touch_pages: bool = False
) -> mmap.mmap:
    """Private anonymous THP mapping, prefaulted by `num_threads` threads.

    Shared (shmem) faults plateau at a few GB/s; private THP faults scale with
    threads. MAP_PRIVATE is safe to pin only with MADV_DONTFORK, which avoids COW
    after fork() moving the parent off the pinned page; so a fork()ed child
    cannot see this buffer.
    Pages are prefaulted before return, as cudaHostRegister requires.
    """
    if _libc is None:
        raise OSError("libc unavailable")
    if touch_pages:
        import numpy as np

    mm = mmap.mmap(
        -1, alloc_bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, prot=_PROT_RW
    )
    base = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    if _libc.madvise(base, alloc_bytes, _MADV_DONTFORK) != 0:
        errno = ctypes.get_errno()
        mm.close()
        raise OSError(errno, "madvise(MADV_DONTFORK): " + os.strerror(errno))
    # Best effort: the prefault loop covers base pages in either mode.
    hint = _MADV_HUGEPAGE
    if touch_pages and (
        envs.SGLANG_HICACHE_MOONCAKE_DISABLE_THP.get()
        or not _local_thp_headroom(alloc_bytes)
    ):
        hint = _MADV_NOHUGEPAGE
    if _libc.madvise(base, alloc_bytes, hint) != 0:
        errno = ctypes.get_errno()
        logger.warning(
            "HiCache madvise(%d) failed: %s. Continuing with kernel page policy.",
            hint,
            os.strerror(errno),
        )
        # The kernel may still use THP when NOHUGEPAGE was rejected.
        hint = _MADV_HUGEPAGE
    elif hint == _MADV_NOHUGEPAGE:
        logger.info(
            "HiCache private prefault: base pages (%d bytes) for %.2f GiB",
            mmap.PAGESIZE,
            alloc_bytes / 2**30,
        )

    alignment = mmap.PAGESIZE if hint == _MADV_NOHUGEPAGE else _thp_size()
    ranges = _prefault_ranges(base, alloc_bytes, num_threads, alignment)

    def _fault(rng):
        off, size = rng
        if touch_pages:
            # Fresh anonymous pages are already zeroed by the kernel. One
            # write per base page faults in writable memory even on a THP
            # miss. Do not use the huge-page stride for unaligned tails.
            pages = np.frombuffer(mm, dtype=np.uint8, offset=off, count=size)
            try:
                pages[:: mmap.PAGESIZE].fill(0)
            finally:
                del pages
            return
        # memset is faster than MADV_POPULATE_WRITE; ctypes releases the GIL.
        _libc.memset(base + off, 0, size)

    try:
        with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
            list(pool.map(_fault, ranges))
    except BaseException:
        mm.close()
        raise
    return mm


def _alloc_hugepage(n_bytes: int, alloc_bytes: int, extra_flags: int) -> ctypes.Array:
    """Call mmap via libc with hugepage flags and return an owning ctypes array.

    munmap fires automatically via weakref.finalize when the array is
    garbage-collected (i.e. when the tensor that wraps it is freed).
    """
    ptr = _libc.mmap(
        None,
        alloc_bytes,
        mmap.PROT_READ | mmap.PROT_WRITE,
        mmap.MAP_SHARED | mmap.MAP_ANONYMOUS | _MAP_POPULATE | extra_flags,
        -1,
        0,
    )
    if ptr is None or ptr == _MAP_FAILED:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    array = (ctypes.c_uint8 * n_bytes).from_address(ptr)
    weakref.finalize(array, _libc.munmap, ctypes.c_void_p(ptr), alloc_bytes)
    return array


def alloc_mmap(
    dims: tuple, dtype: torch.dtype, *, private_threads: int | None = None
) -> torch.Tensor:
    """Allocate a prefaulted host tensor. Private mappings require MADV_DONTFORK.

    A per-allocator thread count avoids changing the process-wide policy for
    unrelated pools. Set SGLANG_HUGEPAGE_SIZE=2MB or 1GB for explicit hugepages.

    The tensor owns the mapping; munmap fires when the tensor is freed.
    """
    # Re-read per call (not cached) so that envs.SGLANG_HUGEPAGE_SIZE.override()
    # works correctly in tests.
    hugepage_size = (envs.SGLANG_HUGEPAGE_SIZE.get() or "").strip().upper()
    n_bytes = math.prod(dims) * torch.empty([], dtype=dtype).element_size()

    if hugepage_size == "":
        page_size, extra_flags = mmap.PAGESIZE, 0
    elif hugepage_size == "2MB":
        page_size, extra_flags = 2 * 1024 * 1024, _MAP_HUGETLB | _MAP_HUGE_2MB
    elif hugepage_size == "1GB":
        page_size, extra_flags = 1024 * 1024 * 1024, _MAP_HUGETLB | _MAP_HUGE_1GB
    else:
        logger.warning(
            "Unrecognized SGLANG_HUGEPAGE_SIZE=%r; expected '2MB' or '1GB'. "
            "Falling back to plain page-size mmap.",
            envs.SGLANG_HUGEPAGE_SIZE.get(),
        )
        page_size, extra_flags = mmap.PAGESIZE, 0

    alloc_bytes = math.ceil(n_bytes / page_size) * page_size

    if extra_flags:
        if _libc is None:
            logger.error(
                "Hugepage mmap requested but libc.so.6 could not be loaded; "
                "falling back to plain mmap. SGLANG_HUGEPAGE_SIZE=%s will be ignored.",
                hugepage_size,
            )
        else:
            try:
                array = _alloc_hugepage(n_bytes, alloc_bytes, extra_flags)
                tensor = torch.frombuffer(
                    array, dtype=dtype, count=math.prod(dims)
                ).reshape(dims)
                tensor._sglang_host_mapping = "shared_hugetlb"
                return tensor
            except OSError as e:
                logger.error(
                    "Hugepage mmap via libc failed (%s); falling back to plain mmap. "
                    "SGLANG_HUGEPAGE_SIZE=%s will be ignored.",
                    e,
                    hugepage_size,
                )
        alloc_bytes = math.ceil(n_bytes / mmap.PAGESIZE) * mmap.PAGESIZE

    # Plain mmap path -- used directly when no hugepages requested, or as fallback.
    # torch.frombuffer keeps a reference to mm inside the tensor storage, so mm
    # stays alive until the tensor is freed and mmap.mmap.__del__ calls munmap.
    num_threads = (
        envs.SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS.get()
        if private_threads is None
        else private_threads
    )
    if num_threads > 0:
        try:
            mm = None
            if private_threads is not None and (
                envs.SGLANG_HICACHE_PREFETCH_BYTES.get()
                or envs.SGLANG_K31_SEED_RANK_BYTES.get()
            ):
                from .prefault import take_mapping

                mm = take_mapping(alloc_bytes)
            if mm is None:
                mm = _mmap_private_parallel_prefaulted(
                    alloc_bytes, num_threads, touch_pages=private_threads is not None
                )
            tensor = torch.frombuffer(mm, dtype=dtype, count=math.prod(dims)).reshape(
                dims
            )
            tensor._sglang_host_mapping = "private_anon"
            return tensor
        except OSError as e:
            logger.error(
                "Parallel private host allocation failed (%s); falling back to the "
                "shared prefaulted mmap.",
                e,
            )
    mm = _mmap_prefaulted(-1, alloc_bytes, mmap.MAP_SHARED | mmap.MAP_ANONYMOUS)
    tensor = torch.frombuffer(mm, dtype=dtype, count=math.prod(dims)).reshape(dims)
    tensor._sglang_host_mapping = "shared_anon"
    return tensor


def map_shm(
    fd: int,
    dims: tuple,
    dtype: torch.dtype,
    *,
    populate_shard: tuple[int, int],
) -> torch.Tensor:
    """Map shared pages and populate one shard; synchronize before pinning."""
    n_bytes = math.prod(dims) * torch.empty([], dtype=dtype).element_size()
    alloc_bytes = math.ceil(n_bytes / mmap.PAGESIZE) * mmap.PAGESIZE
    # Both sides derive dims from their own config; a mismatch must not map.
    actual_bytes = os.fstat(fd).st_size
    if actual_bytes != alloc_bytes:
        raise ValueError(
            f"Shared host buffer is {actual_bytes} bytes, expected {alloc_bytes} "
            f"for dims={dims} dtype={dtype}."
        )
    mm = mmap.mmap(fd, alloc_bytes, flags=mmap.MAP_SHARED, prot=_PROT_RW)
    try:
        _prefault_shm_shard(mm, index=populate_shard[0], count=populate_shard[1])
        return torch.frombuffer(mm, dtype=dtype, count=math.prod(dims)).reshape(dims)
    except Exception:
        mm.close()
        raise


def _prefault_shm_shard(mm: mmap.mmap, index: int, count: int) -> None:
    pages = len(mm) // mmap.PAGESIZE
    start = (pages * index // count) * mmap.PAGESIZE
    end = (pages * (index + 1) // count) * mmap.PAGESIZE
    if end > start:
        # No MAP_POPULATE fallback: each rank must fault only its own shard.
        mm.madvise(_MADV_POPULATE_WRITE, start, end - start)


def create_shm(dims: tuple, dtype: torch.dtype) -> int:
    """Create and size a shared buffer without allocating its physical pages."""
    hugepage_size = (envs.SGLANG_HUGEPAGE_SIZE.get() or "").strip().upper()
    n_bytes = math.prod(dims) * torch.empty([], dtype=dtype).element_size()

    # Note: hugepages are not directly supported with /dev/shm mmap files
    # without mounting hugetlbfs there, so we fall back to plain page size.
    if hugepage_size != "":
        logger.warning(
            "Hugepages are not supported with SHM allocator. "
            "Falling back to plain page-size mmap."
        )

    page_size = mmap.PAGESIZE
    alloc_bytes = math.ceil(n_bytes / page_size) * page_size

    # Create an anonymous shared memory file descriptor via memfd_create
    fd = None
    try:
        # MFD_CLOEXEC is standard on Linux 3.17+
        fd = os.memfd_create(
            f"sglang_host_pool_{uuid.uuid4().hex}",
            flags=getattr(os, "MFD_CLOEXEC", 1),
        )
    except (AttributeError, OSError):
        # Fallback to creating a file in /dev/shm if memfd_create is not supported
        shm_path = f"/dev/shm/sglang_host_pool_{uuid.uuid4().hex}.mmap"
        try:
            fd = os.open(shm_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            try:
                os.unlink(shm_path)
            except OSError:
                pass
        except Exception as e:
            raise OSError(f"Failed to create shm file: {e}")

    try:
        os.ftruncate(fd, alloc_bytes)
    except Exception:
        os.close(fd)
        raise
    return fd


def alloc_shm(dims: tuple, dtype: torch.dtype) -> tuple[torch.Tensor, int, mmap.mmap]:
    """Allocate and prefault a shared tensor; the caller owns the returned fd."""
    fd = create_shm(dims, dtype)
    try:
        mm = _mmap_prefaulted(fd, os.fstat(fd).st_size, mmap.MAP_SHARED)
    except Exception:
        os.close(fd)
        raise
    tensor = torch.frombuffer(mm, dtype=dtype, count=math.prod(dims)).reshape(dims)
    return tensor, fd, mm
