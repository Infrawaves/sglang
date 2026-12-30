"""Top-k / top-p probability renormalization, resolved once per platform.

A name is ``None`` where the platform has no kernel for it.
"""

from functools import lru_cache

import torch

from sglang.srt.utils import is_cuda, is_hip, is_musa, is_npu, is_xpu
from sglang.utils import LazyImport

if is_cuda():
    # Resolved on first call: CUDA builds without FlashInfer must still import
    # this module.
    top_k_renorm_prob = LazyImport("flashinfer.sampling", "top_k_renorm_probs")
    top_p_renorm_prob = LazyImport("flashinfer.sampling", "top_p_renorm_probs")
elif is_hip():
    from sglang.kernels.ops.sampling.renorm_triton import (
        top_k_renorm_probs_triton as top_k_renorm_prob,
    )
    from sglang.kernels.ops.sampling.renorm_triton import (
        top_p_renorm_probs_triton as top_p_renorm_prob,
    )
elif is_npu():
    try:
        from sgl_kernel_npu.sample import top_k_renorm_prob, top_p_renorm_prob
    except ImportError:
        top_k_renorm_prob = None
        top_p_renorm_prob = None
elif is_musa() or is_xpu():
    try:
        from sgl_kernel import top_k_renorm_prob, top_p_renorm_prob
    except Exception:
        top_k_renorm_prob = None
        top_p_renorm_prob = None
else:
    top_k_renorm_prob = None
    top_p_renorm_prob = None


@lru_cache(maxsize=1)
def _flashinfer_top_p_op():
    # FlashInfer v0.7.2 sampling.py:601 uses empty_like, losing bucket storage.
    # Retire this adapter once the public top_p_renorm_probs accepts out=.
    if not is_cuda():
        return None
    try:
        from flashinfer import __version__
        from flashinfer.sampling import gen_sampling_module
    except ImportError:
        return None
    if __version__ != "0.7.2":
        return None
    try:
        return gen_sampling_module().build_and_load().top_p_renorm_probs
    except AttributeError:
        return None


def supports_top_p_renorm_into() -> bool:
    return _flashinfer_top_p_op() is not None


def _air_top_p_workspace_bytes(
    *, capacity: int, vocab_size: int, deterministic: bool
) -> int:
    # FlashInfer v0.7.2 sampling.py:top_p_renorm_probs / air_top_p.cuh:
    # align the radix length in FP32 elements, then each workspace region in bytes.
    def align256(n: int) -> int:
        return (n + 255) // 256 * 256

    counter_bytes = 384  # sizeof(Counter<float>)
    histogram_bins = 2048
    buf_len = max(256, align256(vocab_size // 32))
    hist_entry_size = 8 if deterministic else 4
    return (
        align256(counter_bytes * capacity)
        + align256(hist_entry_size * histogram_bins * capacity)
        + align256(4 * histogram_bins * capacity)  # count histogram
        + 2 * align256(4 * buf_len * capacity)
    )


def top_p_renorm_into(
    probs: torch.Tensor,
    top_ps: torch.Tensor,
    *,
    out: torch.Tensor,
    deterministic: bool,
) -> torch.Tensor:
    """Renormalize real rows into the prefix of a bucket-sized FP32 buffer."""
    op = _flashinfer_top_p_op()
    if op is None:
        raise RuntimeError("top_p_renorm_into requires CUDA and FlashInfer 0.7.2")
    rows, vocab_size = probs.shape
    capacity = out.shape[0]
    # The raw FFI takes float pointers and does not validate the output.
    if not (
        probs.dtype == out.dtype == top_ps.dtype == torch.float32
        and probs.is_cuda
        and probs.device == out.device == top_ps.device
        and probs.is_contiguous()
        and out.is_contiguous()
        and top_ps.is_contiguous()
        and out.shape == (capacity, vocab_size)
        and capacity >= rows > 0
        and top_ps.shape == (rows,)
    ):
        raise ValueError("Expected matching contiguous CUDA FP32 top-p buffers")

    nbytes = _air_top_p_workspace_bytes(
        capacity=capacity, vocab_size=vocab_size, deterministic=deterministic
    )
    workspace = torch.empty(nbytes, dtype=torch.uint8, device=probs.device)
    live_out = out[:rows]
    op(probs, live_out, top_ps, 0.0, deterministic, workspace)
    return live_out


__all__ = [
    "supports_top_p_renorm_into",
    "top_k_renorm_prob",
    "top_p_renorm_into",
    "top_p_renorm_prob",
]
