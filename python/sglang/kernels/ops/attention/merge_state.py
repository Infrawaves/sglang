from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def merge_state_kernel(
    output,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE] v_merged
    output_lse,  # [NUM_TOKENS, NUM_HEADS] s_merged
    prefix_output,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE] v_a
    prefix_lse,  # [NUM_TOKENS, NUM_HEADS] s_a
    suffix_output,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE] v_b
    suffix_lse,  # [NUM_TOKENS, NUM_HEADS] s_b
    HEAD_SIZE: tl.constexpr,
    PADDED_HEAD_SIZE: tl.constexpr,
    OUTPUT_LSE: tl.constexpr,
):
    token_idx = tl.program_id(0)
    num_tokens = tl.num_programs(0)
    head_idx = tl.program_id(1)
    num_heads = tl.num_programs(1)

    p_lse = tl.load(prefix_lse + token_idx * num_heads + head_idx)
    s_lse = tl.load(suffix_lse + token_idx * num_heads + head_idx)
    p_lse = float("-inf") if p_lse == float("inf") else p_lse
    s_lse = float("-inf") if s_lse == float("inf") else s_lse

    max_lse = tl.maximum(p_lse, s_lse)
    p_lse = p_lse - max_lse
    s_lse = s_lse - max_lse
    out_se = tl.exp(p_lse) + tl.exp(s_lse)

    if OUTPUT_LSE:
        out_lse = tl.log(out_se) + max_lse
        tl.store(output_lse + token_idx * num_heads + head_idx, out_lse)

    head_arange = tl.arange(0, PADDED_HEAD_SIZE)
    head_mask = head_arange < HEAD_SIZE
    p_out = tl.load(
        prefix_output
        + token_idx * num_heads * HEAD_SIZE
        + head_idx * HEAD_SIZE
        + head_arange,
        mask=head_mask,
    )
    s_out = tl.load(
        suffix_output
        + token_idx * num_heads * HEAD_SIZE
        + head_idx * HEAD_SIZE
        + head_arange,
        mask=head_mask,
    )

    p_scale = tl.exp(p_lse) / out_se
    s_scale = tl.exp(s_lse) / out_se
    out = p_out * p_scale + s_out * s_scale
    tl.store(
        output + token_idx * num_heads * HEAD_SIZE + head_idx * HEAD_SIZE + head_arange,
        out,
        mask=head_mask,
    )


def merge_state_triton(
    prefix_output: torch.Tensor,
    prefix_lse: torch.Tensor,
    suffix_output: torch.Tensor,
    suffix_lse: torch.Tensor,
    output: Optional[torch.Tensor] = None,
    output_lse: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    # Avoid creating new tensors if they are already provided
    if output is None:
        output = torch.empty_like(prefix_output)
    if output_lse is None:
        output_lse = torch.empty_like(prefix_lse)

    num_tokens = output.shape[0]
    num_query_heads = output.shape[1]
    head_size = output.shape[2]
    padded_head_size = triton.next_power_of_2(head_size)

    merge_state_kernel[(num_tokens, num_query_heads)](
        output,
        output_lse,
        prefix_output,
        prefix_lse,
        suffix_output,
        suffix_lse,
        head_size,
        padded_head_size,
        output_lse is not None,
    )
    return output, output_lse


@triton.jit
def _merge_state_into_kernel(
    output,  # [NUM_ROWS, HEAD_SIZE], updated in place
    output_lse,  # [NUM_ROWS], natural log, updated in place
    suffix_output,  # [NUM_ROWS, HEAD_SIZE]
    suffix_lse,  # [NUM_ROWS]
    HEAD_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    p_lse = tl.load(output_lse + row)
    s_lse = tl.load(suffix_lse + row)
    # Every warp reads output_lse, which is overwritten in place below; without this
    # barrier a late warp can weight its columns with the merged LSE instead.
    tl.debug_barrier()
    max_lse = tl.maximum(p_lse, s_lse)
    # Two empty states keep zero output and -inf LSE instead of NaN.
    shift = tl.where(max_lse == float("-inf"), 0.0, max_lse)
    p_w = tl.exp(p_lse - shift)
    s_w = tl.exp(s_lse - shift)
    total = p_w + s_w

    cols = tl.arange(0, BLOCK)
    mask = cols < HEAD_SIZE
    p_out = tl.load(output + row * HEAD_SIZE + cols, mask=mask).to(tl.float32)
    s_out = tl.load(suffix_output + row * HEAD_SIZE + cols, mask=mask).to(tl.float32)
    # A zero weight drops its state even if its output is not finite.
    acc = tl.where(p_w > 0, p_out * p_w, 0.0) + tl.where(s_w > 0, s_out * s_w, 0.0)
    acc = tl.where(total > 0, acc / total, 0.0)
    tl.store(
        output + row * HEAD_SIZE + cols,
        acc.to(output.dtype.element_ty),
        mask=mask,
    )
    tl.store(
        output_lse + row,
        tl.where(total > 0, tl.log(total) + shift, float("-inf")),
    )


def merge_state_into_triton(
    output: torch.Tensor,
    output_lse: torch.Tensor,
    suffix_output: torch.Tensor,
    suffix_lse: torch.Tensor,
) -> None:
    """Merge a natural-log attention state into ``output``/``output_lse`` in place.

    Outputs are contiguous [tokens, heads, dim] and LSEs [tokens, heads] float32.
    Rows that are empty in both states stay zero with -inf LSE.
    """
    assert output.shape == suffix_output.shape
    assert output_lse.shape == suffix_lse.shape == output.shape[:-1]
    assert output_lse.dtype == suffix_lse.dtype == torch.float32
    assert all(
        t.is_contiguous() for t in (output, output_lse, suffix_output, suffix_lse)
    )
    rows = output_lse.numel()
    if rows == 0:
        return
    head_size = output.shape[-1]
    _merge_state_into_kernel[(rows,)](
        output,
        output_lse,
        suffix_output,
        suffix_lse,
        HEAD_SIZE=head_size,
        BLOCK=triton.next_power_of_2(head_size),
    )
