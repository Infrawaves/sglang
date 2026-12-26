"""DSA indexer top-k under SGLANG_ENABLE_DSA_CANONICAL_TOPK, prefill entries.

Each row must come out as the stable top-k by (score descending, position
ascending), written in ascending position with -1 last: the ragged entry adds
the row's offset, the packed entry maps through the page table. The DCP decode
merge is covered in test_dsa_dcp_topk_merge.py and its fallback in
test_dsa_dcp.py.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
    _topk_transform_v2_packed,
    _topk_transform_v2_ragged,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

TOPK = 2048
PAGE_SIZE = 64
REPEATS = 20
OUTSIDE_SCORE = 1e3  # beats every window score if a row reads past its window
# Every single-block template and its bounds, empty and short rows, and a row
# past the 2^20 limit of the cluster tie keys.
LENGTHS = [0, 1, 7, 2047, 2048, 2049, 5000, 8192, 8193, 16384, 16385, 40000]
LONG_LENGTH = (1 << 20) + 1000
KINDS = ["random", "all_equal", "signed_zeros", "neg_inf", "coarse_bin"]


def _scores(kind: str, n: int, g: torch.Generator) -> torch.Tensor:
    if kind == "random":
        return torch.randn(n, generator=g)
    if kind == "all_equal":
        return torch.full((n,), 0.5)
    if kind == "signed_zeros":
        # the cut falls among -0 and +0, which tie
        x = torch.zeros(n)
        x[0::2] = -0.0
        x[torch.randperm(n, generator=g)[: min(n // 4, 1000)]] = 1.0
        return x
    if kind == "neg_inf":
        # -inf scores are valid keys and tie at the cut
        x = torch.full((n,), float("-inf"))
        idx = torch.randperm(n, generator=g)[:1000]
        x[idx] = torch.randn(idx.numel(), generator=g)
        return x
    if kind == "coarse_bin":
        # a handful of distinct fp32 values in one coarse bin
        return 1.0 + torch.rand(n, generator=g) * 1e-6
    raise ValueError(kind)


def _reference(x: torch.Tensor) -> torch.Tensor:
    """[TOPK] int64 positions: stable top-k, ascending, -1 padded; -0 ties +0."""
    x = torch.where(x == 0, 0.0, x)
    top = torch.sort(-x, stable=True).indices[:TOPK].sort().values
    out = torch.full((TOPK,), -1, dtype=torch.int64)
    out[: top.numel()] = top
    return out


class _Rows:
    """One row per length, each window at an unaligned start (the kernels
    mask up to 3 columns ahead of it)."""

    def __init__(self, kind: str, lengths: list[int], seed: int):
        g = torch.Generator().manual_seed(seed)
        n_rows = len(lengths)
        starts = [i % 4 for i in range(n_rows)]
        width = (max(s + n for s, n in zip(starts, lengths)) + 3) // 4 * 4
        scores = torch.full((n_rows, width), OUTSIDE_SCORE)
        positions = []
        for i, (s, n) in enumerate(zip(starts, lengths)):
            x = _scores(kind, n, g)
            scores[i, s : s + n] = x
            positions.append(_reference(x))
        self.positions = torch.stack(positions)  # [rows, TOPK] int64, cpu
        self.scores = scores.cuda()
        self.lengths = torch.tensor(lengths, dtype=torch.int32, device="cuda")
        self.starts = torch.tensor(starts, dtype=torch.int32, device="cuda")
        self.offsets = (
            torch.arange(n_rows, dtype=torch.int32, device="cuda") * 100003
            + self.starts
        )
        pages = -(-max(max(lengths), 1) // PAGE_SIZE)
        self.row_to_batch = torch.arange(n_rows, dtype=torch.int32) % 2
        self.page_table = torch.stack(
            [torch.randperm(4 * pages, generator=g)[:pages] for _ in range(2)]
        ).to(torch.int32)

    def run(self, path: str) -> torch.Tensor:
        scores = self.scores.clone()  # the kernels write ahead of each window
        if path == "ragged":
            return _topk_transform_v2_ragged(
                scores, self.lengths, TOPK, self.offsets, self.starts
            )
        meta = SimpleNamespace(
            real_page_table=self.page_table.cuda(), page_size=PAGE_SIZE
        )
        return _topk_transform_v2_packed(
            scores,
            self.lengths,
            TOPK,
            meta,
            row_starts=self.starts,
            row_to_batch=self.row_to_batch.cuda(),
        )

    def expected(self, path: str) -> torch.Tensor:
        p = self.positions
        valid = p >= 0
        if path == "ragged":
            out = p + self.offsets.cpu().long()[:, None]
        else:
            table = self.page_table.long()[self.row_to_batch.long()]
            pages = torch.gather(table, 1, torch.where(valid, p, 0) // PAGE_SIZE)
            out = pages * PAGE_SIZE + p % PAGE_SIZE
        return torch.where(valid, out, -1).to(torch.int32)


def _first_bad_row(out: torch.Tensor, expect: torch.Tensor) -> str:
    bad = (out != expect).any(dim=1).nonzero().flatten().tolist()
    if not bad:
        return ""
    i = bad[0]
    j = int((out[i] != expect[i]).nonzero()[0])
    return f"row {i}, col {j}: got {out[i, j : j + 4].tolist()}, want {expect[i, j : j + 4].tolist()}"


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("path", ["ragged", "packed"])
@torch.inference_mode()
def test_canonical_topk(path: str, kind: str) -> None:
    """Every call returns the canonical rows: ties at the k-th score take the
    smallest positions and the order no longer follows thread timing."""
    rows = _Rows(kind, LENGTHS + [LONG_LENGTH], seed=KINDS.index(kind))
    expect = rows.expected(path)
    with envs.SGLANG_ENABLE_DSA_CANONICAL_TOPK.override(True):
        for call in range(REPEATS):
            out = rows.run(path).cpu()
            assert torch.equal(out, expect), (
                f"call {call}: {_first_bad_row(out, expect)}"
            )


@torch.inference_mode()
def test_canonical_ragged_cuda_graph() -> None:
    """A captured call replayed on new scores matches their canonical rows, so
    nothing depends on the scores seen at capture."""
    inputs = [_Rows(kind, LENGTHS, seed=7) for kind in ("random", "coarse_bin")]
    work = inputs[0].scores.clone()
    with envs.SGLANG_ENABLE_DSA_CANONICAL_TOPK.override(True):
        rows = inputs[0]
        _topk_transform_v2_ragged(  # loads the JIT modules before capture
            work.clone(), rows.lengths, TOPK, rows.offsets, rows.starts
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = _topk_transform_v2_ragged(
                work, rows.lengths, TOPK, rows.offsets, rows.starts
            )
    for rows in inputs[::-1] * 2:
        work.copy_(rows.scores)
        graph.replay()
        got, expect = out.cpu(), rows.expected("ragged")
        assert torch.equal(got, expect), _first_bad_row(got, expect)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
