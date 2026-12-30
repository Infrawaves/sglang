"""Host-side agreement for two-stage disaggregated prefill."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import PPProxyTensors


class PrefillRow(NamedTuple):
    rid: str
    prefix: int
    extend: int
    branch: int | None
    track: int | None


class PrefillLayout(NamedTuple):
    slot: int
    rows: tuple[PrefillRow, ...]
    last_chunk: bool

    @classmethod
    def capture(cls, slot: int, batch: ScheduleBatch) -> PrefillLayout:
        # Snapshot host metadata before launch. Req objects may be changed by
        # processing the previous microbatch before the control send.
        mask = batch.mamba_prefill_track_mask_cpu
        targets = batch.mamba_track_seqlens_cpu
        rows = tuple(
            PrefillRow(
                req.rid,
                batch.prefix_lens[i],
                batch.extend_lens[i],
                req.mamba_branching_seqlen,
                targets[i] if mask is not None and mask[i] else None,
            )
            for i, req in enumerate(batch.reqs)
        )
        if sum(r.extend for r in rows) != batch.extend_num_tokens:
            raise RuntimeError(f"PP prefill inconsistent local token count slot={slot}")
        return cls(slot, rows, batch.contains_last_prefill_chunk)

    def check_rows(self, other: PrefillLayout) -> None:
        if (self.slot, len(self.rows), self.last_chunk) != (
            other.slot,
            len(other.rows),
            other.last_chunk,
        ):
            raise RuntimeError(
                "PP prefill batch mismatch (slot, count, last_chunk) "
                f"PP0={(self.slot, len(self.rows), self.last_chunk)} "
                f"PP1={(other.slot, len(other.rows), other.last_chunk)}"
            )
        for i, (leader, local) in enumerate(zip(self.rows, other.rows)):
            if leader != local:
                # Do not log request identifiers, prompts or device slot IDs.
                raise RuntimeError(
                    f"PP prefill row mismatch slot={self.slot} row={i} "
                    f"same_request={leader.rid == local.rid} "
                    f"(prefix, extend, branch, track) PP0={leader[1:]} PP1={local[1:]}"
                )

    def check_proxy(self, proxy: PPProxyTensors, sent: int | None = None) -> int:
        # A graph bucket may include padding. It must still hold every
        # logical token, and reassembly must preserve the sender's shape.
        physical = proxy.tensors["hidden_states"].shape[0]
        logical = sum(r.extend for r in self.rows)
        if physical < logical or (sent is not None and physical != sent):
            raise RuntimeError(
                f"PP prefill proxy mismatch slot={self.slot} logical={logical} "
                f"physical={physical} sent={sent}"
            )
        return physical


class PrefillLayoutGuard:
    """One control message per turn, consumed before PP1 admits new requests."""

    def __init__(self):
        self.expected: PrefillLayout | None = None
        self.sent_rows: int | None = None
        self.by_rid: dict[str, PrefillRow] = {}

    def receive(self, message):
        # Keep the original idle fast path (empty dicts arrive as lists).
        if not isinstance(message, tuple):
            self.expected = self.sent_rows = None
            self.by_rid.clear()
            return message
        transfers, self.expected, self.sent_rows = message
        self.by_rid = {row.rid: row for row in self.expected.rows}
        if len(self.by_rid) != len(self.expected.rows):
            raise RuntimeError("PP prefill duplicate request in leader layout")
        return transfers

    def init_fresh_request(self, req: Req, cache) -> None:
        row = self.by_rid.get(req.rid)
        # Never rewind a live KV owner, or change the anchor of an in-flight
        # storage plan. Those cases still go through the final layout check.
        if (
            row is None
            or req.kv.holds_kv
            or req.session is not None
            or (req.storage_prefetch_last_match_len or 0) > row.prefix
            or (
                cache.buffer_pipeline is not None
                and cache.buffer_pipeline.has_staged(req.cache_request_handle)
            )
        ):
            req.init_next_round_input(cache)
            return
        # Cap the *lookup*, not the returned length: all state, lock anchors
        # and COW slots must come from a real local match at this boundary.
        core = getattr(cache, "tree_core", cache)
        limit = row.prefix + int(getattr(core, "is_eagle", False))
        req.init_next_round_input(cache, prefix_limit=limit)

    def align_checkpoints(self, reqs: list[Req]) -> None:
        # The bounded lookup may not see the FULL-only suffix which gave
        # PP0 its branch hint. Reuse the logical boundary, never a slot ID.
        for req in reqs:
            row = self.by_rid.get(req.rid)
            if row is not None and (req.prefix_len, req.extend_len) == (
                row.prefix,
                row.extend,
            ):
                req.mamba_branching_seqlen = row.branch

    def check_batch(self, slot: int, actual: PrefillLayout | None) -> None:
        if (self.expected is None) != (actual is None):
            raise RuntimeError(
                f"PP prefill activity mismatch slot={slot} "
                f"PP0={self.expected is not None} PP1={actual is not None}"
            )
        if self.expected is not None:
            self.expected.check_rows(actual)
