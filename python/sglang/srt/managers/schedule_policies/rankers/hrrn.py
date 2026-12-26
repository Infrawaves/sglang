"""Highest response ratio next."""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Set

from sglang.srt.managers.schedule_policies.rankers.base import BaseRanker, QueueMatch

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache


class HrrnRanker(BaseRanker):
    match_plan = QueueMatch()
    falls_back_to_fcfs = True

    def __init__(self, tree_cache: Optional[BasePrefixCache] = None):
        self.tree_cache = tree_cache

    def cached_len(self, r: Req) -> int:
        cached = r.num_matched_prefix_tokens
        # Custom caches may lack buffer mode. Its staged end alone cannot
        # prove the device prefix still covers the fetch's anchor.
        pipeline = getattr(self.tree_cache, "buffer_pipeline", None)
        if pipeline is not None:
            fetch = pipeline.staged_prefetches.get(r.cache_request_handle)
            if fetch is not None and r.prefix_len >= fetch.matched_len:
                cached = max(cached, fetch.matched_len + fetch.num_tokens)
        return cached

    def sort(
        self,
        waiting_queue: List[Req],
        temporary_deprioritized: Set[int],
        *,
        processed_tokens: int = 0,
        running_reqs: Optional[List[Req]] = None,
    ) -> None:
        """Token-based aging: ratio = 1 + (processed_tokens - arrival_processed_tokens)
        / uncached, which equals classic HRRN's 1 + wait_sec / est_prefill_time
        when throughput is constant.

        ``processed_tokens`` is the scheduler's running count of prefilled tokens,
        snapshotted into ``arrival_processed_tokens`` when a request enters the
        waiting queue. A queue without prefill work omits it and gets rid order.
        """

        def _key(r: Req):
            rid = r.rid
            cached = self.cached_len(r)
            # A staged sibling loads its own copy without waiting for the leader.
            if rid in temporary_deprioritized and cached == r.num_matched_prefix_tokens:
                return (float("inf"), rid)
            uncached = len(r.origin_input_ids) - cached
            if uncached <= 0:
                # No prefill work; drain immediately.
                return (-float("inf"), rid)
            waited_tokens = max(0, processed_tokens - r.arrival_processed_tokens)
            ratio_delta = waited_tokens / uncached
            return (-ratio_delta, rid)

        waiting_queue.sort(key=_key)
