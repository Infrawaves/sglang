"""DSpark compact verify: the per-DP verify tier and budget ride the MLP sync.

Covers the scheduler-side half of the DP tier (local report, rank-0 selection,
budget adoption) and the worker's gating. GPU parity (greedy static vs compact)
lives with the GPU suites.
"""

import random
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.scheduler_components import dp_attn  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (  # noqa: E402
    DecodeCudaGraphRunner,
    ragged_verify_slot_buckets,
)
from sglang.srt.runtime_context import get_context, get_flags  # noqa: E402
from sglang.srt.speculative.dspark_components import dspark_planner  # noqa: E402
from sglang.srt.speculative.dspark_components.dspark_planner import (  # noqa: E402
    DSparkVerifyPlanner,
    dp_global_verify_tier_num_tokens,
    dp_rank0_verify_budget,
    local_verify_tier_num_tokens,
)
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (  # noqa: E402
    DSparkWorkerV2,
)
from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

_WIDTH = 6  # gamma + 1


class _CompactDpTest(CustomTestCase):
    def setUp(self):
        super().setUp()
        config = get_context().override_server_args(
            tp_size=2,
            attn_dp_size=2,
            disable_overlap_schedule=False,
            speculative_dspark_align_verify_tokens_to_graph_tier=False,
        )
        config.install()
        self.addCleanup(config.restore)


def _planner(*, dp_tier: bool = True, verify_all: bool = False, budget=10):
    table = (
        dspark_planner.SpsCostTable([1], [100.0], 384)
        if verify_all
        else dspark_planner.SpsCostTable([1, 384], [150.0, 90.0], 384)
    )
    model_runner = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(
            req_generation=torch.zeros(64, dtype=torch.int64)
        )
    )
    with (
        dspark_planner.envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"),
        dspark_planner.envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.override(not dp_tier),
        get_flags().dp.override(enabled=True),
        patch.object(
            dspark_planner, "build_sps_cost_table", new=lambda **kwargs: table
        ),
    ):
        planner = DSparkVerifyPlanner(
            draft_model=SimpleNamespace(confidence_head=object()),
            gamma=_WIDTH - 1,
            model_runner=model_runner,
            device="cpu",
            tp_rank=0,
            verify_num_draft_tokens=_WIDTH,
            tp_sync=dspark_planner.SpecTpSync(SimpleNamespace(world_size=1)),
        )
    # Each rank sees its own relayed confidence. Fix only the host cost decision.
    host = planner._budget_planner
    host.compute_budget = lambda **kwargs: budget
    host.note_non_decode_step = Mock(wraps=host.note_non_decode_step)
    return planner


def _future(ready=True):
    def resolve(batch):
        if not ready:
            return None
        return SimpleNamespace(
            confidence=torch.ones(batch.batch_size(), _WIDTH - 1),
            generation=torch.zeros_like(batch.req_pool_indices_cpu),
        )

    return SimpleNamespace(resolve_confidence_cpu=resolve)


def _batch(bs: int = 8, mode: ForwardMode = ForwardMode.DECODE):
    return SimpleNamespace(
        spec_info=SimpleNamespace(verify_token_budget="unset"),
        forward_mode=mode,
        is_extend_in_batch=False,
        batch_size=lambda: bs,
        req_pool_indices_cpu=torch.arange(bs),
        spec_verify_tier_num_tokens=-1,
        spec_verify_token_budget_presync=None,
        spec_verify_budget_presync=False,
        global_spec_verify_tier_num_tokens=None,
        global_spec_verify_token_budget_enc=None,
    )


class TestPreSyncBudget(_CompactDpTest):
    def test_records_budget_and_local_tier(self):
        planner, batch = _planner(budget=10), _batch(bs=8)
        planner.prepare_verify_budget_pre_sync(batch, _future())
        self.assertTrue(batch.spec_verify_budget_presync)
        self.assertEqual(batch.spec_info.verify_token_budget, 10)
        self.assertEqual(batch.spec_verify_token_budget_presync, 10)
        self.assertEqual(batch.spec_verify_tier_num_tokens, 8 + 10)

    def test_noop_without_dp_tier(self):
        planner, batch = _planner(dp_tier=False), _batch()
        with patch.object(
            planner, "_budget_from_resolved", wraps=planner._budget_from_resolved
        ) as resolve:
            planner.prepare_verify_budget_pre_sync(batch, _future())
        self.assertFalse(batch.spec_verify_budget_presync)
        resolve.assert_not_called()

    def test_noop_on_non_decode(self):
        for mode in (ForwardMode.EXTEND, ForwardMode.IDLE):
            planner, batch = _planner(), _batch(mode=mode)
            planner.prepare_verify_budget_pre_sync(batch, _future())
            self.assertFalse(batch.spec_verify_budget_presync)

    def test_verify_all_reports_uniform_tier(self):
        # Verify-all serves the uniform layout, so the reported tier must be
        # bs * width or idle DP ranks would replay a smaller graph.
        planner, batch = _planner(verify_all=True, budget=3), _batch(bs=5)
        planner.prepare_verify_budget_pre_sync(batch, _future())
        self.assertEqual(batch.spec_verify_tier_num_tokens, 5 * _WIDTH)

    def test_missing_budget_reports_sentinel(self):
        planner, batch = _planner(), _batch()
        planner.prepare_verify_budget_pre_sync(batch, _future(ready=False))
        self.assertEqual(batch.spec_verify_tier_num_tokens, -1)
        self.assertEqual(dp_attn.local_spec_verify_tier(batch), (-1, 0))


class TestRunBatchBudget(_CompactDpTest):
    def _gathered(self, batch, *, tiers, budgets_enc):
        batch.global_spec_verify_tier_num_tokens = tiers
        batch.global_spec_verify_token_budget_enc = budgets_enc

    def test_adopts_rank0_budget_and_tier(self):
        planner, batch = _planner(budget=10), _batch(bs=8)
        planner.prepare_verify_budget_pre_sync(batch, _future())
        # This rank sits in DP 2, whose attention-TP rank 0 saw budget 4.
        self._gathered(batch, tiers=[18, 0, 12, 30], budgets_enc=[11, 0, 5, 23])
        with patch.object(
            dspark_planner, "get_parallel", return_value=SimpleNamespace(attn_dp_rank=2)
        ):
            planner.prepare_verify_budget(batch, _future())
        self.assertEqual(batch.spec_info.verify_token_budget, 4)
        self.assertEqual(batch.spec_verify_tier_num_tokens, 12)
        self.assertFalse(batch.spec_verify_budget_presync)
        self.assertEqual(planner._dp_budget_override_count, 1)
        planner._budget_planner.note_non_decode_step.assert_called_once()

    def test_rank0_without_budget_wins(self):
        planner, batch = _planner(budget=10), _batch(bs=8)
        planner.prepare_verify_budget_pre_sync(batch, _future())
        self._gathered(batch, tiers=[-1, 18], budgets_enc=[0, 11])
        with patch.object(
            dspark_planner, "get_parallel", return_value=SimpleNamespace(attn_dp_rank=0)
        ):
            planner.prepare_verify_budget(batch, _future())
        self.assertIsNone(batch.spec_info.verify_token_budget)
        self.assertEqual(batch.spec_verify_tier_num_tokens, -1)

    def test_matching_budget_is_not_an_override(self):
        planner, batch = _planner(budget=10), _batch(bs=8)
        planner.prepare_verify_budget_pre_sync(batch, _future())
        self._gathered(batch, tiers=[18, 6], budgets_enc=[11, 1])
        with patch.object(
            dspark_planner, "get_parallel", return_value=SimpleNamespace(attn_dp_rank=0)
        ):
            planner.prepare_verify_budget(batch, _future())
        self.assertEqual(batch.spec_info.verify_token_budget, 10)
        self.assertEqual(planner._dp_budget_override_count, 0)
        planner._budget_planner.note_non_decode_step.assert_not_called()

    def test_decode_without_pre_sync_is_verify_all(self):
        planner, batch = _planner(budget=10), _batch()
        with patch.object(
            planner, "_budget_from_resolved", wraps=planner._budget_from_resolved
        ) as resolve:
            planner.prepare_verify_budget(batch, _future())
        resolve.assert_not_called()
        self.assertIsNone(batch.spec_info.verify_token_budget)
        self.assertEqual(batch.spec_verify_tier_num_tokens, -1)

    def test_extend_clears_stale_pre_sync_flag(self):
        planner, batch = _planner(), _batch()
        batch.spec_verify_budget_presync = True
        batch.forward_mode = ForwardMode.EXTEND
        planner.prepare_verify_budget(batch, _future())
        self.assertFalse(batch.spec_verify_budget_presync)
        planner._budget_planner.note_non_decode_step.assert_called_once()

    def test_without_dp_tier_computes_locally(self):
        planner, batch = _planner(dp_tier=False, budget=7), _batch(bs=4)
        with patch.object(
            dspark_planner,
            "get_dp_tp_group",
            return_value=SimpleNamespace(world_size=1),
        ):
            planner.prepare_verify_budget(batch, _future())
        self.assertEqual(batch.spec_info.verify_token_budget, 7)
        self.assertEqual(batch.spec_verify_tier_num_tokens, 4 + 7)


class TestMlpSyncCarriesTier(CustomTestCase):
    def test_local_report(self):
        self.assertEqual(dp_attn.local_spec_verify_tier(None), (0, 0))
        idle = SimpleNamespace(forward_mode=ForwardMode.IDLE)
        self.assertEqual(dp_attn.local_spec_verify_tier(idle), (0, 0))
        not_prepared = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        self.assertEqual(dp_attn.local_spec_verify_tier(not_prepared), (-1, 0))
        prepared = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            spec_verify_budget_presync=True,
            spec_verify_token_budget_presync=5,
            spec_verify_tier_num_tokens=13,
        )
        self.assertEqual(dp_attn.local_spec_verify_tier(prepared), (13, 6))
        prepared.spec_verify_token_budget_presync = None
        self.assertEqual(dp_attn.local_spec_verify_tier(prepared), (13, 0))

    def test_budget_encoding_round_trip(self):
        self.assertIsNone(dp_rank0_verify_budget(budget_enc=[0, 7], dp_rank=0))
        self.assertEqual(dp_rank0_verify_budget(budget_enc=[0, 1], dp_rank=1), 0)
        self.assertEqual(dp_rank0_verify_budget(budget_enc=[0, 7], dp_rank=1), 6)

    def test_neutral_row_equals_fallback(self):
        # Both tier columns are neutral on idle and inactive ranks. The
        # departure flag in the last column is independent of the tier.
        info = _info(num_tokens=0, tier=0, budget_enc=0)
        local = info._get_local_tensor(device="cpu")
        fallback = info._get_fallback_tensor(device="cpu")
        self.assertEqual(local.numel(), fallback.numel())
        self.assertEqual(int(local[15:17].abs().sum()), 0)
        self.assertEqual(int(fallback[15:17].abs().sum()), 0)

    def test_gather_reads_each_dp_attention_tp_rank0(self):
        dp_size, attn_tp = 2, 4
        rows = []
        for dp in range(dp_size):
            for tp in range(attn_tp):
                # Ranks 1..3 report something else: only rank 0 may count.
                tier = 18 + dp if tp == 0 else 999
                budget_enc = 11 + dp if tp == 0 else 0
                rows.append(_info(num_tokens=8, tier=tier, budget_enc=budget_enc))
        gathered_info = _all_gather(rows, dp_size=dp_size, attn_tp=attn_tp)
        self.assertEqual(gathered_info.global_spec_verify_tier_num_tokens, [18, 19])
        self.assertEqual(gathered_info.global_spec_verify_token_budget_enc, [11, 12])

        batch = SimpleNamespace()
        dp_attn._update_gather_batch(batch, gathered_info, require_mlp_tp_gather=True)
        self.assertEqual(batch.global_spec_verify_tier_num_tokens, [18, 19])
        self.assertEqual(batch.global_spec_verify_token_budget_enc, [11, 12])


class TestRankAgreementUnderRacyBudgets(_CompactDpTest):
    def test_every_rank_ends_on_one_tier_and_dp_local_budget(self):
        # Each rank's host may or may not see the relayed confidence (event
        # query), so local budgets can differ inside a DP. After the MLP sync
        # every rank of a DP must hold the same budget, and every rank of every
        # DP the same global tier.
        rng = random.Random(1101)
        for _ in range(300):
            dp_size, attn_tp = rng.randint(1, 8), rng.choice([1, 2, 4])
            bs_per_dp = [rng.choice([0, rng.randint(1, 64)]) for _ in range(dp_size)]
            batches, rows = [], []
            for dp in range(dp_size):
                for _tp in range(attn_tp):
                    bs = bs_per_dp[dp]
                    if bs == 0:
                        batches.append(None)
                        rows.append(_info(num_tokens=0, tier=0, budget_enc=0))
                        continue
                    budget = rng.choice([None, rng.randint(0, bs * (_WIDTH - 1))])
                    planner, batch = _planner(budget=budget), _batch(bs=bs)
                    planner.prepare_verify_budget_pre_sync(
                        batch, _future(ready=budget is not None)
                    )
                    tier, budget_enc = dp_attn.local_spec_verify_tier(batch)
                    batches.append((planner, batch))
                    rows.append(_info(num_tokens=bs, tier=tier, budget_enc=budget_enc))
            gathered_info = _all_gather(rows, dp_size=dp_size, attn_tp=attn_tp)
            global_tier = dp_global_verify_tier_num_tokens(
                global_tier_num_tokens=gathered_info.global_spec_verify_tier_num_tokens
            )
            for index, entry in enumerate(batches):
                if entry is None:
                    continue
                dp = index // attn_tp
                planner, batch = entry
                dp_attn._update_gather_batch(
                    batch, gathered_info, require_mlp_tp_gather=True
                )
                with patch.object(
                    dspark_planner,
                    "get_parallel",
                    return_value=SimpleNamespace(attn_dp_rank=dp),
                ):
                    planner.prepare_verify_budget(batch, _future())
                rank0_planner, rank0_batch = batches[dp * attn_tp]
                self.assertEqual(
                    batch.spec_info.verify_token_budget,
                    rank0_batch.spec_info.verify_token_budget,
                )
                self.assertEqual(
                    dp_global_verify_tier_num_tokens(
                        global_tier_num_tokens=batch.global_spec_verify_tier_num_tokens
                    ),
                    global_tier,
                )
            if global_tier is not None:
                # The shared tier covers every DP's packed verify rows.
                for dp in range(dp_size):
                    if bs_per_dp[dp] == 0:
                        continue
                    _, rank0_batch = batches[dp * attn_tp]
                    budget = rank0_batch.spec_info.verify_token_budget
                    self.assertLessEqual(
                        local_verify_tier_num_tokens(
                            bs=bs_per_dp[dp],
                            verify_token_budget=budget,
                            verify_num_draft_tokens=_WIDTH,
                            min_verify_len=1,
                        ),
                        global_tier,
                    )


class _VerifyRank:
    """State consumed by the worker's DP gates, without loading draft weights."""

    def __init__(self, *, dp_synced=True, gather=True, runner=None):
        self._dp_synced_verify = dp_synced
        self._compact_attention_dp = False
        self._verify_planner = SimpleNamespace(
            dp_tier_gather_enabled=gather, is_compact_mode=True
        )
        self.device = torch.device("cpu")
        self.verify_num_draft_tokens = _WIDTH
        self.model_runner = SimpleNamespace(decode_cuda_graph_runner=runner)

    def _dp_verify_tier_num_tokens(self, batch):
        return DSparkWorkerV2._dp_verify_tier_num_tokens(self, batch)

    def _use_uniform_eager_verify(self, batch):
        return DSparkWorkerV2._use_uniform_eager_verify(self, batch)


class _CaptureGrid:
    """The token tiers and slot counts available to the rank during replay."""

    ragged_verify_mode = True
    reserve_ragged_padding_slot = True
    captured_req_width = _WIDTH

    def __init__(self, max_bs):
        self.max_bs = max_bs
        self.capture_num_tokens = sorted({240, 384, max_bs * _WIDTH})
        self._ragged_slots_by_tokens = {
            g: ragged_verify_slot_buckets(g, _WIDTH, max_bs)
            for g in self.capture_num_tokens
        }

    def _ragged_graph_slots(self, num_tokens, max_bs):
        return DecodeCudaGraphRunner._ragged_graph_slots(self, num_tokens, max_bs)


class TestWorkerDpTierGate(_CompactDpTest):
    def _batch(self, **overrides):
        fields = dict(
            global_num_tokens=[8, 0, 5],
            global_spec_verify_tier_num_tokens=[18, 0, 12],
            is_extend_in_batch=False,
            can_run_decode_cuda_graph=True,
        )
        fields.update(overrides)
        return SimpleNamespace(**fields)

    def test_shared_tier_is_the_dp_max(self):
        self.assertEqual(_VerifyRank()._dp_verify_tier_num_tokens(self._batch()), 18)

    def test_off_cases(self):
        cases = [
            (_VerifyRank(dp_synced=False), self._batch()),
            (_VerifyRank(gather=False), self._batch()),
            (_VerifyRank(), self._batch(is_extend_in_batch=True)),
            (_VerifyRank(), self._batch(can_run_decode_cuda_graph=False)),
            (_VerifyRank(), self._batch(global_num_tokens=None)),
            (_VerifyRank(), self._batch(global_spec_verify_tier_num_tokens=[18, -1])),
        ]
        for worker, batch in cases:
            self.assertIsNone(worker._dp_verify_tier_num_tokens(batch))

    def test_eager_fallback_only_needs_uniform_width_for_synced_verify(self):
        batch = self._batch(can_run_decode_cuda_graph=False)
        self.assertTrue(_VerifyRank()._use_uniform_eager_verify(batch))
        self.assertFalse(_VerifyRank(dp_synced=False)._use_uniform_eager_verify(batch))
        self.assertFalse(_VerifyRank()._use_uniform_eager_verify(self._batch()))

    def test_idle_rank_follows_eager_vote(self):
        worker = _VerifyRank()
        batch = self._batch(can_run_decode_cuda_graph=False)
        self.assertIsNone(DSparkWorkerV2._idle_verify_ragged_layout(worker, batch))

    def test_full_coverage_replay_bounds_every_query_on_busy_and_idle_ranks(self):
        device = torch.device("cpu")
        # The 40-request DP needs 240 tokens. The 63-request DP only verifies
        # its anchors, so 177 tokens must fit in dummy rows on that rank.
        counts = [63, 40, 0]
        batch = self._batch(
            global_num_tokens=counts, global_spec_verify_tier_num_tokens=[63, 240, 0]
        )
        for max_bs, expected_shape in ((256, (128, 240)), (64, (64, 384))):
            with self.subTest(max_bs=max_bs):
                runner = _CaptureGrid(max_bs)
                worker = _VerifyRank(runner=runner)
                planner = _planner()
                planner.model_runner = worker.model_runner

                idle = DSparkWorkerV2._idle_verify_ragged_layout(worker, batch)
                rows = [(idle, counts[0], 1)]
                tier = worker._dp_verify_tier_num_tokens(batch)
                for bs, length in ((63, 1), (40, _WIDTH)):
                    active = planner.schedule_layout(
                        req_pool_indices=torch.arange(bs),
                        prefix_lens=torch.ones(bs),
                        device=device,
                        confidence=torch.full((bs, _WIDTH - 1), 0.9),
                        budget=bs * (length - 1),
                        global_num_reqs=max(counts),
                        dp_tier_num_tokens=tier,
                    )
                    rows.append((active, bs, length))

                self.assertIn(
                    expected_shape, DecodeCudaGraphRunner._capture_sizes(runner)
                )
                for layout, bs, length in rows:
                    shape = DecodeCudaGraphRunner._ragged_replay_shape(runner, layout)
                    self.assertIsNotNone(shape)
                    slots, tokens = shape
                    padded = layout.padded_to_bucket(padded_bs=slots)
                    lengths = padded.qo_indptr_device.diff().tolist()
                    # If the capture cannot fit the slack at G=240, all DPs
                    # switch to full width, including the synthetic idle rows.
                    expected_length = _WIDTH if tokens == 384 else length
                    self.assertEqual(lengths[:bs], [expected_length] * bs)
                    self.assertEqual(len(lengths), slots)
                    self.assertEqual(sum(lengths), tokens)
                    self.assertGreaterEqual(min(lengths), 0)
                    self.assertLessEqual(max(lengths), _WIDTH)
                    self.assertEqual(shape, expected_shape)

    def test_uneven_active_and_idle_ranks_share_graph_dimensions(self):
        worker = _VerifyRank(
            runner=SimpleNamespace(
                ragged_verify_mode=True,
                capture_num_tokens=[60, 192, 240, 360],
                max_bs=60,
            )
        )
        planner = _planner()
        planner.model_runner = worker.model_runner
        planner._align_verify_tokens_to_graph_tier = True
        counts = [57, 60, 0]
        for reserve, tiers, expected_tokens in (
            (False, [171, 239, 0], 240),
            (False, [171, -1, 0], 360),
            # At capacity, a backend that needs a ghost slot must use a
            # full-width layout on every rank, even one with fewer requests.
            (True, [171, 239, 0], 360),
            # The largest DP verifies exactly one anchor per request.
            (True, [57, 60, 0], 60),
        ):
            with self.subTest(reserve=reserve, tiers=tiers):
                worker.model_runner.decode_cuda_graph_runner.reserve_ragged_padding_slot = reserve
                batch = self._batch(
                    global_num_tokens=counts, global_spec_verify_tier_num_tokens=tiers
                )
                shared_tier = worker._dp_verify_tier_num_tokens(batch)
                layouts = [DSparkWorkerV2._idle_verify_ragged_layout(worker, batch)]
                for bs in counts[:2]:
                    layouts.append(
                        planner.schedule_layout(
                            req_pool_indices=torch.arange(bs),
                            prefix_lens=torch.ones(bs),
                            device=worker.device,
                            confidence=torch.full(
                                (bs, _WIDTH - 1), 0.0 if shared_tier == 60 else 0.9
                            )
                            if shared_tier is not None
                            else None,
                            budget=2 * bs if shared_tier is not None else None,
                            global_num_reqs=max(counts),
                            dp_tier_num_tokens=shared_tier,
                        )
                    )
                self.assertEqual(
                    {
                        (layout.graph_max_bs, layout.graph_num_tokens)
                        for layout in layouts
                    },
                    {(60, expected_tokens)},
                )
                if expected_tokens == 360:
                    for layout in layouts:
                        self.assertEqual(
                            layout.verify_lens.tolist(), [_WIDTH] * layout.bs
                        )


def _info(*, num_tokens: int, tier: int, budget_enc: int) -> dp_attn.MLPSyncBatchInfo:
    return dp_attn.MLPSyncBatchInfo(
        num_dp_ranks=1,
        tp_size=1,
        cp_size=1,
        num_tokens=num_tokens,
        num_tokens_for_logprob=num_tokens,
        can_run_decode_cuda_graph=True,
        can_run_draft_cuda_graph=True,
        can_run_prefill_cuda_graph=False,
        is_extend_in_batch=False,
        local_can_run_tbo=False,
        local_forward_mode=ForwardMode.DECODE.value,
        spec_verify_tier_num_tokens=tier,
        spec_verify_token_budget_enc=budget_enc,
    )


def _all_gather(rows, *, dp_size: int, attn_tp: int) -> dp_attn.MLPSyncBatchInfo:
    """Run MLPSyncBatchInfo.all_gather with every rank's row pre-filled."""
    stacked = torch.stack([row._get_local_tensor(device="cpu") for row in rows])

    def fake_exchange(output, local, group=None):
        output.copy_(stacked.flatten())

    info = rows[0]
    info.num_dp_ranks, info.tp_size, info.cp_size = dp_size, attn_tp, 1
    parallel = SimpleNamespace(
        tp_group=SimpleNamespace(
            active_ranks_cpu=torch.ones(dp_size * attn_tp, dtype=torch.int64)
        )
    )
    with (
        patch.object(dp_attn, "exchange_sync_rows", fake_exchange),
        patch.object(dp_attn, "get_parallel", return_value=parallel),
    ):
        info.all_gather(device="cpu", group=None)
    return info


if __name__ == "__main__":
    unittest.main()
