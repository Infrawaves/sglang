"""PP consensus on the outcome of PD prefill KV transfers.

Each PP stage of a disaggregated prefill sends the KV of its own layers. A
client abort that lands after the first stage finished sending fails only the
later stages, so the stages must agree not only on which transfers concluded
but also on whether each one failed.
"""

import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.base import KVPoll  # noqa: E402
from sglang.srt.disaggregation.common.conn import CommonKVManager  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _StagePolls:
    """Local stand-in for the PP status store, with no deferred allocation."""

    def __init__(self, stages):
        self.deferred_bootstrap = None
        self.request_status = SimpleNamespace(
            collect=lambda key: [stage.get(key) for stage in stages]
        )

    def _room_awaits_release(self, room):
        return CommonKVManager._room_awaits_release(self, room)


def _consensus(*stage_polls):
    """PP0 sees an ordered status vector per room, including absent stages."""
    manager = _StagePolls(stage_polls)
    concluded = {}
    for room in set().union(*stage_polls):
        poll = CommonKVManager.check_status_pp_release(manager, room)
        if poll in (KVPoll.Success, KVPoll.Failed):
            concluded[room] = poll == KVPoll.Failed
    return concluded


class TestPPPrefillTransferOutcomeConsensus(CustomTestCase):
    def test_first_stage_reports_its_own_outcomes(self):
        self.assertEqual(
            _consensus({1: KVPoll.Success, 2: KVPoll.Failed}), {1: False, 2: True}
        )

    def test_failure_on_any_stage_fails_the_transfer_on_every_stage(self):
        for failed_rank in range(3):
            with self.subTest(failed_rank=failed_rank):
                stages = [{1: KVPoll.Success, 2: KVPoll.Success} for _ in range(3)]
                stages[failed_rank][1] = KVPoll.Failed
                self.assertEqual(_consensus(*stages), {1: True, 2: False})

    def test_only_transfers_concluded_on_every_stage_are_released(self):
        self.assertEqual(
            _consensus({2: KVPoll.Success}, {1: KVPoll.Success, 2: KVPoll.Success}),
            {2: False},
        )

    def test_unconcluded_on_this_stage_is_held_back(self):
        self.assertEqual(_consensus({1: KVPoll.Failed}, {}), {})
        self.assertEqual(_consensus({1: KVPoll.Failed}, {1: KVPoll.Transferring}), {})


if __name__ == "__main__":
    unittest.main()
