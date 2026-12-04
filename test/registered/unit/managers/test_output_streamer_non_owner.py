import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.io_struct import row_output_ids
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler_components.output_sender import SenderWrapper
from sglang.srt.managers.scheduler_components.output_streamer import (
    SchedulerOutputStreamer,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope, published_topology

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_req(
    rid: str,
    output_ids: list[int],
    *,
    stream: bool = True,
    finished: bool = False,
    finished_len: int | None = None,
    return_sampling_mask: bool = False,
    beam_group=None,
    is_beam_leader: bool = False,
) -> Req:
    sampling_params = SamplingParams()
    sampling_params.normalize(None)
    req = Req(rid, "", array("q", [1, 2]), sampling_params, stream=stream)
    req.output_ids = array("q", output_ids)
    req.finished_len = finished_len
    req.return_sampling_mask = return_sampling_mask
    req.beam_group = beam_group
    if beam_group is not None and is_beam_leader:
        beam_group.leader = req
    if finished:
        req.finished_reason = SimpleNamespace(to_json=lambda: {"type": "stop"})
    return req


def _enter_streamer_scope(
    test: unittest.TestCase,
    *,
    attn_tp_rank: int = 0,
    enable_request_time_stats_logging: bool = False,
) -> None:
    serving_patch = patch(
        "sglang.srt.managers.scheduler_components.output_streamer.get_serving",
        return_value=SimpleNamespace(stream_interval=1, weight_version="default"),
    )
    observability_patch = patch(
        "sglang.srt.managers.scheduler_components.output_streamer.get_observability",
        return_value=SimpleNamespace(
            enable_metrics=False,
            enable_request_time_stats_logging=enable_request_time_stats_logging,
        ),
    )
    parallel_patch = patch(
        "sglang.srt.managers.scheduler_components.output_streamer.get_parallel",
        return_value=SimpleNamespace(dp_rank=0, attn_tp_rank=attn_tp_rank),
    )
    serving_patch.start()
    observability_patch.start()
    parallel_patch.start()
    enter_scope(test, published_topology(ranks={"dp_rank": 0}))
    test.addCleanup(serving_patch.stop)
    test.addCleanup(observability_patch.stop)
    test.addCleanup(parallel_patch.stop)


def _make_streamer(send_to_detokenizer, *, rust_server=None) -> SchedulerOutputStreamer:
    return SchedulerOutputStreamer(
        send_to_detokenizer=send_to_detokenizer,
        tree_cache=None,
        server_args=SimpleNamespace(
            enable_hierarchical_cache=False, enable_lmcache=False
        ),
        is_generation=True,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        disaggregation_mode=DisaggregationMode.NULL,
        skip_tokenizer_init=False,
        enable_hicache_storage=lambda: False,
        rust_server=rust_server,
    )


class TestReqOutputLenThroughStop(CustomTestCase):
    def test_output_len_through_stop_edge_cases(self):
        req = _make_req("r0", [10, 11, 12, 13])

        req.finished_len = None
        self.assertEqual(req.output_len_through_stop, 4)

        req.finished_len = 2
        self.assertEqual(req.output_len_through_stop, 2)

        req.finished_len = 4
        self.assertEqual(req.output_len_through_stop, 4)

        req.finished_len = 9
        self.assertEqual(req.output_len_through_stop, 4)


class TestOutputStreamerNonOwnerFastPath(CustomTestCase):
    def setUp(self):
        _enter_streamer_scope(self, attn_tp_rank=1)

    def test_non_owner_updates_state_without_accumulating_or_sending(self):
        sender = SenderWrapper(None)
        streamer = _make_streamer(sender, rust_server=None)

        req_finished = _make_req("fin", [10, 11, 12], finished=True)
        req_finished_preset = _make_req(
            "fin_preset", [20, 21, 22], finished=True, finished_len=2
        )
        req_already_done = _make_req("done", [30, 31], finished=True)
        req_already_done.finished_output = True
        req_already_done.finished_len = 1

        req_skipped = _make_req("skip", [40, 41], finished=True)

        req_mask = _make_req("mask", [50], finished=False, return_sampling_mask=True)
        req_mask.sampling_mask_rows = Mock()

        beam_group = SimpleNamespace(leader=None)
        req_beam_leader = _make_req(
            "beam_leader",
            [60, 61],
            finished=True,
            beam_group=beam_group,
            is_beam_leader=True,
        )
        req_beam_follower = _make_req(
            "beam_follower",
            [70, 71],
            finished=True,
            beam_group=beam_group,
            is_beam_leader=False,
        )

        with (
            patch(
                "sglang.srt.managers.scheduler_components.output_streamer."
                "_GenerationStreamAccumulator",
                side_effect=AssertionError("accumulator must not be constructed"),
            ),
            patch(
                "sglang.srt.managers.scheduler_components.output_streamer."
                "BatchTokenIDOutput",
                side_effect=AssertionError("BatchTokenIDOutput must not be built"),
            ),
            patch.object(
                sender,
                "send_output",
                side_effect=AssertionError("send_output must not be called"),
            ),
        ):
            streamer._stream_output_generation(
                [
                    req_finished,
                    req_finished_preset,
                    req_already_done,
                    req_skipped,
                    req_mask,
                    req_beam_leader,
                    req_beam_follower,
                ],
                return_logprob=False,
                skip_req=req_skipped,
            )

        self.assertTrue(req_finished.finished_output)
        self.assertEqual(req_finished.finished_len, 3)

        self.assertTrue(req_finished_preset.finished_output)
        self.assertEqual(req_finished_preset.finished_len, 2)

        self.assertTrue(req_already_done.finished_output)
        self.assertEqual(req_already_done.finished_len, 1)

        self.assertFalse(req_skipped.finished_output)
        self.assertIsNone(req_skipped.finished_len)

        req_mask.sampling_mask_rows.take.assert_called_once_with()

        self.assertTrue(req_beam_leader.finished_output)
        self.assertEqual(req_beam_leader.finished_len, 2)
        self.assertFalse(req_beam_follower.finished_output)
        self.assertIsNone(req_beam_follower.finished_len)

    def test_non_owner_logs_time_stats_when_attn_tp_rank_zero(self):
        _enter_streamer_scope(
            self, attn_tp_rank=0, enable_request_time_stats_logging=True
        )
        streamer = _make_streamer(SenderWrapper(None), rust_server=None)
        req = _make_req("pp_rank_gt_0", [1, 2], finished=True)
        req.log_time_stats = Mock()

        streamer._stream_output_generation([req], return_logprob=False)

        req.log_time_stats.assert_called_once_with()


class TestOutputStreamerOwnerOutputLenThroughStop(CustomTestCase):
    def setUp(self):
        _enter_streamer_scope(self, attn_tp_rank=0)

    def test_owner_streams_without_calling_output_ids_through_stop(self):
        payloads = []
        sender = SimpleNamespace(send_output=payloads.append)
        streamer = _make_streamer(sender, rust_server=None)

        # Streaming request: first chunk [10, 11], then finish with spec overshoot.
        req_stream = _make_req("stream", [10, 11], stream=True, finished=False)
        # Non-streaming request: held until finish, with finished_len > len(output_ids).
        req_non_stream = _make_req("non_stream", [20, 21], stream=False, finished=False)

        with patch.object(
            Req,
            "output_ids_through_stop",
            new=property(
                lambda self: (_ for _ in ()).throw(
                    AssertionError("output_ids_through_stop must not be called")
                )
            ),
        ):
            streamer._stream_output_generation(
                [req_stream, req_non_stream], return_logprob=False
            )
            self.assertEqual(len(payloads), 1)
            self.assertEqual(payloads[0].rids, ["stream"])
            self.assertEqual(list(row_output_ids(payloads[0], 0)), [10, 11])
            self.assertEqual(req_stream.send_token_offset, 2)
            self.assertEqual(req_non_stream.send_token_offset, 0)

            # Finish streaming req with spec overshoot (finished_len=3 < len=5).
            req_stream.output_ids.extend([12, 13, 14])
            req_stream.finished_reason = SimpleNamespace(
                to_json=lambda: {"type": "stop"}
            )
            req_stream.finished_len = 3

            # Finish non-streaming req with finished_len > len(output_ids) clamp.
            req_non_stream.output_ids.append(22)
            req_non_stream.finished_reason = SimpleNamespace(
                to_json=lambda: {"type": "length"}
            )
            req_non_stream.finished_len = 10

            streamer._stream_output_generation(
                [req_stream, req_non_stream], return_logprob=False
            )

        self.assertEqual(len(payloads), 2)
        self.assertEqual(payloads[1].rids, ["stream", "non_stream"])
        self.assertEqual(list(row_output_ids(payloads[1], 0)), [12])
        self.assertEqual(list(row_output_ids(payloads[1], 1)), [20, 21, 22])
        self.assertEqual(req_stream.send_token_offset, 3)
        self.assertEqual(req_non_stream.send_token_offset, 3)
        self.assertEqual(payloads[1].completion_tokens, [3, 3])


if __name__ == "__main__":
    unittest.main()
