from array import array
from types import SimpleNamespace
from unittest.mock import ANY, Mock, call, patch

import pytest
import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.conn import CommonKVManager, CommonKVSender
from sglang.srt.disaggregation.fake.conn import FakeKVManager, FakeKVSender
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import MetadataBuffers, TransferBackend
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput, SamplingMaskStatus
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    CacheRequestOutcome,
    EvictParams,
)
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.mem_cache.unified_cache.cache_action import (
    FreeComponentDeviceSlot,
    FreeDeviceKV,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.utils.device import async_d2h
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq, release_only_retirer
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _rank_zero():
    with get_parallel().override(tp_rank=0, pp_size=1):
        yield


class _Req(FakeReq):
    def __init__(self, *, allocated: bool = True):
        self.rid = "aborted-prefill"
        self.cache_request_handle = CacheRequestHandle(self.rid, 0)
        self.kv = ReqKvInfo(
            req_pool_idx=1 if allocated else None,
            kv_allocated_len=1 if allocated else 0,
            mamba_pool_idx=object() if allocated else None,
        )
        self.metadata_buffer_index = 7 if allocated else -1
        self.pending_bootstrap = allocated
        self.disagg_kv_sender = Mock()
        self.disagg_kv_sender.poll.return_value = KVPoll.Failed
        self.disagg_kv_sender.failed_by_requested_abort.return_value = False
        self.disagg_kv_sender.is_source_release_safe.return_value = False
        self.bootstrap_room = 123
        self.inflight_steps = 0
        self.return_routed_experts = False
        self.to_finish = FINISH_ABORT() if allocated else None
        self.finished_reason = None if allocated else FINISH_ABORT()
        self.discard_output_reason = None
        self.session = None
        self.get_mm_token_counts = Mock()
        self.release_mm_inputs_on_abort = Mock()
        self.return_logprob = False
        self.return_sampling_mask = False
        self.grammar = None
        self.output_ids = []
        self.origin_input_ids = list(range(100))
        self.extend_end = None
        self.time_stats = SimpleNamespace(
            set_prefill_finished_time=Mock(),
            set_last_chunked_prefill_finish_time=Mock(),
            set_completion_time=Mock(),
            trace_ctx=Mock(),
        )

    def finished(self):
        return self.finished_reason is not None

    def update_finish_state(self):
        self.finished_reason = self.to_finish
        self.to_finish = None

    def request_finish(self, reason):
        self.to_finish = reason

    def finish_outside_step(self, reason):
        self.finished_reason = reason


class _Scheduler(SchedulerDisaggregationPrefillMixin):
    def __init__(self):
        self.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        self.batch_result_processor = SimpleNamespace(
            snapshot_auxiliary_output_starts=Mock(return_value=[]),
            move_logprobs_to_cpu=Mock(),
            consume_auxiliary_output=Mock(),
            _maybe_collect_customized_info=Mock(),
        )
        self.spec_algorithm = SimpleNamespace(is_eagle=lambda: False)
        self.tree_cache = Mock()
        self.request_retirer = release_only_retirer(self.tree_cache)
        self.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        self.send_kv = Mock()
        self.disagg_prefill_bootstrap_queue = SimpleNamespace(
            init_sender=Mock(), kv_manager=Mock()
        )
        self.disaggregation_mode = DisaggregationMode.PREFILL
        self.transfer_backend = TransferBackend.MOONCAKE
        self.disagg_prefill_early_sent_rids = set()
        self.scheduler_stage_metrics = None
        self.attn_cp_cpu_group = self.attn_tp_cpu_group = None
        self._release_mm_inputs = Mock()
        self.output_streamer = Mock()
        self.metrics_reporter = SimpleNamespace(
            report_prefill_stats=Mock(), enable_metrics=False
        )
        self.maybe_send_health_check_signal = Mock()
        self.req_to_metadata_buffer_idx_allocator = Mock()
        self.enable_hicache_storage = True
        self.chunked_req = None


def _poll_queue(scheduler):
    with patch(
        "sglang.srt.disaggregation.utils._all_reduce_polls", lambda polls, group: polls
    ):
        return scheduler.process_disagg_prefill_transfer_queue()


def _drain(scheduler, req):
    req.disagg_kv_sender.is_source_release_safe.return_value = True
    return _poll_queue(scheduler)


RETIRER_RELEASE = (
    "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache"
)


def _batch(req):
    return SimpleNamespace(
        reqs=[req],
        chunked_req=None,
        is_prefill_only=False,
        spec_info=None,
        prefill_stats=None,
        dp_cooperation_info=None,
    )


def _result():
    return GenerationBatchResult(next_token_ids=torch.tensor([11]))


def _free_req(req, _tree_cache, *, checkpoint):
    req.kv.req_pool_idx = None
    req.kv.mark_kv_released()
    req.kv.mamba_pool_idx = None


def _send_scheduler(capacity):
    """A prefill scheduler as far as ``_send_kv`` reads it, with a
    one-row metadata buffer whose customized_info column holds ``capacity``."""
    scheduler = SchedulerDisaggregationPrefillMixin()
    scheduler.disaggregation_mode = DisaggregationMode.PREFILL
    scheduler.transfer_backend = TransferBackend.NIXL
    scheduler.enable_staging = False
    scheduler.token_to_kv_pool_allocator = SimpleNamespace(
        page_size=1,
        translate_kv_indices_for_transfer=lambda indices: indices,
        storage=None,
    )
    scheduler.req_to_token_pool = SimpleNamespace(req_to_token=torch.tensor([[0]]))
    scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
        kv_manager=SimpleNamespace(
            kv_args=SimpleNamespace(state_types=[], state_sub_pools=[])
        )
    )
    with envs.SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES.override(capacity):
        scheduler.disagg_metadata_buffers = MetadataBuffers(
            size=1,
            hidden_size=1,
            hidden_states_dtype=torch.float32,
            max_sampling_mask_tokens=1,
        )
    return scheduler


def _send_req(rid, customized_info, *, bootstrap_host):
    """A request whose prefill sampled one token; without a bootstrap host the
    prefill answers it by itself."""
    req = Req(
        rid,
        "",
        array("q", [1]),
        SamplingParams(max_new_tokens=1),
        bootstrap_host=bootstrap_host,
    )
    req.kv = ReqKvInfo(req_pool_idx=0, kv_allocated_len=1)
    req.metadata_buffer_index = 0
    req.extend_end = 1
    req.output_ids.append(2)
    req.customized_info = customized_info
    req.disagg_kv_sender = Mock()
    req.disagg_kv_sender.supports_host_tensor_indices = False
    return req


@pytest.mark.parametrize(
    "capacity,customized_info,error",
    [
        (4096, {1: ["x" * 8192]}, "exceeds"),
        (4096, {"scores": [lambda: None]}, "Invalid customized_info"),
        (4096, {1: [0.5]}, "Expected `str`"),
        (4096, {"scores": 1}, "Expected `array`"),
        (0, {"scores": [0.5]}, "SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES"),
    ],
    ids=["overflow", "encoding", "non-string-key", "non-list-value", "disabled"],
)
def test_customized_info_failure_is_request_local(capacity, customized_info, error):
    scheduler = _send_scheduler(capacity)
    valid_info = {"scores": [0.5]} if capacity else None
    for index, payload in enumerate((customized_info, valid_info)):
        req = _send_req(f"customized-info-{index}", payload, bootstrap_host="10.0.0.1")

        scheduler._send_kv(req, 1)

        if index == 0:
            assert isinstance(req.finished_reason, FINISH_ABORT)
            assert req.finished_reason.status_code == 500
            assert error in req.finished_reason.message
            req.disagg_kv_sender.abort.assert_called_once_with()
            req.disagg_kv_sender.send.assert_not_called()
            assert req.customized_info is None
        else:
            assert not req.finished()
            req.disagg_kv_sender.abort.assert_not_called()
            req.disagg_kv_sender.send.assert_called_once()
            assert (
                scheduler.disagg_metadata_buffers.get_customized_info(0)
                == req.customized_info
            )

    with (
        patch.object(
            scheduler.disagg_metadata_buffers,
            "set_buf",
            side_effect=RuntimeError("device failure"),
        ),
        pytest.raises(RuntimeError, match="device failure"),
    ):
        scheduler._send_kv(req, 1)


@pytest.mark.parametrize(
    "capacity,customized_info",
    [(4096, {"scores": ["x" * 8192]}), (0, {"scores": [0.5]})],
    ids=["overflow", "disabled"],
)
def test_request_answered_by_prefill_writes_no_metadata_row(capacity, customized_info):
    """No decode reads the metadata row of a request the prefill answers by
    itself, so customized_info the row cannot hold must not abort the request
    or be taken from its response."""
    scheduler = _send_scheduler(capacity)
    req = _send_req("answered-alone", customized_info, bootstrap_host=None)

    scheduler._send_kv(req, 1)

    assert not req.finished()
    assert req.customized_info is customized_info
    req.disagg_kv_sender.abort.assert_not_called()
    req.disagg_kv_sender.send.assert_called_once()
    assert scheduler.disagg_metadata_buffers.get_customized_info(0) is None


@pytest.mark.parametrize("host_indices", [False, True])
def test_send_without_aux_still_carries_the_requests_mamba_slot(host_indices):
    """A PP stage before the last sends the last chunk when its forward ends and
    leaves the aux to the last stage; its own state still rides that send, read
    from the slot the request's row names. A sender that takes host indices gets
    the slot as an async host copy, behind the send's indices event."""
    scheduler = _send_scheduler(4096)
    scheduler.disagg_prefill_bootstrap_queue.kv_manager.kv_args = SimpleNamespace(
        state_types=[StateType.MAMBA], state_sub_pools=[None]
    )
    scheduler.token_to_kv_pool_allocator.state_ids = lambda sub_pool: SimpleNamespace(
        ids=lambda slots: slots
    )
    scheduler.req_to_token_pool.state_sub_pool = "mamba"
    scheduler.req_to_token_pool.req_to_token = torch.tensor([[0], [1]])
    scheduler.req_to_token_pool.req_index_to_mamba_index_mapping = torch.tensor([9, 5])
    req = _send_req("early", None, bootstrap_host="10.0.0.1")
    req.kv = ReqKvInfo(req_pool_idx=1, kv_allocated_len=1)
    if host_indices:
        scheduler.device_module = Mock()
        req.disagg_kv_sender.supports_host_tensor_indices = True
        req.disagg_kv_sender.kv_mgr = SimpleNamespace(
            kv_shard_size=1, enable_all_cp_ranks_for_transfer=False
        )

    with (
        patch.object(scheduler.disagg_metadata_buffers, "set_buf") as set_buf,
        patch("sglang.srt.disaggregation.prefill.async_d2h", wraps=async_d2h) as d2h,
    ):
        scheduler._send_kv(req, 1, first_output_id=None, send_aux=False)

    set_buf.assert_not_called()
    (_, state_indices), kwargs = req.disagg_kv_sender.send.call_args
    assert kwargs["send_aux"] is False
    assert [[int(slot) for slot in entry] for entry in state_indices] == [[5]]
    # The slot, then the KV page: neither is read on the scheduler thread.
    assert [int(call.args[0]) for call in d2h.call_args_list] == (
        [5, 1] if host_indices else []
    )
    assert ("indices_event" in kwargs) is host_indices


@patch(RETIRER_RELEASE, side_effect=_free_req)
@patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache")
def test_aborted_final_result_releases_hybrid_cache(
    checkpoint_kv_cache, release_kv_cache
):
    scheduler = _Scheduler()
    req = _Req()
    scheduler.disagg_prefill_early_sent_rids.add(req.rid)

    scheduler.process_batch_result_disagg_prefill(_batch(req), _result())

    # Resolving the final GPU result does not prove that RDMA finished reading.
    assert list(scheduler.disagg_prefill_transfer_queue) == [req]
    release_kv_cache.assert_not_called()
    scheduler.req_to_metadata_buffer_idx_allocator.free.assert_not_called()
    assert _poll_queue(scheduler) == []
    release_kv_cache.assert_not_called()
    _drain(scheduler, req)

    release_kv_cache.assert_called_once_with(
        req, scheduler.tree_cache, checkpoint=False
    )
    checkpoint_kv_cache.assert_not_called()
    req.disagg_kv_sender.abort.assert_called_with()
    scheduler.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(7)
    scheduler.tree_cache.finish.assert_called_once_with(
        req.cache_request_handle, CacheRequestOutcome.ABORT
    )
    scheduler.output_streamer.stream_output.assert_called_once_with([req], False, None)
    scheduler.send_kv.assert_not_called()
    assert req.output_ids == []
    assert req.finished()
    assert req.metadata_buffer_index == -1
    assert req.rid not in scheduler.disagg_prefill_early_sent_rids


@patch(RETIRER_RELEASE, side_effect=_free_req)
def test_aborted_middle_result_releases_after_last_chunk(release_kv_cache):
    scheduler = _Scheduler()
    req = _Req()
    req.extend_end = 50
    req.inflight_steps = 1
    batch = _batch(req)
    batch.chunked_req = req

    # Its last step in flight, out of the chunked slot: the abort is handed on.
    scheduler.process_batch_result_disagg_prefill(batch, _result())

    assert list(scheduler.disagg_prefill_transfer_queue) == [req]
    release_kv_cache.assert_not_called()
    req.inflight_steps = 0  # Scheduler._on_step_processed
    _drain(scheduler, req)
    release_kv_cache.assert_called_once_with(
        req, scheduler.tree_cache, checkpoint=False
    )
    scheduler.output_streamer.stream_output.assert_called_once_with([req], False, None)


@patch(RETIRER_RELEASE, side_effect=_free_req)
def test_aborted_middle_result_waits_for_inflight_chunk(release_kv_cache):
    scheduler = _Scheduler()
    req = _Req()
    req.extend_end = len(req.origin_input_ids)
    req.inflight_steps = 2
    batch = _batch(req)
    batch.chunked_req = req

    # Another step is still in flight: nothing is handed on yet.
    scheduler.process_batch_result_disagg_prefill(batch, _result())

    release_kv_cache.assert_not_called()
    scheduler.output_streamer.stream_output.assert_not_called()
    assert len(scheduler.disagg_prefill_transfer_queue) == 0

    req.inflight_steps = 1
    scheduler.process_batch_result_disagg_prefill(batch, _result())

    release_kv_cache.assert_not_called()
    req.inflight_steps = 0  # Scheduler._on_step_processed
    _drain(scheduler, req)
    release_kv_cache.assert_called_once_with(
        req, scheduler.tree_cache, checkpoint=False
    )
    scheduler.output_streamer.stream_output.assert_called_once_with([req], False, None)


@patch(RETIRER_RELEASE)
def test_delayed_result_ignores_already_retired_request(release_kv_cache):
    scheduler = _Scheduler()
    req = _Req(allocated=False)

    scheduler.process_batch_result_disagg_prefill(_batch(req), _result())

    release_kv_cache.assert_not_called()
    req.disagg_kv_sender.abort.assert_not_called()
    scheduler.output_streamer.stream_output.assert_not_called()


@patch(RETIRER_RELEASE, side_effect=_free_req)
def test_sender_abort_failure_retains_buffers_until_retry_and_drain(release_kv_cache):
    scheduler = _Scheduler()
    req = _Req()
    req.disagg_kv_sender.abort.side_effect = RuntimeError("transport is down")

    scheduler.process_batch_result_disagg_prefill(_batch(req), _result())

    release_kv_cache.assert_not_called()
    scheduler.req_to_metadata_buffer_idx_allocator.free.assert_not_called()
    # Even an optimistic safe result must not override failed cancellation.
    assert _drain(scheduler, req) == []
    release_kv_cache.assert_not_called()
    req.disagg_kv_sender.abort.side_effect = None
    _drain(scheduler, req)
    release_kv_cache.assert_called_once_with(
        req, scheduler.tree_cache, checkpoint=False
    )
    scheduler.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(7)
    scheduler.output_streamer.stream_output.assert_called_with([req], False, None)
    assert req.finished()


@patch(RETIRER_RELEASE, side_effect=_free_req)
@patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache")
def test_grammar_rejection_retires_prefill_before_transfer(
    checkpoint_kv_cache, release_kv_cache
):
    scheduler = _Scheduler()
    req = _Req()
    req.to_finish = None
    req.grammar = Mock()
    req.grammar.accept_token.side_effect = ValueError("invalid token")

    scheduler.process_batch_result_disagg_prefill(_batch(req), _result())

    req.grammar.accept_token.assert_called_once_with(11)
    assert req.grammar.finished
    assert req.finished()
    release_kv_cache.assert_not_called()
    _drain(scheduler, req)
    release_kv_cache.assert_called_once_with(
        req, scheduler.tree_cache, checkpoint=False
    )
    checkpoint_kv_cache.assert_not_called()
    scheduler.send_kv.assert_not_called()
    scheduler.output_streamer.stream_output.assert_called_once_with([req], False, None)
    assert len(scheduler.disagg_prefill_transfer_queue) == 0


def test_aborted_result_releases_mamba_allocated_before_kv():
    scheduler = _Scheduler()
    scheduler.enable_hicache_storage = False
    scheduler.tree_cache.supports_mamba.return_value = True
    scheduler.tree_cache.token_to_kv_pool_allocator = SimpleNamespace(
        storage=None, state_slots=Mock()
    )
    req = _Req(allocated=False)
    req.kv.mamba_pool_idx = torch.tensor([3])
    req.to_finish = FINISH_ABORT()
    req.finished_reason = None

    scheduler.process_batch_result_disagg_prefill(_batch(req), _result())

    scheduler.tree_cache.token_to_kv_pool_allocator.state_slots.free.assert_not_called()
    _drain(scheduler, req)
    scheduler.tree_cache.token_to_kv_pool_allocator.state_slots.free.assert_called_once()
    assert req.kv.mamba_pool_idx is None
    scheduler.output_streamer.stream_output.assert_called_once_with([req], False, None)


@patch(RETIRER_RELEASE, side_effect=_free_req)
def test_failed_kv_load_is_aborted_instead_of_sent_to_decode(release_kv_cache):
    scheduler = _Scheduler()
    req = _Req()
    req.to_finish = None
    req.discard_output_reason = FINISH_ABORT("External KV cache load failed", 503)
    result = GenerationBatchResult(
        next_token_ids=torch.tensor([11]),
        logits_output=LogitsProcessorOutput(next_token_logits=None),
    )

    scheduler.process_batch_result_disagg_prefill(_batch(req), result)

    assert req.finished_reason.status_code == 503
    assert req.output_ids == []
    # Source buffers stay owned until every reader has drained.
    release_kv_cache.assert_not_called()
    _drain(scheduler, req)
    release_kv_cache.assert_called_once_with(
        req, scheduler.tree_cache, checkpoint=False
    )
    # Cancellation is re-sent at the drain poll; abort() is idempotent.
    req.disagg_kv_sender.abort.assert_called_with()
    scheduler.send_kv.assert_not_called()


@pytest.mark.parametrize("transport_error", [False, True])
@pytest.mark.parametrize(
    "status,http_status,err_type",
    [
        (SamplingMaskStatus.OVERFLOW, 400, "BadRequestError"),
        (SamplingMaskStatus.INVALID, 500, "InternalServerError"),
    ],
)
@patch(RETIRER_RELEASE, side_effect=_free_req)
def test_sampling_mask_abort_preserves_error_and_releases_once(
    release_kv_cache, status, http_status, err_type, transport_error
):
    """Retain ownership while cancelling, preserving the original API error."""
    scheduler = _Scheduler()
    scheduler.batch_result_processor.get_sampling_mask_finish_reason = lambda **kwargs: (
        SchedulerBatchResultProcessor.get_sampling_mask_finish_reason(None, **kwargs)
    )
    req = _Req()
    req.to_finish = None
    req.return_sampling_mask = True
    req.time_stats.trace_ctx = Mock()
    if transport_error:
        req.disagg_kv_sender.abort.side_effect = RuntimeError("transport is down")
    result = GenerationBatchResult(
        next_token_ids=torch.tensor([11]),
        logits_output=LogitsProcessorOutput(
            next_token_logits=None, next_token_sampling_mask_status=[status]
        ),
    )

    with get_context().override_server_args(sampling_mask_max_tokens=64):
        scheduler.process_batch_result_disagg_prefill(_batch(req), result)
        scheduler.process_batch_result_disagg_prefill(_batch(req), result)

    release_kv_cache.assert_not_called()
    assert list(scheduler.disagg_prefill_transfer_queue) == [req]
    req.disagg_kv_sender.abort.side_effect = None
    _drain(scheduler, req)

    assert req.finished_reason.status_code == http_status
    assert req.finished_reason.err_type == err_type
    assert req.output_ids == []
    assert not req.kv.holds_kv and not req.kv.holds_mamba
    assert req.metadata_buffer_index == -1
    assert not req.pending_bootstrap
    assert req.rid not in scheduler.disagg_prefill_early_sent_rids
    release_kv_cache.assert_called_once_with(
        req, scheduler.tree_cache, checkpoint=False
    )
    assert req.disagg_kv_sender.abort.call_count == 2
    scheduler.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(7)
    scheduler.tree_cache.finish.assert_called_once_with(
        req.cache_request_handle, CacheRequestOutcome.ABORT
    )
    scheduler.output_streamer.stream_output.assert_called_once_with([req], False, None)
    scheduler.send_kv.assert_not_called()


class TestPrefillCompleteResult(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args(
            disaggregation_decode_allocation_policy="prefill_complete"
        )
        override.install()
        self.addCleanup(override.restore)

    @patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache")
    def test_ready_observes_accepted_token_and_speculative_sidecars(self, cache):
        scheduler = _Scheduler()
        scheduler.spec_algorithm = SimpleNamespace(is_eagle=lambda: True)
        req = _Req()
        req.to_finish = None
        req.time_stats.set_prefill_transfer_queue_entry_time = Mock()
        draft = SimpleNamespace(
            hidden_states=torch.tensor([[1.0, 2.0]]),
            topk_p=torch.tensor([[0.75, 0.25]]),
            topk_index=torch.tensor([[3, 4]]),
            dsa_topk_indices=torch.tensor([[5, 6]]),
        )
        batch = _batch(req)
        batch.spec_info = draft
        result = GenerationBatchResult(
            next_token_ids=torch.tensor([11]), next_draft_input=draft
        )
        observed = []

        def ready():
            observed.append(
                (
                    list(req.output_ids),
                    req.hidden_states_tensor.tolist(),
                    req.output_dsa_topk_indices.tolist(),
                    req in scheduler.disagg_prefill_transfer_queue,
                )
            )

        req.disagg_kv_sender.mark_prefill_complete.side_effect = ready
        move([req], scheduler.prefill_launched_reqs)
        scheduler.process_batch_result_disagg_prefill(batch, result)
        self.assertEqual(observed, [([11], [1.0, 2.0], [5, 6], True)])
        self.assertTrue(req.pending_bootstrap)
        # The parked request's last send is built here, not at a later poll.
        scheduler.send_kv.assert_called_once_with(req)

    @patch(
        "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache",
        side_effect=_free_req,
    )
    def test_aborted_final_result_never_publishes_ready(self, release):
        scheduler = _Scheduler()
        req = _Req()
        scheduler.process_batch_result_disagg_prefill(_batch(req), _result())
        self.assertTrue(req.finished())
        self.assertTrue(req.kv.holds_kv)
        release.assert_not_called()
        self.assertEqual(_drain(scheduler, req), [req])
        self.assertFalse(req.kv.holds_kv)
        self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), [])
        release.assert_called_once_with(req, scheduler.tree_cache, checkpoint=False)
        req.disagg_kv_sender.mark_prefill_complete.assert_not_called()

    @patch("sglang.srt.disaggregation.prefill.should_force_retry", return_value=True)
    def test_discarded_attempt_never_publishes_ready(self, force_retry):
        scheduler = _Scheduler()
        req = _Req()
        req.to_finish = None
        retried = []
        scheduler.optimistic_release_and_requeue = lambda r: retried.append(r)
        scheduler.process_batch_result_disagg_prefill(_batch(req), _result())
        self.assertEqual(retried, [req])
        self.assertEqual(req.output_ids, [])
        self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), [])
        req.disagg_kv_sender.mark_prefill_complete.assert_not_called()


class _EarlySendScheduler(SchedulerDisaggregationPrefillMixin):
    def __init__(self, device_module):
        self.device_module = device_module
        self.enable_staging = False
        self.enable_overlap = True
        self.forward_stream = object()
        self.token_to_kv_pool_allocator = SimpleNamespace(page_size=4)
        self.send_kv = Mock()


def test_early_send_wait_event_comes_from_the_scheduler_device_module():
    """The early-send event is created on the scheduler's device.

    forward_stream is built from that same device, and an event of one accelerator
    cannot record against another's stream. Resolving the module from the process
    default instead reinstates that mismatch whenever --device names something
    other than the default accelerator.
    """
    recorded = []

    class _Event:
        def record(self, stream):
            recorded.append(stream)

    scheduler = _EarlySendScheduler(SimpleNamespace(Event=_Event))
    req = SimpleNamespace(
        pending_bootstrap=False,
        prefix_len=8,
        host_hit_length=0,
        early_send_prefix_end=None,
        pp_linker_verdict_pending=False,
        start_send_idx=0,
        disagg_kv_sender=SimpleNamespace(_next_send_wait_event=None),
    )

    with (
        envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
        patch(
            "sglang.srt.disaggregation.prefill.get_schedule",
            return_value=SimpleNamespace(launches_before_result=True),
        ),
    ):
        scheduler.maybe_send_cached_prefix(req)

    assert isinstance(req.disagg_kv_sender._next_send_wait_event, _Event)
    assert recorded == [scheduler.forward_stream]
    scheduler.send_kv.assert_called_once()


@pytest.mark.parametrize("enable_overlap", [True, False])
@patch("sglang.srt.disaggregation.prefill.release_kv_cache", side_effect=_free_req)
def test_result_marks_forward_synced_after_copy_done(release_kv_cache, enable_overlap):
    """Mooncake DCP draft peers read this rank's overlap early-send chunks only
    once the scheduler signals that the forwards they read have completed."""
    scheduler = _Scheduler()
    scheduler.enable_overlap = enable_overlap
    order = Mock()
    scheduler.disagg_prefill_bootstrap_queue.kv_manager = order.kv_manager
    copy_done = order.copy_done if enable_overlap else None
    result = GenerationBatchResult(
        next_token_ids=torch.tensor([11]), copy_done=copy_done
    )

    scheduler.process_batch_result_disagg_prefill(_batch(_Req()), result)

    expected = [call.kv_manager.mark_prefill_forward_synced()]
    if enable_overlap:
        expected.insert(0, call.copy_done.synchronize())
    assert order.mock_calls == expected


class TestPrefillSourceDrain(CustomTestCase):
    @patch(RETIRER_RELEASE, side_effect=_free_req)
    def test_peer_failure_does_not_free_a_local_transfer(self, release):
        scheduler = _Scheduler()
        req = _Req()
        req.to_finish = None
        req.pending_bootstrap = False
        move([req], scheduler.disagg_prefill_transfer_queue)

        # The global MIN reports Failed while this rank is still reading.
        self.assertEqual(_poll_queue(scheduler), [])
        self.assertTrue(req.kv.holds_kv)
        self.assertTrue(req.kv.holds_mamba)
        self.assertEqual(req.metadata_buffer_index, 7)
        req.disagg_kv_sender.failure_exception.assert_not_called()
        req.disagg_kv_sender.clear.assert_not_called()
        release.assert_not_called()
        req.disagg_kv_sender.abort.assert_called_once()

        self.assertEqual(_drain(scheduler, req), [req])
        self.assertFalse(req.kv.holds_kv)
        self.assertFalse(req.kv.holds_mamba)
        self.assertEqual(req.metadata_buffer_index, -1)
        self.assertEqual(len(scheduler.disagg_prefill_transfer_queue), 0)
        self.assertEqual(_poll_queue(scheduler), [])
        # Concluded through the retirer as an abort, after the drain.
        release.assert_called_once_with(req, scheduler.tree_cache, checkpoint=False)
        req.disagg_kv_sender.clear.assert_called_once()

    @patch(RETIRER_RELEASE, side_effect=_free_req)
    def test_local_drain_waits_for_other_source_ranks(self, release):
        scheduler = _Scheduler()
        req = _Req()
        scheduler.queue_aborted_prefill_transfer(req)
        req.disagg_kv_sender.is_source_release_safe.return_value = True

        with (
            patch(
                "sglang.srt.disaggregation.prefill.poll_and_all_reduce_transfer_release",
                return_value=([KVPoll.Failed], set()),
            ),
            patch(
                "sglang.srt.disaggregation.prefill.all_reduce_attn_tp_cp",
                return_value=[0],
            ),
        ):
            self.assertEqual(scheduler.process_disagg_prefill_transfer_queue(), [])
        release.assert_not_called()
        self.assertEqual(req.metadata_buffer_index, 7)
        self.assertEqual(_drain(scheduler, req), [req])
        release.assert_called_once()

    @patch(RETIRER_RELEASE, side_effect=_free_req)
    def test_terminal_transfer_waits_for_pending_gpu_result(self, release):
        scheduler = _Scheduler()
        req = _Req()
        scheduler.queue_aborted_prefill_transfer(req)
        scheduler.enable_overlap = True
        req.inflight_steps = 1

        self.assertEqual(_drain(scheduler, req), [])
        release.assert_not_called()
        req.inflight_steps = 0
        self.assertEqual(_drain(scheduler, req), [req])
        release.assert_called_once()

    @patch(RETIRER_RELEASE, side_effect=_free_req)
    def test_cached_success_does_not_bypass_source_drain(self, release):
        scheduler = _Scheduler()
        req = _Req()
        req.to_finish = None
        req.pending_bootstrap = False
        req.bootstrap_host = FAKE_BOOTSTRAP_HOST
        req.time_stats.set_prefill_kv_transfer_finish_time = Mock()
        req.disagg_kv_sender.poll.return_value = KVPoll.Success
        move([req], scheduler.disagg_prefill_transfer_queue)

        self.assertEqual(_poll_queue(scheduler), [])
        release.assert_not_called()
        req.disagg_kv_sender.clear.assert_not_called()
        self.assertEqual(_drain(scheduler, req), [req])
        release.assert_called_once()
        req.disagg_kv_sender.clear.assert_called_once()

    @patch(RETIRER_RELEASE, side_effect=_free_req)
    def test_bootstrap_failure_preserves_metadata_until_drain(self, release):
        scheduler = _Scheduler()
        req = _Req()
        req.to_finish = None

        scheduler.handle_bootstrap_failure(req)
        self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), [req])
        self.assertFalse(req.pending_bootstrap)
        self.assertEqual(req.metadata_buffer_index, 7)
        req.disagg_kv_sender.failure_exception.assert_not_called()
        release.assert_not_called()
        self.assertEqual(_drain(scheduler, req), [req])
        self.assertEqual(req.metadata_buffer_index, -1)
        release.assert_called_once()


class TestEarlySentLastChunkResult(CustomTestCase):
    """SGLANG_ENABLE_PP_PD_PREFILL_EARLY_SEND: a PP stage may have sent the last chunk
    when its forward ended; the result never waits for it, and every stage holds the
    checkpoint's frees alike whether or not it sent early itself."""

    def setUp(self):
        super().setUp()
        override = get_context().override_server_args(
            disaggregation_decode_allocation_policy="early"
        )
        override.install()
        self.addCleanup(override.restore)

    def _process_result(self, early_sent, tree_cache, early_send_on=True):
        scheduler = _Scheduler()
        del scheduler.send_kv  # the real one, over a stub transfer
        scheduler._send_kv = Mock()
        scheduler.kv_checksum_computer = None
        scheduler.disagg_prefill_early_send_on = early_send_on
        scheduler.disagg_prefill_early_send_stats = {"deferred": 0}
        scheduler.disagg_prefill_deferred_frees = {}
        scheduler.tree_cache = tree_cache
        req = _Req()
        req.to_finish = None
        req.extend_end = len(req.origin_input_ids)
        req.pending_bootstrap = False
        req.return_sampling_mask = False
        req.bootstrap_host = "10.0.0.1"
        req.disagg_kv_sender = SimpleNamespace(
            supports_host_tensor_indices=True,
            kv_mgr=SimpleNamespace(
                kv_shard_size=1, enable_all_cp_ranks_for_transfer=False
            ),
        )
        req.time_stats.set_prefill_transfer_queue_entry_time = Mock()
        if early_sent:
            scheduler.disagg_prefill_early_sent_rids = {req.rid}
        move([req], scheduler.prefill_launched_reqs)
        scheduler.process_batch_result_disagg_prefill(_batch(req), _result())
        self.assertIn(req, scheduler.disagg_prefill_transfer_queue)
        # A stage that did not send early sends the last chunk from the result.
        self.assertEqual(scheduler._send_kv.called, not early_sent)
        self.assertFalse(scheduler.disagg_prefill_early_sent_rids)
        return scheduler, req

    @patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache")
    def test_disabled_early_send_keeps_the_regular_cache_checkpoint(self, checkpoint):
        # Non-unified caches fail the startup gate and keep the regular result path.
        cache = Mock(spec=RadixCache)
        scheduler, req = self._process_result(False, cache, early_send_on=False)
        checkpoint.assert_called_once_with(req, cache)
        self.assertEqual(scheduler.disagg_prefill_early_send_stats["deferred"], 0)
        self.assertFalse(scheduler.disagg_prefill_deferred_frees)

    def test_stages_that_disagree_on_early_send_hold_and_free_alike(self):
        # Stage A sent the last chunk early, stage B kept the result path (e.g. a
        # PP-matched decode). Both checkpoint now, hold the dedup's frees, and free
        # them at the same release.
        dup = torch.arange(4)
        state_free = FreeComponentDeviceSlot(
            indices=[torch.tensor([7])], component_type=ComponentType.MAMBA
        )

        # The insert found the prefix, and the state it added pushed an older one
        # past the path cap: free the duplicate pages and the trimmed state's slot.
        def checkpoint(req, tree_cache):
            tree_cache._apply_cache_actions([FreeDeviceKV(indices=[dup]), state_free])

        stages = []
        with patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache", checkpoint):
            for early_sent in (True, False):
                storage = SimpleNamespace(free_token_rows=Mock())
                mamba = Mock()
                cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
                cache.cache_controller = None
                cache.kv_storage = lambda storage=storage: storage
                cache.components = {ComponentType.MAMBA: mamba}
                scheduler, req = self._process_result(early_sent, cache)
                stages.append((scheduler, req, storage, mamba))
        for scheduler, req, storage, mamba in stages:
            storage.free_token_rows.assert_not_called()
            mamba.apply_component_action.assert_not_called()
            self.assertIn(req, scheduler.disagg_prefill_deferred_frees)
        for scheduler, req, storage, mamba in stages:  # the consensus release
            scheduler._apply_deferred_frees(req)
            storage.free_token_rows.assert_called_once_with(dup, rotation_base=None)
            mamba.apply_component_action.assert_called_once_with(state_free)
            self.assertFalse(scheduler.disagg_prefill_deferred_frees)

    def test_inflight_release_applies_held_frees_before_retiring(self):
        for poll, requested_abort in (
            (KVPoll.Success, False),
            (KVPoll.Failed, False),
            (KVPoll.Failed, True),
        ):
            with (
                self.subTest(poll=poll, requested_abort=requested_abort),
                patch(
                    "sglang.srt.disaggregation.prefill.poll_and_all_reduce_transfer_release",
                    return_value=([poll], {0} if requested_abort else set()),
                ),
            ):
                calls = Mock()
                scheduler = _Scheduler()
                scheduler.tree_cache = calls.tree_cache
                scheduler.request_retirer = calls.retirer
                scheduler.handle_inflight_transfer_failure = calls.failure
                scheduler._release_mm_inputs = Mock()
                scheduler.attn_cp_cpu_group = scheduler.attn_tp_cpu_group = object()
                scheduler.scheduler_stage_metrics = None
                req = _Req()
                req.disagg_kv_sender.is_source_release_safe.return_value = True
                req.pending_bootstrap = False
                req.return_routed_experts = False
                req.finished_reason = FINISH_ABORT()
                req.time_stats.set_prefill_kv_transfer_finish_time = Mock()
                frees = [FreeDeviceKV(indices=[torch.arange(4)])]
                scheduler.disagg_prefill_deferred_frees = {req: frees}
                move([req], scheduler.disagg_prefill_transfer_queue)
                self.assertEqual(_poll_queue(scheduler), [req])
                self.assertFalse(scheduler.disagg_prefill_deferred_frees)
                names = [c[0] for c in calls.mock_calls]
                self.assertEqual(
                    names,
                    (["failure"] if poll == KVPoll.Failed else [])
                    + ["tree_cache.apply_deferred_frees", "retirer.release"],
                )
                calls.tree_cache.apply_deferred_frees.assert_called_once_with(frees)
                if poll == KVPoll.Failed:
                    calls.failure.assert_called_once_with(
                        req, requested_abort=requested_abort
                    )

    def test_eviction_runs_outside_a_deferral(self):
        # Eviction frees only unlocked nodes, so it must not join the held frees.
        class _Cache(UnifiedRadixCache):
            def __init__(self):
                self.sinks_seen = []

            @property
            def disable(self):  # read first by the eviction body
                self.sinks_seen.append(self._deferred_free_sink)
                return True

        cache, held = _Cache(), []
        with cache.defer_device_frees(held):
            cache._evict(EvictParams(num_tokens=1))
            self.assertIs(cache._deferred_free_sink, held)
        self.assertEqual(cache.sinks_seen, [None])


class TestReleaseAfterSendsDrain(CustomTestCase):
    """Failed or aborted rows always wait for the transfer worker to drain,
    bounded by one shared timeout per scheduler pass."""

    ROOM = 7

    def setUp(self):
        super().setUp()
        override = get_context().override_server_args(
            disaggregation_decode_allocation_policy="early"
        )
        override.install()
        self.addCleanup(override.restore)

    def _scheduler_with_chunk_in_flight(self):
        """A request whose room has one chunk dequeued by the transfer worker;
        ``calls`` records the release steps and the chunk's end in order."""
        calls = Mock()
        scheduler = _Scheduler()
        scheduler.tree_cache = calls.tree_cache
        scheduler.request_retirer = calls.retirer
        scheduler.req_to_metadata_buffer_idx_allocator = calls.metadata
        scheduler.feed_watchdog = Mock()
        scheduler.metrics_reporter.enable_metrics = True
        scheduler.metrics_collector = Mock()
        manager = CommonKVManager.__new__(CommonKVManager)
        manager._staging_outstanding = {self.ROOM: 1}
        manager._deferred_ack_poisoned_rooms = set()
        req = _Req()
        req.disagg_kv_sender = sender = CommonKVSender.__new__(CommonKVSender)
        sender.kv_mgr, sender.bootstrap_room = manager, self.ROOM
        sender.abort, sender.clear = calls.sender.abort, calls.sender.clear

        def chunk_ends(_interval):
            calls.chunk_ends()
            manager._staging_outstanding[self.ROOM] = 0

        return calls, scheduler, manager, req, chunk_ends

    def test_failed_transfer_frees_after_the_chunk_in_flight(self):
        calls, scheduler, manager, req, chunk_ends = (
            self._scheduler_with_chunk_in_flight()
        )
        scheduler.handle_inflight_transfer_failure = calls.failure
        scheduler._release_mm_inputs = Mock()
        scheduler.attn_cp_cpu_group = scheduler.attn_tp_cpu_group = object()
        scheduler.scheduler_stage_metrics = None
        req.pending_bootstrap = False
        req.finished_reason = FINISH_ABORT()
        frees = [FreeDeviceKV(indices=[torch.arange(4)])]
        scheduler.disagg_prefill_deferred_frees = {req: frees}
        move([req], scheduler.disagg_prefill_transfer_queue)
        with (
            patch(
                "sglang.srt.disaggregation.prefill.poll_and_all_reduce_transfer_release",
                return_value=([KVPoll.Failed], set()),
            ),
            patch(
                "sglang.srt.disaggregation.prefill.time.sleep",
                side_effect=chunk_ends,
            ),
        ):
            self.assertEqual(scheduler.process_disagg_prefill_transfer_queue(), [req])
            # The failure clears the room, so no later chunk is read; the
            # held frees are pages the chunk in flight may read.
            self.assertEqual(
                [c[0] for c in calls.mock_calls],
                ["failure", "chunk_ends", "tree_cache.apply_deferred_frees"]
                + ["retirer.release", "metadata.free"],
            )
            self.assertFalse(manager.awaits_dequeued_chunk(self.ROOM))
            scheduler.feed_watchdog.assert_called()
            observe = scheduler.metrics_collector.observe_prefill_release_drain
            observe.assert_called_once_with(ANY, "drained")

    def test_aborted_result_frees_after_the_chunk_in_flight(self):
        calls, scheduler, manager, req, chunk_ends = (
            self._scheduler_with_chunk_in_flight()
        )
        with (
            patch(
                "sglang.srt.disaggregation.prefill.time.sleep",
                side_effect=chunk_ends,
            ),
        ):
            self.assertTrue(scheduler._retire_aborted_prefill_result(req))
            # The abort stops the chunks still queued; the metadata row and
            # the KV go once the chunk in flight ended.
            self.assertEqual(
                [c[0] for c in calls.mock_calls],
                [
                    "sender.abort",
                    "sender.clear",
                    "chunk_ends",
                    "metadata.free",
                    "retirer.release",
                ],
            )
            self.assertFalse(manager.awaits_dequeued_chunk(self.ROOM))

    def test_waits_of_one_pass_share_the_timeout(self):
        """Two rooms whose chunk never ends are released in one pass: the second
        release must not stall the scheduler for a timeout of its own."""
        calls, scheduler, manager, req, chunk_ends = (
            self._scheduler_with_chunk_in_flight()
        )
        clock = [0.0]

        def tick(_interval):
            clock[0] += 1
            self.assertLess(clock[0], 10, "waited past the timeout")

        sleeps = Mock(side_effect=tick)
        observe = scheduler.metrics_collector.observe_prefill_release_drain
        with (
            envs.SGLANG_DISAGGREGATION_PREFILL_RELEASE_DRAIN_TIMEOUT.override(3.0),
            patch(
                "sglang.srt.disaggregation.prefill.time",
                SimpleNamespace(monotonic=lambda: clock[0], sleep=sleeps),
            ),
            self.assertLogs("sglang.srt.disaggregation.prefill", "WARNING") as logs,
        ):
            for _ in range(2):
                req.metadata_buffer_index = 7
                self.assertTrue(scheduler._retire_aborted_prefill_result(req))
            self.assertEqual(sleeps.call_count, 3)
            self.assertEqual(
                [c.args for c in observe.call_args_list],
                [(3.0, "timeout"), (0.0, "timeout")],
            )
            # The chunk never ended: the rows are freed as without the wait.
            self.assertTrue(manager.awaits_dequeued_chunk(self.ROOM))
            self.assertEqual(calls.retirer.release.call_count, 2)

            # The next poll of the transfer queue starts a new pass.
            scheduler.scheduler_stage_metrics = None
            scheduler.process_disagg_prefill_transfer_queue()
            sleeps.side_effect = chunk_ends
            req.metadata_buffer_index = 7
            self.assertTrue(scheduler._retire_aborted_prefill_result(req))
            self.assertEqual(observe.call_args.args, (0.0, "drained"))
        self.assertEqual(len(logs.output), 2)
        self.assertIn("with a chunk still in flight", logs.output[0])

    def test_unsettled_send_is_not_waited_for(self):
        calls, scheduler, manager, req, _ = self._scheduler_with_chunk_in_flight()
        # The backend could not tell when the room's send ends: its count stays.
        manager._deferred_ack_targets = {}
        manager.poison_deferred_ack_room(self.ROOM)
        with (
            patch(
                "sglang.srt.disaggregation.prefill.time.sleep",
                side_effect=AssertionError("waited for a count that never clears"),
            ),
            self.assertNoLogs("sglang.srt.disaggregation.prefill", "WARNING"),
        ):
            self.assertTrue(scheduler._retire_aborted_prefill_result(req))
        calls.retirer.release.assert_called_once_with(req, checkpoint=False)
        scheduler.metrics_collector.observe_prefill_release_drain.assert_not_called()

    def test_fake_sender_is_not_waited_for(self):
        """A warmup or health-check request has a fake sender, on the fake
        backend's manager or on a real one whose room number another request
        may be sending under."""
        _, scheduler, manager, req, _ = self._scheduler_with_chunk_in_flight()
        for kv_mgr in (FakeKVManager.__new__(FakeKVManager), manager):
            req.disagg_kv_sender = FakeKVSender(kv_mgr, "host:0", self.ROOM)
            req.metadata_buffer_index = 7
            with (
                self.subTest(manager=type(kv_mgr).__name__),
                patch(
                    "sglang.srt.disaggregation.prefill.time.sleep",
                    side_effect=AssertionError("waited for another sender's chunk"),
                ),
            ):
                self.assertTrue(scheduler._retire_aborted_prefill_result(req))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
