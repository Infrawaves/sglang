"""Demand image preprocessing between the scheduler and the tokenizer.

Scheduler: one MaterializeImagesReq per newly needed image set, features
attached only from the reply the request waits for, and every other reply
(late, stale, for a finished or aborted request) released. Tokenizer: every
MaterializeImagesReq gets exactly one ImagesReadyReq, and prepared transport
leases are cancelled whenever the reply carries no features.
"""

import asyncio
import gc
import weakref
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import msgspec
import pytest
import torch
import zmq
import zmq.asyncio

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers.io_struct import (  # noqa: E402
    GenerateReqInput,
    ImagesReadyReq,
    MaterializeImagesReq,
    TokenizedGenerateReqInput,
    async_sock_recv,
    sock_send,
)
from sglang.srt.managers.mm_utils import (  # noqa: E402
    ShmPointerMMData,
    discard_shm_features,
    has_shm_features,
)
from sglang.srt.managers.req_types import MultimodalProcessorOutput  # noqa: E402
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.managers.scheduler_components.request_list import (  # noqa: E402
    IndexedReqList,
    ListKind,
)
from sglang.srt.managers.tokenizer_manager import ReqState  # noqa: E402
from sglang.srt.multimodal.demand_preprocess import (  # noqa: E402
    DemandImageSources,
    ImageDemandStatus,
)
from sglang.srt.runtime_context import get_context  # noqa: E402
from sglang.srt.utils.network import await_zmq_send  # noqa: E402
from sglang.test.tokenizer_fixtures import tokenizer_manager_scope  # noqa: E402

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class _Item:
    def __init__(self, offsets, hash_=1, feature=None):
        self.offsets = offsets
        self.hash = hash_
        self.pad_value = hash_ + 100
        self.feature = feature
        self.model_specific_data = {}
        self.release_transport_proxies = Mock()


class _Req:
    """Weak-referenceable stand-in for the scheduler's Req."""

    def __init__(self, rid, spans, input_len=40):
        self.rid = rid
        self.mm_demand = None
        self.origin_input_ids = [0] * input_len
        self.multimodal_inputs = SimpleNamespace(
            mm_items=[_Item([span], hash_=index) for index, span in enumerate(spans)]
        )
        self._finished = False

    def finished(self):
        return self._finished


_SPANS = [(3, 6), (10, 13), (20, 29)]


def _scheduler():
    scheduler = object.__new__(Scheduler)
    scheduler._image_demand_reqs = weakref.WeakValueDictionary()
    scheduler.ipc_channels = SimpleNamespace(send_to_tokenizer=Mock())
    return scheduler


def _registered(scheduler, rid="r", ticket=3):
    req = _Req(rid, _SPANS)
    scheduler._register_image_demand(req, ticket)
    return req


def _reply(req, materialization_id, indices, **kwargs):
    targets = req.multimodal_inputs.mm_items
    items = [
        _Item(list(targets[index].offsets), targets[index].hash, torch.ones(2))
        for index in indices
    ]
    return ImagesReadyReq(
        rid=req.rid,
        ticket=req.mm_demand.ticket,
        materialization_id=materialization_id,
        image_indices=list(indices),
        mm_inputs=SimpleNamespace(mm_items=items),
        **kwargs,
    )


def _wait(scheduler, req, prefix_len):
    failures = []
    assert req.mm_demand.blocks(prefix_len)
    scheduler._await_demand_images(req, failures)
    return failures


def test_waiting_request_asks_once_per_newly_needed_image_set():
    scheduler = _scheduler()
    req = _registered(scheduler)
    send = scheduler.ipc_channels.send_to_tokenizer.send_output

    assert _wait(scheduler, req, 12) == []
    assert _wait(scheduler, req, 12) == []
    assert send.call_count == 1
    message, owner = send.call_args.args
    assert isinstance(message, MaterializeImagesReq)
    assert (message.rid, message.ticket) == ("r", 3)
    assert (message.materialization_id, message.image_indices) == (0, [1, 2])
    assert owner is req

    # The prefix shrinks below image 0: only image 0 is asked for.
    _wait(scheduler, req, 0)
    assert send.call_count == 2
    assert send.call_args.args[0].image_indices == [0]


def test_reply_attaches_features_and_unblocks_admission():
    scheduler = _scheduler()
    req = _registered(scheduler)
    _wait(scheduler, req, 12)
    reply = _reply(req, 0, [1, 2])
    sent = list(reply.mm_inputs.mm_items)

    scheduler.handle_images_ready(reply)

    targets = req.multimodal_inputs.mm_items
    assert targets[0].feature is None
    assert torch.equal(targets[1].feature, torch.ones(2))
    assert torch.equal(targets[2].feature, torch.ones(2))
    assert all(item.feature is None for item in sent)
    assert not any(item.release_transport_proxies.called for item in sent)
    assert not req.mm_demand.blocks(12)


@pytest.mark.parametrize(
    "late",
    [
        "finished",  # finished meanwhile (e.g. client abort while waiting)
        "aborted",  # release_mm_inputs_on_abort dropped the inputs
        "gone",  # the request object no longer exists
        "stale_ticket",  # reply for an older incarnation of the rid
        "duplicate",  # the round was already answered
    ],
)
def test_late_or_stale_reply_only_releases_its_features(late):
    scheduler = _scheduler()
    req = _registered(scheduler)
    _wait(scheduler, req, 0)
    reply = _reply(req, 0, [0, 1, 2])
    sent = list(reply.mm_inputs.mm_items)
    if late == "finished":
        req._finished = True
    elif late == "aborted":
        req.multimodal_inputs = None
    elif late == "gone":
        # The mock's call records are the last strong references.
        scheduler.ipc_channels.send_to_tokenizer.reset_mock()
        del req
        gc.collect()
        assert "r" not in scheduler._image_demand_reqs
    elif late == "stale_ticket":
        reply.ticket += 1
    elif late == "duplicate":
        scheduler.handle_images_ready(_reply(req, 0, [0, 1, 2]))

    scheduler.handle_images_ready(reply)

    for item in sent:
        item.release_transport_proxies.assert_called_once_with()
        assert item.feature is None


def test_error_reply_fails_the_request_with_its_status():
    scheduler = _scheduler()
    req = _registered(scheduler)
    _wait(scheduler, req, 0)
    reply = ImagesReadyReq(
        rid="r",
        ticket=3,
        materialization_id=0,
        image_indices=[0, 1, 2],
        error_msg="Could not decode image: image is corrupted or truncated",
        status_code=400,
    )

    scheduler.handle_images_ready(reply)

    demand = req.mm_demand
    assert demand.status == [ImageDemandStatus.FAILED] * 3
    assert (demand.error_msg, demand.status_code) == (reply.error_msg, 400)
    failures = []
    assert demand.blocks(0)
    scheduler._await_demand_images(req, failures)
    assert failures == [req]


def test_reply_that_disagrees_with_the_metadata_fails_and_is_released():
    scheduler = _scheduler()
    req = _registered(scheduler)
    _wait(scheduler, req, 0)
    reply = _reply(req, 0, [0, 1, 2])
    reply.mm_inputs.mm_items[1].offsets = [(11, 14)]
    sent = list(reply.mm_inputs.mm_items)

    scheduler.handle_images_ready(reply)

    assert all(item.feature is None for item in req.multimodal_inputs.mm_items)
    for item in sent:
        item.release_transport_proxies.assert_called_once_with()
    assert req.mm_demand.status_code == 500
    assert req.mm_demand.failed(0)


def test_images_cut_by_auto_truncate_are_never_requested():
    scheduler = _scheduler()
    # The prompt ends inside image 1; image 2 lies wholly past the end.
    req = _Req("r", _SPANS, input_len=12)
    scheduler._register_image_demand(req, 3)

    assert req.mm_demand.offsets == [(3, 6), (10, 13)]
    _wait(scheduler, req, 0)
    message = scheduler.ipc_channels.send_to_tokenizer.send_output.call_args.args[0]
    assert message.image_indices == [0, 1]


def test_images_ready_reconstruction_passes_the_model_token_modalities():
    scheduler = _scheduler()
    scheduler.model_config = SimpleNamespace(requires_mm_token_modalities={"image"})
    scheduler._gather_vmm_materialization_errors = Mock(return_value=[None])
    recv_req = ImagesReadyReq(
        rid="r",
        ticket=3,
        materialization_id=0,
        image_indices=[0],
        mm_inputs=MultimodalProcessorOutput(mm_items=[]),
    )

    with patch(
        "sglang.srt.managers.scheduler.MultimodalInputs.from_processor_output"
    ) as convert:
        scheduler._materialize_images_ready(recv_req)

    convert.assert_called_once()
    assert convert.call_args.kwargs == {"requires_mm_token_modalities": {"image"}}
    assert recv_req.mm_inputs is convert.return_value


def test_images_ready_local_reconstruction_error_does_not_double_release():
    scheduler = _scheduler()
    scheduler.model_config = SimpleNamespace(requires_mm_token_modalities=False)
    scheduler._gather_vmm_materialization_errors = Mock(
        return_value=["RuntimeError: vmm failed"]
    )
    item = _Item([(3, 6)], hash_=0, feature=torch.ones(2))
    recv_req = ImagesReadyReq(
        rid="r",
        ticket=3,
        materialization_id=0,
        image_indices=[0],
        mm_inputs=MultimodalProcessorOutput(mm_items=[item]),
    )

    with patch(
        "sglang.srt.managers.scheduler.MultimodalInputs.from_processor_output",
        side_effect=RuntimeError("vmm failed"),
    ):
        scheduler._materialize_images_ready(recv_req)

    assert recv_req.mm_inputs is None
    assert recv_req.status_code == 500
    assert "rank 0: RuntimeError: vmm failed" in recv_req.error_msg
    # from_processor_output already releases proxies on local failure.
    item.release_transport_proxies.assert_not_called()


def test_images_ready_remote_rank_error_releases_local_items():
    scheduler = _scheduler()
    scheduler.model_config = SimpleNamespace(requires_mm_token_modalities=False)
    scheduler._gather_vmm_materialization_errors = Mock(
        return_value=[None, "RuntimeError: peer failed"]
    )
    item = _Item([(3, 6)], hash_=0, feature=torch.ones(2))
    rebuilt = MultimodalProcessorOutput(mm_items=[item])
    recv_req = ImagesReadyReq(
        rid="r",
        ticket=3,
        materialization_id=0,
        image_indices=[0],
        mm_inputs=MultimodalProcessorOutput(mm_items=[]),
    )

    with patch(
        "sglang.srt.managers.scheduler.MultimodalInputs.from_processor_output",
        return_value=rebuilt,
    ):
        scheduler._materialize_images_ready(recv_req)

    assert recv_req.mm_inputs is None
    assert recv_req.status_code == 500
    assert "rank 1: RuntimeError: peer failed" in recv_req.error_msg
    item.release_transport_proxies.assert_called_once_with()
    assert item.feature is None


def test_failed_request_missing_from_the_waiting_queue_is_logged():
    scheduler = _scheduler()
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    req = _registered(scheduler)

    with (
        get_context().override_server_args(disaggregation_mode="prefill"),
        patch("sglang.srt.managers.scheduler.logger") as logger,
    ):
        scheduler._abort_demand_image_failures([req])

    logger.warning.assert_called_once()
    assert "r" in logger.warning.call_args.args


def test_images_ready_shm_features_are_found_and_discarded():
    pointer = Mock(spec=ShmPointerMMData)
    reply = ImagesReadyReq(
        rid="r",
        ticket=3,
        materialization_id=0,
        image_indices=[0],
        mm_inputs=MultimodalProcessorOutput(
            mm_items=[
                SimpleNamespace(
                    feature=pointer, precomputed_embeddings=None, model_specific_data={}
                )
            ]
        ),
    )

    assert has_shm_features([reply])
    discard_shm_features(reply)
    pointer.close_and_unlink.assert_called_once_with()


# --------------------------------------------------------------------------
# Tokenizer side
# --------------------------------------------------------------------------


def _demand(ticket=3):
    return DemandImageSources(
        ticket=ticket,
        sources=[b"x"],
        content_digests=["sha256:" + "00" * 32],
        artifacts=[None],
        offsets=[(3, 6)],
    )


@pytest.fixture
def manager():
    with tokenizer_manager_scope() as manager:
        yield manager


def _configure_materialization(manager, materialize):
    manager.mm_processor = SimpleNamespace(
        materialize_images_async=materialize,
        finalize_cache_identities=Mock(),
    )
    manager.cuda_vmm_feature_transport = SimpleNamespace(
        prepare_for_dispatch_async=AsyncMock(return_value=["lease"]),
        cancel_for_dispatch=Mock(),
    )
    manager._dispatch_to_scheduler = Mock()


def _state(demand):
    state = ReqState(
        out_list=[], finished=False, event=asyncio.Event(), obj=Mock(), time_stats=None
    )
    state.mm_demand = demand
    return state


def _materialize_req(ticket=3):
    return MaterializeImagesReq(
        rid="r", ticket=ticket, materialization_id=0, image_indices=[0]
    )


def _run(manager, recv_req, wrap_shm=None):
    wrap_shm = wrap_shm or Mock(side_effect=lambda reply: reply)
    with (
        envs.SGLANG_MM_PRECOMPUTE_HASH.override(False),
        patch("sglang.srt.managers.tokenizer_manager.wrap_shm_features", wrap_shm),
    ):
        asyncio.run(manager._materialize_images(recv_req))
    manager._dispatch_to_scheduler.assert_called_once()
    reply = manager._dispatch_to_scheduler.call_args.args[0]
    assert isinstance(reply, ImagesReadyReq)
    assert (reply.rid, reply.ticket, reply.image_indices) == ("r", 3, [0])
    return reply


def test_tokenizer_replies_with_features(manager):
    output = MultimodalProcessorOutput(mm_items=[])
    _configure_materialization(manager, AsyncMock(return_value=output))
    manager.rid_to_state["r"] = _state(_demand())

    reply = _run(manager, _materialize_req())

    assert reply.error_msg is None and reply.mm_inputs is not None
    manager.mm_processor.finalize_cache_identities.assert_called_once_with(output)
    manager.cuda_vmm_feature_transport.cancel_for_dispatch.assert_not_called()


@pytest.mark.parametrize("gone", ["missing", "finished", "aborted", "new_ticket"])
def test_tokenizer_replies_400_for_a_request_that_is_gone(manager, gone):
    materialize = AsyncMock()
    _configure_materialization(manager, materialize)
    recv_req = _materialize_req()
    if gone != "missing":
        state = _state(_demand(ticket=4 if gone == "new_ticket" else 3))
        state.finished = gone == "finished"
        state.abort_sent = gone == "aborted"
        manager.rid_to_state["r"] = state

    reply = _run(manager, recv_req)

    materialize.assert_not_called()
    assert (reply.mm_inputs, reply.status_code) == (None, 400)


def test_tokenizer_cancels_leases_when_the_request_ends_during_preprocessing(manager):
    _configure_materialization(manager, None)
    state = _state(_demand())
    manager.rid_to_state["r"] = state

    async def materialize(demand, indices):
        state.abort_sent = True
        return MultimodalProcessorOutput(mm_items=[])

    manager.mm_processor.materialize_images_async = materialize

    reply = _run(manager, _materialize_req())

    assert (reply.mm_inputs, reply.status_code) == (None, 400)
    manager.cuda_vmm_feature_transport.cancel_for_dispatch.assert_called_once_with(
        ["lease"]
    )


@pytest.mark.parametrize(
    "error, status, message",
    [
        (
            ValueError("Could not decode image: image is corrupted or truncated"),
            400,
            "Could not decode image: image is corrupted or truncated",
        ),
        (RuntimeError("boom"), 500, "Image preprocessing failed: RuntimeError: boom"),
    ],
)
def test_tokenizer_maps_preprocessing_errors(manager, error, status, message):
    _configure_materialization(manager, AsyncMock(side_effect=error))
    manager.rid_to_state["r"] = _state(_demand())

    reply = _run(manager, _materialize_req())

    assert (reply.mm_inputs, reply.status_code, reply.error_msg) == (
        None,
        status,
        message,
    )


def test_tokenizer_wraps_reply_features_in_shm(manager):
    _configure_materialization(
        manager, AsyncMock(return_value=MultimodalProcessorOutput(mm_items=[]))
    )
    manager.rid_to_state["r"] = _state(_demand())
    wrap_shm = Mock(side_effect=lambda reply: reply)

    reply = _run(manager, _materialize_req(), wrap_shm)

    wrap_shm.assert_called_once_with(reply)
    assert reply.error_msg is None


def test_tokenizer_replies_500_when_shm_wrapping_fails(manager):
    _configure_materialization(
        manager, AsyncMock(return_value=MultimodalProcessorOutput(mm_items=[]))
    )
    manager.rid_to_state["r"] = _state(_demand())

    with patch("sglang.srt.managers.tokenizer_manager.discard_shm_features") as discard:
        reply = _run(manager, _materialize_req(), Mock(side_effect=OSError("no shm")))

    discard.assert_called_once_with(reply)
    assert (reply.mm_inputs, reply.status_code) == (None, 500)
    manager.cuda_vmm_feature_transport.cancel_for_dispatch.assert_called_once_with(
        ["lease"]
    )


def test_tokenizer_sends_an_error_reply_when_the_reply_send_fails(manager):
    _configure_materialization(
        manager, AsyncMock(return_value=MultimodalProcessorOutput(mm_items=[]))
    )
    manager._mm_demand_tasks = set()
    manager.rid_to_state["r"] = _state(_demand())
    manager._dispatch_to_scheduler.side_effect = [RuntimeError("socket closed"), None]

    async def main():
        manager._handle_materialize_images_req(_materialize_req())
        (task,) = manager._mm_demand_tasks
        await asyncio.wait([task])
        await asyncio.sleep(0)  # let the done callbacks run

    with (
        envs.SGLANG_MM_PRECOMPUTE_HASH.override(False),
        patch(
            "sglang.srt.managers.tokenizer_manager.wrap_shm_features",
            side_effect=lambda reply: reply,
        ),
    ):
        asyncio.run(main())

    assert manager._dispatch_to_scheduler.call_count == 2
    retry = manager._dispatch_to_scheduler.call_args.args[0]
    assert isinstance(retry, ImagesReadyReq)
    assert (retry.rid, retry.ticket, retry.image_indices) == ("r", 3, [0])
    assert (retry.mm_inputs, retry.status_code) == (None, 500)
    assert "socket closed" in retry.error_msg
    assert not manager._mm_demand_tasks


def test_tokenizer_cancels_leases_when_dispatch_fails(manager):
    _configure_materialization(
        manager, AsyncMock(return_value=MultimodalProcessorOutput(mm_items=[]))
    )
    manager.rid_to_state["r"] = _state(_demand())
    manager._dispatch_to_scheduler.side_effect = RuntimeError("socket closed")

    with (
        pytest.raises(RuntimeError, match="socket closed"),
        envs.SGLANG_MM_PRECOMPUTE_HASH.override(False),
        patch(
            "sglang.srt.managers.tokenizer_manager.wrap_shm_features",
            side_effect=lambda reply: reply,
        ),
        patch("sglang.srt.managers.tokenizer_manager.discard_shm_features") as discard,
    ):
        asyncio.run(manager._materialize_images(_materialize_req()))

    discard.assert_called_once()
    manager.cuda_vmm_feature_transport.cancel_for_dispatch.assert_called_once_with(
        ["lease"]
    )


def test_register_attaches_the_sources_to_the_request_state(manager):
    _configure_materialization(manager, None)
    manager.rid_to_state["r"] = _state(None)
    tokenized = SimpleNamespace(rid="r", mm_demand_ticket=None)
    demand = _demand()

    manager._register_mm_demand(tokenized, demand)

    assert tokenized.mm_demand_ticket == 3
    assert manager.rid_to_state["r"].mm_demand is demand


def test_switch_off_keeps_every_request_on_the_full_path(manager):
    _configure_materialization(manager, None)
    manager._mm_demand_supported = None
    request = GenerateReqInput(text="hi", image_data=["image.png"], rid="r")
    manager.rid_to_state["r"] = _state(None)

    with (
        envs.SGLANG_K3_IMAGE_DEMAND_PREPROCESS.override(False),
        patch("sglang.srt.managers.tokenizer_manager.logger") as logger,
    ):
        assert not manager._mm_demand_eligible(request)

    assert manager._mm_demand_supported is False
    logger.warning.assert_not_called()
    # Without a ticket the scheduler never builds demand state for a request.
    defaults = {
        field.name: field.default
        for field in msgspec.structs.fields(TokenizedGenerateReqInput)
    }
    assert defaults["mm_demand_ticket"] is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"sampling_params": {"n": 2}},
        {"sampling_params": {"beam_width": 4}},
        {"session_params": {"id": "s"}},
        {"video_data": ["clip.mp4"]},
    ],
)
def test_requests_that_need_features_up_front_are_not_eligible(manager, overrides):
    _configure_materialization(manager, None)
    manager._mm_demand_supported = True
    manager.rid_to_state["r"] = _state(None)
    request = GenerateReqInput(
        text="hi", image_data=["image.png"], rid="r", **overrides
    )

    assert not manager._mm_demand_eligible(request)


def test_switch_on_without_pd_fails_startup(manager):
    start_service = Mock()

    with (
        envs.SGLANG_K3_IMAGE_DEMAND_PREPROCESS.override(True),
        patch(
            "sglang.srt.managers.tokenizer_manager.get_disagg",
            return_value=SimpleNamespace(
                disaggregation_mode=DisaggregationMode.NULL.value
            ),
        ),
        patch(
            "sglang.srt.managers.tokenizer_manager.start_disagg_service",
            start_service,
        ),
        pytest.raises(ValueError, match="only supports PD prefill.*WAIT_FOR_MM"),
    ):
        manager.init_disaggregation()

    start_service.assert_not_called()


@pytest.mark.parametrize(
    "mode, enabled",
    [
        (DisaggregationMode.PREFILL, True),
        # P and D may share one env; decode warns later and keeps the full path.
        (DisaggregationMode.DECODE, True),
        (DisaggregationMode.NULL, False),
    ],
)
def test_startup_check_accepts_pd_or_switch_off(manager, mode, enabled):
    manager.disaggregation_mode = mode

    with envs.SGLANG_K3_IMAGE_DEMAND_PREPROCESS.override(enabled):
        manager._check_mm_demand_disaggregation_mode()


def _preparation_scheduler(local_prefix=0, storage_hint=0):
    scheduler = _scheduler()
    scheduler.tree_cache = SimpleNamespace(
        get_prefetch_prefix_hint=lambda handle: storage_hint,
    )
    req = _registered(scheduler)
    req.to_finish = None
    req.kv = SimpleNamespace(holds_kv=False)
    req.cache_request_handle = object()
    req.prefix_len, req.host_hit_length = local_prefix, 0
    req.init_next_round_input = Mock()
    return scheduler, req


@pytest.mark.parametrize("prefix,needed", [(0, [0, 1, 2]), (12, [1, 2]), (30, [])])
def test_local_prefix_prepares_images_before_admission(prefix, needed):
    scheduler, req = _preparation_scheduler(prefix)
    scheduler._prepare_demand_images(req)
    messages = scheduler.ipc_channels.send_to_tokenizer.send_output.call_args_list
    assert [call.args[0].image_indices for call in messages] == (
        [needed] if needed else []
    )
    req.init_next_round_input.assert_called_once_with(
        scheduler.tree_cache, cow_mamba=False
    )


def test_host_hit_is_included_in_early_image_preparation():
    scheduler, req = _preparation_scheduler(6)
    req.host_hit_length = 8
    scheduler._prepare_demand_images(req)
    assert req.mm_demand.pending == {0: (2,)}


def test_pending_query_waits_for_the_scheduler_published_hint():
    scheduler, req = _preparation_scheduler(0, None)
    scheduler._prepare_demand_images(req)
    assert req.mm_demand.pending == {}
    req.init_next_round_input.assert_not_called()
    scheduler.tree_cache.get_prefetch_prefix_hint = lambda handle: 14
    scheduler._prepare_demand_images(req)
    assert req.mm_demand.pending == {0: (2,)}


def test_failed_storage_read_cannot_admit_unprepared_images():
    scheduler, req = _preparation_scheduler(0, 14)
    scheduler._prepare_demand_images(req)
    scheduler.handle_images_ready(_reply(req, 0, [2]))
    assert req.mm_demand.blocks(0)
    scheduler.tree_cache.get_prefetch_prefix_hint = lambda handle: 0
    scheduler._prepare_demand_images(req)
    assert req.mm_demand.pending == {1: (0, 1)}
    assert req.mm_demand.blocks(0)
    scheduler.handle_images_ready(_reply(req, 1, [0, 1]))
    assert not req.mm_demand.blocks(0)


def test_prefix_shrink_prepares_only_newly_exposed_images():
    scheduler, req = _preparation_scheduler(0, storage_hint=14)
    scheduler._prepare_demand_images(req)
    assert req.mm_demand.pending == {0: (2,)}
    # Steady storage hint skips redundant radix matching even though historical
    # images 0 and 1 remain NOT_REQUESTED.
    scheduler._prepare_demand_images(req)
    assert req.init_next_round_input.call_count == 1
    # Shrinking the storage hint re-probes and requests only newly exposed images.
    scheduler.tree_cache.get_prefetch_prefix_hint = lambda handle: 0
    scheduler._prepare_demand_images(req)
    scheduler._prepare_demand_images(req)
    assert req.mm_demand.pending == {0: (2,), 1: (0, 1)}
    assert req.init_next_round_input.call_count == 2


def test_preparation_skips_matching_after_first_probe_even_with_prefix_hit():
    scheduler, req = _preparation_scheduler(local_prefix=14)
    scheduler._prepare_demand_images(req)
    assert req.mm_demand.pending == {0: (2,)}
    assert req.mm_demand.has_unrequested()
    assert req.init_next_round_input.call_count == 1

    # Subsequent steps while queued do not re-match while storage hint is unchanged.
    scheduler._prepare_demand_images(req)
    scheduler.handle_images_ready(_reply(req, 0, [2]))
    scheduler._prepare_demand_images(req)
    assert req.init_next_round_input.call_count == 1


def test_preparation_skips_matching_when_all_images_are_already_requested_or_ready():
    scheduler, req = _preparation_scheduler(0)
    scheduler._prepare_demand_images(req)
    assert req.init_next_round_input.call_count == 1
    assert not req.mm_demand.has_unrequested()

    # Subsequent polls while in flight or after ready do not re-match.
    scheduler._prepare_demand_images(req)
    scheduler.handle_images_ready(_reply(req, 0, [0, 1, 2]))
    scheduler._prepare_demand_images(req)
    assert req.init_next_round_input.call_count == 1


def test_preparation_handles_missing_bootstrap_queue():
    scheduler, req = _preparation_scheduler()
    scheduler.disagg_prefill_bootstrap_queue = None
    scheduler.waiting_queue = [req]
    scheduler.suspended_prefill_queue = []
    scheduler._prepare_queued_demand_images()
    assert req.mm_demand.pending == {0: (0, 1, 2)}


def test_pd_role_switch_refreshes_mm_demand_and_drop_decode_flags(manager):
    manager._mm_demand_supported = True
    manager._drop_decode_mm_features = False
    manager.disaggregation_mode = DisaggregationMode.PREFILL

    with envs.SGLANG_DISAGG_DECODE_DROP_MM_FEATURES.override(True):
        manager._sync_disaggregation_mode(DisaggregationMode.DECODE)
        assert manager.disaggregation_mode == DisaggregationMode.DECODE
        assert manager._mm_demand_supported is None
        assert manager._drop_decode_mm_features is True

        manager._mm_demand_supported = False
        manager._sync_disaggregation_mode(DisaggregationMode.PREFILL)
        assert manager.disaggregation_mode == DisaggregationMode.PREFILL
        assert manager._mm_demand_supported is None
        assert manager._drop_decode_mm_features is False


@pytest.mark.parametrize("ended", ["finished", "abort", "inputs", "running"])
def test_preparation_ignores_finished_aborted_and_running_requests(ended):
    scheduler, req = _preparation_scheduler()
    if ended == "finished":
        req._finished = True
    elif ended == "abort":
        req.to_finish = object()
    elif ended == "inputs":
        req.multimodal_inputs = None
    else:
        req.kv.holds_kv = True
    scheduler._prepare_demand_images(req)
    assert req.mm_demand.pending == {}


def test_preparation_covers_bootstrap_and_waiting_queues():
    scheduler, req = _preparation_scheduler()
    scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(queue=[req])
    scheduler.waiting_queue = []
    scheduler._prepare_queued_demand_images()
    assert req.mm_demand.pending == {0: (0, 1, 2)}

    scheduler2, req2 = _preparation_scheduler()
    scheduler2.disagg_prefill_bootstrap_queue = SimpleNamespace(queue=[])
    scheduler2.waiting_queue = [req2]
    scheduler2._prepare_queued_demand_images()
    assert req2.mm_demand.pending == {0: (0, 1, 2)}


def test_batch_capacity_does_not_delay_image_preparation():
    scheduler, req = _preparation_scheduler()
    scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(queue=[])
    scheduler.waiting_queue = [req]
    scheduler.suspended_prefill_queue = []
    scheduler.prefill_delayer = None
    scheduler.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
    scheduler.enable_priority_preemption = False
    scheduler.is_hybrid_swa = False
    scheduler.chunked_reqs = []
    running = SimpleNamespace(batch_is_full=True, is_empty=lambda: False)
    plan = scheduler.get_new_batch_prefill(running)
    assert plan.batch_to_run is None
    assert req.mm_demand.pending == {0: (0, 1, 2)}


@pytest.mark.parametrize("use_pickle_ipc", [False, True])
def test_sock_send_and_dispatch_return_enqueue_future_on_async_zmq_socket(
    manager,
    use_pickle_ipc,
):
    async def main():
        ctx = zmq.asyncio.Context()
        endpoint = f"inproc://test-sock-send-{id(ctx)}-{int(use_pickle_ipc)}"
        receiver = ctx.socket(zmq.PULL)
        sender = ctx.socket(zmq.PUSH)
        try:
            receiver.bind(endpoint)
            sender.connect(endpoint)

            payload = ImagesReadyReq(
                rid="r",
                ticket=3,
                materialization_id=0,
                image_indices=[0],
                error_msg="ok",
                status_code=200,
            )

            sent = False

            def mark_sent():
                nonlocal sent
                sent = True

            with patch(
                "sglang.srt.managers.io_struct._USE_PICKLE_IPC", use_pickle_ipc
            ):
                fut = sock_send(sender, payload)
                assert asyncio.isfuture(fut)
                await await_zmq_send(fut, mark_sent, require_future=True)
                assert sent is True

                received = await async_sock_recv(receiver)
                assert isinstance(received, ImagesReadyReq)
                assert (
                    received.rid,
                    received.ticket,
                    received.materialization_id,
                    received.image_indices,
                    received.error_msg,
                    received.status_code,
                ) == ("r", 3, 0, [0], "ok", 200)

                manager.tokenizer_ipc_name = None
                manager.send_to_scheduler = sender
                dispatched = False

                def mark_dispatched():
                    nonlocal dispatched
                    dispatched = True

                dispatch_fut = manager._dispatch_to_scheduler(payload)
                assert asyncio.isfuture(dispatch_fut)
                await await_zmq_send(
                    dispatch_fut, mark_dispatched, require_future=True
                )
                assert dispatched is True

                received2 = await async_sock_recv(receiver)
                assert isinstance(received2, ImagesReadyReq)
                assert (
                    received2.rid,
                    received2.ticket,
                    received2.materialization_id,
                    received2.image_indices,
                ) == ("r", 3, 0, [0])
        finally:
            sender.close(linger=0)
            receiver.close(linger=0)
            ctx.term()

    asyncio.run(main())


@pytest.mark.parametrize(
    "req_kwargs, expected",
    [
        ({"image_data": ["image.png"]}, True),
        ({"video_data": ["clip.mp4"]}, True),
        ({"image_data": ["image.png"], "video_data": ["clip.mp4"]}, True),
        ({"image_data": ["image.png"], "audio_data": ["clip.wav"]}, False),
    ],
)
def test_decode_metadata_only_eligible_allows_image_and_video(
    manager, req_kwargs, expected
):
    manager._drop_decode_mm_features = True
    manager.mm_processor = SimpleNamespace(process_mm_metadata_only_async=AsyncMock())
    request = GenerateReqInput(text="hi", rid="r", **req_kwargs)

    with envs.SGLANG_MM_SKIP_COMPUTE_HASH.override(False):
        assert manager._decode_mm_metadata_only_eligible(request) is expected


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
