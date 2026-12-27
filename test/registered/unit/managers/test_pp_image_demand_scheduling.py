"""Pipeline Parallelism (pp_size > 1) support for two-stage WAIT_FOR_MM demand encoding.

Covers:
1. TokenizerManager gate: EPD demand encoding is allowed with ``pp_size > 1``
   (e.g. B200 PP2 x TP8) while still rejecting DP attention / dp > 1 / non-PD
   prefill; local-ViT demand preprocessing also supports PP with CUDA VMM.
2. PP2 & PP3 lockstep lifecycle:
   - Stage-1 metadata relayed from PP0 -> PP1 -> PP2.
   - ``WAIT_FOR_MM`` / early preparation sends ``MaterializeImagesReq`` only on PP0
     (and under PP, early preparation uses read-only ``peek_prefix_len`` so tree
     LRU / splits never diverge across PP stages).
   - ``ImagesReadyReq`` arrives on PP0 with ``precomputed_embeddings``: PP0
     attaches embeddings onto ``req.multimodal_inputs`` and relays a lightweight
     ``pp_ack_only=True, mm_inputs=None`` ACK to PP1 -> PP2 without pickling
     multimodal tensors across nodes.
   - Prefix-hit skip under PP2 (image 0 inside prefix, image 1 outside): only
     image 1 requested and settled, both stages admit identically.
   - Failure paths under PP2:
     a) Remote encoder error (``ImagesReadyReq.error_msg`` set): both PP0 and
        PP1 mark failed and retire via ``queue_aborted_prefill_transfer``.
     b) PP0 ``_attach_demand_features`` validation failure (hash/offset mismatch
        when ``error_msg`` was initially None): PP0 relays failure ACK so PP1
        also marks failed instead of diverging into READY.
   - Stale ``ImagesReadyReq`` ignored on PP0 is omitted from PP relay so PP1
     never corrupts its demand state.
   - Early-prep mismatch resilience: even if PP1 never opened the pending
     ``materialization_id`` locally, PP0's authoritative ACK settles those
     ``image_indices`` and keeps PP1 in lockstep.
3. Lightweight PP relay of ``TokenizedGenerateReqInput`` /
   ``BatchTokenizedGenerateReqInput``: strips plain ``precomputed_embeddings``
   and ``feature`` tensors on shallow copies for PP>0 while preserving PP0's
   live ``Req.multimodal_inputs`` tensors intact and preserving all metadata
   (``hash``, ``identity``, ``pad_value``, ``offsets``, ``model_specific_data``).
"""

from __future__ import annotations

import pickle
import weakref
from array import array
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel, published_topology

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers.io_struct import (  # noqa: E402
    BatchTokenizedEmbeddingReqInput,
    BatchTokenizedGenerateReqInput,
    ImagesReadyReq,
    MaterializeImagesReq,
    SessionParams,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.mm_utils import (  # noqa: E402
    strip_mm_features_for_pp_relay,
)
from sglang.srt.managers.req_types import (  # noqa: E402
    FINISH_LENGTH,
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.managers.scheduler_components.output_sender import (  # noqa: E402
    SenderWrapper,
)
from sglang.srt.managers.scheduler_components.request_list import (  # noqa: E402
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.tokenizer_manager import TokenizerManager  # noqa: E402
from sglang.srt.mem_cache.base_prefix_cache import (  # noqa: E402
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey  # noqa: E402
from sglang.srt.multimodal.cache.prefix_identity import EMPTY_MEDIA_PREFIX  # noqa: E402
from sglang.srt.multimodal.demand_preprocess import ImageDemandStatus  # noqa: E402
from sglang.srt.multimodal.modality import Modality  # noqa: E402
from sglang.srt.runtime_context import get_disagg  # noqa: E402
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from sglang.srt.session.session_controller import Session  # noqa: E402
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402
from sglang.test.tokenizer_fixtures import make_ipc_proxy  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _DemandEndpoint:
    """Tokenizer capabilities advertised to the PP demand gate."""

    def __init__(self, epd, disagg_mode):
        self.disaggregation_mode = disagg_mode
        self.mm_processor = SimpleNamespace(
            process_mm_metadata_async=Mock(),
            build_precomputed_demand_output=Mock(),
            keep_mm_features_on_device=not epd,
        )
        self.mm_receiver = (
            SimpleNamespace(encode_and_recv_items=Mock()) if epd else None
        )

    def _epd_demand_enabled(self):
        return TokenizerManager._epd_demand_enabled(self)


def _check_gate(
    *,
    epd: bool,
    pp_size: int = 1,
    attn_dp_enabled: bool = False,
    num_dp_ranks: int = 1,
    disagg_mode: DisaggregationMode = DisaggregationMode.PREFILL,
    mm_feature_transport: str = "cpu",
):
    tm = _DemandEndpoint(epd, disagg_mode)
    disagg = SimpleNamespace(
        language_only=epd,
        encoder_transfer_backend="zmq_to_tokenizer" if epd else "auto",
    )
    parallel = SimpleNamespace(
        attn_dp_enabled=attn_dp_enabled,
        num_dp_ranks=num_dp_ranks,
        pp_size=pp_size,
    )
    mm = SimpleNamespace(mm_feature_transport=mm_feature_transport)
    memory = SimpleNamespace(disable_radix_cache=False)
    exec_cfg = SimpleNamespace(
        features=SimpleNamespace(enable_encoder_swa_bounded_replay=False),
        dllm=SimpleNamespace(dllm_algorithm=None),
    )
    serving = SimpleNamespace(tokenizer_worker_num=1)

    with (
        envs.SGLANG_K3_EPD_DEMAND_ENCODE.override(epd),
        envs.SGLANG_K3_IMAGE_DEMAND_PREPROCESS.override(not epd),
        envs.SGLANG_RUST_SERVER.override(False),
        envs.SGLANG_MM_SKIP_COMPUTE_HASH.override(False),
        patch("sglang.srt.managers.tokenizer_manager.get_disagg", return_value=disagg),
        patch("sglang.srt.managers.tokenizer_manager.get_parallel", return_value=parallel),
        patch("sglang.srt.managers.tokenizer_manager.get_mm", return_value=mm),
        patch("sglang.srt.managers.tokenizer_manager.get_memory", return_value=memory),
        patch("sglang.srt.managers.tokenizer_manager.get_exec", return_value=exec_cfg),
        patch("sglang.srt.managers.tokenizer_manager.get_serving", return_value=serving),
    ):
        return TokenizerManager._mm_demand_unsupported_reason(tm)


class _StageReq:
    """Minimal weak-referenceable Req stand-in for multi-stage PP lockstep tests."""

    def __init__(self, rid: str, spans, input_len: int = 40):
        self.rid = rid
        self.mm_demand = None
        self.origin_input_ids = array("q", [1] * input_len)
        self.output_ids = []
        self.full_untruncated_fill_ids = array("q", self.origin_input_ids)
        self.extra_key = None
        self.cache_salt = None
        self._user_cache_salt = None
        self.media_prefix_identity = EMPTY_MEDIA_PREFIX
        self.owner_list = None
        self.disagg_kv_sender = Mock()
        self.pending_bootstrap = False
        self.to_finish = None
        self.finished_reason = None
        self.kv = SimpleNamespace(holds_kv=False)
        self.cache_request_handle = SimpleNamespace(rid=rid)
        self.prefix_len = 0
        self.host_hit_length = 0
        self.return_logprob = False
        self.positional_embed_overrides = None
        self.init_next_round_input = Mock()
        self.multimodal_inputs = MultimodalInputs(
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    offsets=[span],
                    hash=idx + 10,
                    pad_value=1_000_010 + idx,
                    feature=None,
                    precomputed_embeddings=None,
                    model_specific_data={"image_grid_thw": torch.tensor([[1, 2, 2]])},
                )
                for idx, span in enumerate(spans)
            ],
            im_token_id=42,
        )
        self._finished = False

    def is_dllm(self) -> bool:
        return False

    def finished(self) -> bool:
        return self._finished

    def finish_outside_step(self, reason) -> None:
        self.finished_reason = reason
        self._finished = True

    def refresh_fill_ids(self) -> None:
        self.full_untruncated_fill_ids = array("q", self.origin_input_ids)

    def _compute_max_prefix_len(self, input_len: int) -> int:
        return max(input_len - 1, 0)


def _make_stage_scheduler(
    *,
    pp_rank: int,
    pp_size: int,
    peek_prefix: int = 0,
    storage_hint: int = 0,
):
    sched = object.__new__(Scheduler)
    sched._image_demand_reqs = weakref.WeakValueDictionary()
    sched._pp_images_ready_relay = {}
    sched.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
    sched.waiting_queue = IndexedReqList(ListKind.WAITING)
    sched.disagg_prefill_bootstrap_queue = SimpleNamespace(queue=[])
    sched.beam_coordinator = SimpleNamespace(retire_group=Mock())
    sched.queue_aborted_prefill_transfer = Mock(wraps=sched.queue_aborted_prefill_transfer)
    sched.pp_group = SimpleNamespace(
        is_first_rank=(pp_rank == 0),
        is_last_rank=(pp_rank == pp_size - 1),
    )
    # Mirror real SchedulerIpcChannels: only rank 0 (pp_rank=0, tp_rank=0) holds a socket.
    if pp_rank == 0:
        sched.sent_to_tokenizer = []
        sched.ipc_channels = SimpleNamespace(
            send_to_tokenizer=SimpleNamespace(
                send_output=lambda msg, req=None: sched.sent_to_tokenizer.append(
                    (msg, req)
                )
            )
        )
    else:
        sched.sent_to_tokenizer = []
        sched.ipc_channels = SimpleNamespace(send_to_tokenizer=SenderWrapper(None))
    sched.tree_cache = SimpleNamespace(
        get_prefetch_prefix_hint=lambda handle: storage_hint,
        peek_prefix_len=Mock(return_value=peek_prefix),
        window_reprefill_tail_tokens=lambda req: 0,
        is_eagle=False,
    )
    return sched


def _stage_topology(pp_rank: int, pp_size: int):
    return published_topology(
        role="scheduler",
        ranks={"world_rank": pp_rank},
        tp_size=1,
        pp_size=pp_size,
    )


def _make_images_ready(
    req: _StageReq,
    *,
    materialization_id: int,
    indices: list[int],
    error_msg: str | None = None,
    status_code: int | None = None,
    corrupt_offset_at: int | None = None,
):
    mm_inputs = None
    if error_msg is None:
        items = []
        for idx in indices:
            target = req.multimodal_inputs.mm_items[idx]
            offsets = (
                [(99, 100)]
                if corrupt_offset_at is not None and idx == corrupt_offset_at
                else list(target.offsets)
            )
            items.append(
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    offsets=offsets,
                    hash=target.hash,
                    pad_value=target.pad_value,
                    feature=None,
                    precomputed_embeddings=torch.full((4, 8), float(idx + 1)),
                    model_specific_data={"image_grid_thw": torch.tensor([[1, 2, 2]])},
                )
            )
        mm_inputs = MultimodalProcessorOutput(mm_items=items, im_token_id=42)
    return ImagesReadyReq(
        rid=req.rid,
        ticket=req.mm_demand.ticket,
        materialization_id=materialization_id,
        image_indices=list(indices),
        mm_inputs=mm_inputs,
        error_msg=error_msg,
        status_code=status_code,
    )


def _relay_through_pp(stages: list[Scheduler], pp0_recv_reqs: list, pp_size: int):
    """Run handle_images_ready + _pp_prepare_recv_reqs_for_relay + pickle roundtrip across PP0..PPn-1."""
    current = pp0_recv_reqs
    relayed_per_hop: list[list] = []
    for pp_rank, sched in enumerate(stages):
        with _stage_topology(pp_rank, pp_size):
            sched._pp_images_ready_relay.clear()
            for msg in current:
                if isinstance(msg, ImagesReadyReq):
                    sched.handle_images_ready(msg)
            if pp_rank < pp_size - 1:
                prepared = sched._pp_prepare_recv_reqs_for_relay(current)
                # Exercise real pickle roundtrip matching point_to_point_pyobj.
                wire_bytes = pickle.dumps(prepared)
                relayed = pickle.loads(wire_bytes)
                relayed_per_hop.append(relayed)
                current = relayed
    return relayed_per_hop


# ---------------------------------------------------------------------------
# 1. Gate tests (_mm_demand_unsupported_reason)
# ---------------------------------------------------------------------------


def test_mm_demand_gate_allows_epd_and_local_vit_with_pp():
    # EPD with PP2 (B200 PP2 x TP8, cpu transport) is ALLOWED.
    assert (
        _check_gate(epd=True, pp_size=2, mm_feature_transport="cpu") is None
    )
    assert (
        _check_gate(epd=True, pp_size=4, mm_feature_transport="cpu") is None
    )

    # Local-ViT demand preprocessing supports PP when CUDA VMM consumers are
    # confined to PP0, whose ranks are hosted with the tokenizer.
    assert _check_gate(epd=False, pp_size=2, mm_feature_transport="cuda_vmm") is None
    assert (
        _check_gate(epd=False, pp_size=1, mm_feature_transport="cuda_vmm") is None
    )

    # EPD still rejects DP attention, dp > 1, and non-PD modes.
    assert _check_gate(epd=True, pp_size=2, attn_dp_enabled=True) is not None
    assert _check_gate(epd=True, pp_size=2, num_dp_ranks=2) is not None
    assert (
        _check_gate(
            epd=True,
            pp_size=2,
            disagg_mode=DisaggregationMode.NULL,
        )
        is not None
    )
    assert (
        _check_gate(
            epd=True,
            pp_size=2,
            disagg_mode=DisaggregationMode.DECODE,
        )
        is not None
    )


# ---------------------------------------------------------------------------
# 2. PP2 & PP3 lockstep happy path + prefix-hit skip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pp_size", [2, 3])
def test_pp_lockstep_happy_path_and_lightweight_ack_relay(pp_size: int):
    spans = [(2, 5), (10, 13), (20, 23)]
    stages = [_make_stage_scheduler(pp_rank=r, pp_size=pp_size) for r in range(pp_size)]
    reqs = [_StageReq("rid-pp-ok", spans) for _ in range(pp_size)]
    for sched, req in zip(stages, reqs):
        sched._register_image_demand(req, ticket=7)

    # Admission attempt at prefix_len=8 (image 0 cached in prefix; images 1, 2 missing).
    for r, (sched, req) in enumerate(zip(stages, reqs)):
        with _stage_topology(r, pp_size):
            assert req.mm_demand.blocks(8)
            failures = []
            sched._await_demand_images(req, failures)
            assert failures == []

    # Only PP0 emits MaterializeImagesReq to tokenizer (PP1/PP2 have no socket).
    assert len(stages[0].sent_to_tokenizer) == 1
    mat_req, owner = stages[0].sent_to_tokenizer[0]
    assert isinstance(mat_req, MaterializeImagesReq)
    assert (mat_req.rid, mat_req.ticket, mat_req.materialization_id) == (
        "rid-pp-ok",
        7,
        0,
    )
    assert mat_req.image_indices == [1, 2]
    assert owner is reqs[0]
    for r in range(1, pp_size):
        assert stages[r].sent_to_tokenizer == []

    # Tokenizer replies to PP0 with precomputed embeddings for [1, 2].
    reply = _make_images_ready(reqs[0], materialization_id=0, indices=[1, 2])
    relayed_hops = _relay_through_pp(stages, [reply], pp_size)

    # Every hop carries a lightweight pp_ack_only ImagesReadyReq with mm_inputs=None.
    assert len(relayed_hops) == pp_size - 1
    for hop in relayed_hops:
        assert len(hop) == 1
        ack = hop[0]
        assert isinstance(ack, ImagesReadyReq)
        assert ack.pp_ack_only is True
        assert ack.mm_inputs is None
        assert ack.error_msg is None
        assert (ack.rid, ack.ticket, ack.materialization_id, ack.image_indices) == (
            "rid-pp-ok",
            7,
            0,
            [1, 2],
        )

    # PP0 retains intact precomputed_embeddings on req.multimodal_inputs; PP>0 never needed them.
    assert reqs[0].multimodal_inputs.mm_items[0].precomputed_embeddings is None
    assert torch.equal(
        reqs[0].multimodal_inputs.mm_items[1].precomputed_embeddings,
        torch.full((4, 8), 2.0),
    )
    assert torch.equal(
        reqs[0].multimodal_inputs.mm_items[2].precomputed_embeddings,
        torch.full((4, 8), 3.0),
    )
    for r in range(1, pp_size):
        assert all(
            item.precomputed_embeddings is None
            for item in reqs[r].multimodal_inputs.mm_items
        )

    # All PP stages agree that admission at prefix_len=8 is now unblocked (and status identical).
    expected_status = [
        ImageDemandStatus.NOT_REQUESTED,
        ImageDemandStatus.READY,
        ImageDemandStatus.READY,
    ]
    for req in reqs:
        assert req.mm_demand.status == expected_status
        assert req.mm_demand.pending == {}
        assert not req.mm_demand.blocks(8)


# ---------------------------------------------------------------------------
# 3. Early preparation under PP: read-only peek + no LRU/match_prefix mutation
# ---------------------------------------------------------------------------


def test_pp_early_preparation_uses_readonly_peek_and_never_mutates_tree_lru():
    spans = [(2, 5), (10, 13), (20, 23)]
    # PP0 sees peeked=8, storage_hint=14 (covers images 0 and 1); PP1 has storage_hint=0.
    s0 = _make_stage_scheduler(pp_rank=0, pp_size=2, peek_prefix=8, storage_hint=14)
    s1 = _make_stage_scheduler(pp_rank=1, pp_size=2, peek_prefix=8, storage_hint=0)
    r0 = _StageReq("rid-early", spans)
    r1 = _StageReq("rid-early", spans)
    s0._register_image_demand(r0, ticket=11)
    s1._register_image_demand(r1, ticket=11)

    with _stage_topology(0, 2):
        s0._prepare_demand_images(r0)
    with _stage_topology(1, 2):
        s1._prepare_demand_images(r1)

    # Neither rank calls mutating init_next_round_input (tree_cache.match_prefix / LRU).
    r0.init_next_round_input.assert_not_called()
    r1.init_next_round_input.assert_not_called()
    s0.tree_cache.peek_prefix_len.assert_called_once()
    # PP1 returns early before even peeking or opening pending rounds.
    s1.tree_cache.peek_prefix_len.assert_not_called()
    assert r0.mm_demand.pending == {0: (2,)}
    assert r1.mm_demand.pending == {}

    # Now PP0's reply for image 2 arrives and relays to PP1 even though PP1 never opened pending[0].
    reply = _make_images_ready(r0, materialization_id=0, indices=[2])
    _relay_through_pp([s0, s1], [reply], pp_size=2)

    assert r0.mm_demand.status == r1.mm_demand.status == [
        ImageDemandStatus.NOT_REQUESTED,
        ImageDemandStatus.NOT_REQUESTED,
        ImageDemandStatus.READY,
    ]
    assert r0.mm_demand.pending == r1.mm_demand.pending == {}
    assert r1.mm_demand.next_materialization_id == 1
    assert not r0.mm_demand.blocks(14)
    assert not r1.mm_demand.blocks(14)


# ---------------------------------------------------------------------------
# 4. Failure paths under PP2: remote E error AND PP0 attach validation error
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("failure_kind", ["remote_error", "pp0_attach_mismatch"])
def test_pp2_failure_paths_retire_both_stages_identically(failure_kind: str):
    spans = [(2, 5), (10, 13)]
    stages = [_make_stage_scheduler(pp_rank=r, pp_size=2) for r in range(2)]
    reqs = [_StageReq(f"rid-fail-{failure_kind}", spans) for _ in range(2)]
    for sched, req in zip(stages, reqs):
        sched._register_image_demand(req, ticket=5)
        move([req], sched.waiting_queue)
        with _stage_topology(0 if sched is stages[0] else 1, 2):
            assert req.mm_demand.blocks(0)
            failures = []
            sched._await_demand_images(req, failures)
            assert failures == []

    if failure_kind == "remote_error":
        reply = _make_images_ready(
            reqs[0],
            materialization_id=0,
            indices=[0, 1],
            error_msg="Encoder HTTP 400: corrupt image",
            status_code=int(HTTPStatus.BAD_REQUEST),
        )
        expected_status_code = int(HTTPStatus.BAD_REQUEST)
        expected_substr = "corrupt image"
    else:
        # error_msg is None initially, but PP0's _attach_demand_features detects offset mismatch!
        reply = _make_images_ready(
            reqs[0],
            materialization_id=0,
            indices=[0, 1],
            corrupt_offset_at=1,
        )
        expected_status_code = int(HTTPStatus.INTERNAL_SERVER_ERROR)
        expected_substr = "does not match its metadata item"

    relayed_hops = _relay_through_pp(stages, [reply], pp_size=2)
    ack = relayed_hops[0][0]
    assert ack.pp_ack_only is True
    assert ack.mm_inputs is None
    assert ack.error_msg is not None and expected_substr in ack.error_msg
    assert ack.status_code == expected_status_code

    # Both PP0 and PP1 detect failure and retire via queue_aborted_prefill_transfer identically.
    for r, (sched, req) in enumerate(zip(stages, reqs)):
        assert req.mm_demand.status == [ImageDemandStatus.FAILED, ImageDemandStatus.FAILED]
        assert req.mm_demand.status_code == expected_status_code
        assert expected_substr in req.mm_demand.error_msg
        with (
            _stage_topology(r, 2),
            get_disagg().override(disaggregation_mode="prefill"),
        ):
            assert req.mm_demand.blocks(0)
            failures = []
            sched._await_demand_images(req, failures)
            assert failures == [req]
            sched._abort_demand_image_failures(failures)
        sched.queue_aborted_prefill_transfer.assert_called_once_with(req)
        assert len(sched.waiting_queue) == 0
        assert list(sched.disagg_prefill_transfer_queue) == [req]
        assert req.finished_reason.status_code == expected_status_code


# ---------------------------------------------------------------------------
# 5. Stale ImagesReadyReq omitted from PP relay
# ---------------------------------------------------------------------------


def test_pp2_stale_images_ready_is_omitted_from_relay():
    spans = [(2, 5)]
    stages = [_make_stage_scheduler(pp_rank=r, pp_size=2) for r in range(2)]
    reqs = [_StageReq("rid-stale", spans) for _ in range(2)]
    for sched, req in zip(stages, reqs):
        sched._register_image_demand(req, ticket=9)
        with _stage_topology(0 if sched is stages[0] else 1, 2):
            req.mm_demand.blocks(0)
            sched._await_demand_images(req, [])

    # Stale reply with wrong ticket arrives on PP0 alongside an unrelated control message.
    stale_reply = _make_images_ready(reqs[0], materialization_id=0, indices=[0])
    stale_reply.ticket = 999
    sent_item = stale_reply.mm_inputs.mm_items[0]
    other_msg = SimpleNamespace(kind="other")

    relayed_hops = _relay_through_pp(stages, [stale_reply, other_msg], pp_size=2)
    # Stale ImagesReadyReq was omitted; unrelated message still relayed.
    assert len(relayed_hops[0]) == 1
    assert relayed_hops[0][0].kind == "other"
    # PP0 released the stale tensor; neither PP0 nor PP1 modified demand status.
    assert sent_item.precomputed_embeddings is None
    for req in reqs:
        assert req.mm_demand.status == [ImageDemandStatus.REQUESTED]
        assert req.mm_demand.pending == {0: (0,)}


# ---------------------------------------------------------------------------
# 6. TokenizedGenerateReqInput & BatchTokenizedGenerateReqInput PP tensor stripping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("embedding", [False, True])
def test_pp_relay_preserves_vmm_failure_per_request(batched, embedding):
    def make_request(rid, mm_inputs):
        fields = dict(
            rid=rid,
            input_text="hi",
            input_ids=array("q", [1]),
            token_type_ids=None,
            sampling_params=SamplingParams(),
            mm_inputs=mm_inputs,
        )
        if embedding:
            return TokenizedEmbeddingReqInput(**fields)
        return TokenizedGenerateReqInput(
            **fields,
            input_embeds=None,
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
        )

    req = make_request("failed", MultimodalInputs(mm_items=[]))
    if batched:
        batch_type = (
            BatchTokenizedEmbeddingReqInput
            if embedding
            else BatchTokenizedGenerateReqInput
        )
        req = batch_type(batch=[make_request("text", None), req])

    pp0, pp1 = [_make_stage_scheduler(pp_rank=i, pp_size=2) for i in range(2)]
    pp0._gather_vmm_materialization_errors = lambda error: [error, "copy failed"]
    errors = pp0._materialize_cuda_vmm_inputs(req)
    assert "rank 1: copy failed" in errors[-1]
    if batched:
        assert errors[0] is None
    [[forwarded]] = _relay_through_pp([pp0, pp1], [req], 2)
    assert pp1._materialize_cuda_vmm_inputs(forwarded) == errors


@pytest.mark.parametrize("materialized", [False, True])
def test_pp_session_image_append_preserves_text_prefix_hit(materialized):
    def tokenized_turn(rid, ids, *, previous_rid=None, mm_inputs=None):
        return TokenizedGenerateReqInput(
            rid=rid,
            input_text=None,
            input_ids=array("q", ids),
            input_embeds=None,
            mm_inputs=mm_inputs,
            token_type_ids=None,
            sampling_params=SamplingParams(),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            session_params=SessionParams(id="session", rid=previous_rid),
            cache_salt="tenant",
        )

    sessions = [Session(1024, session_id="session") for _ in range(2)]
    caches = [RadixCache.create_simulated() for _ in sessions]
    for session, cache in zip(sessions, caches):
        text = session.create_req(tokenized_turn("text", [1] * 16), None, 128)
        text.finish_outside_step(FINISH_LENGTH(0))
        session.finish_req(text)
        cache.insert(
            InsertParams(key=RadixKey(text.origin_input_ids, cache_salt=text.cache_salt))
        )

    feature = torch.ones(8)
    item = MultimodalDataItem(modality=Modality.IMAGE, offsets=[(0, 7)], feature=feature)
    item.set_pad_value()
    padded_ids = item.padding_sequence(8)
    raw = MultimodalProcessorOutput(
        mm_items=[item], input_ids=[42] * 8, padded_input_ids=padded_ids
    )
    wire = tokenized_turn("image", [42] * 8, previous_rid="text", mm_inputs=raw)
    if materialized:
        # CUDA VMM has already reconstructed its features before request dispatch.
        wire.mm_inputs = MultimodalInputs.from_processor_output(raw)

    stages = [_make_stage_scheduler(pp_rank=i, pp_size=2) for i in range(2)]
    local_requests = []
    with (
        envs.SGLANG_FORCE_MM_KV_NAMESPACE.override(False),
        envs.SGLANG_MM_DISABLE_REQUEST_CACHE_NAMESPACE.override(False),
    ):
        for rank, (session, stage) in enumerate(zip(sessions, stages)):
            stage.session_controller = {"session": session}
            stage.enable_session_radix_cache = False
            stage.model_config = SimpleNamespace(
                hf_eos_token_id=None,
                token_id_vocab_size=128,
                requires_mm_token_modalities=False,
            )
            stage.metrics_reporter = SimpleNamespace(enable_metrics=False)
            stage.kv_events_publisher = SimpleNamespace(
                enable_kv_cache_events=False, storage_publishes_kv_events=False
            )
            stage.tokenizer = stage.dllm_config = stage.uocr_runtime = None
            stage.spec_algorithm = SpeculativeAlgorithm.NONE
            stage.tree_cache = caches[rank]
            stage._mm_processor = stage._embedding_preserve_last_token_id = None
            stage.enable_unified_cache_external_linker = False
            stage.mm_prefix_page_size = 0
            stage.max_req_input_len = 1024
            stage.init_req_max_new_tokens = Mock()
            stage._finish_generate_request = local_requests.append
            with _stage_topology(rank, 2):
                stage.handle_generate_request(wire)
            local = local_requests[rank]
            assert local.to_finish is None
            assert list(local.origin_input_ids[16:]) == list(padded_ids)
            if rank == 0:
                assert local.multimodal_inputs.mm_items[0].feature is feature
                with _stage_topology(rank, 2):
                    [wire] = pickle.loads(
                        pickle.dumps(stage._pp_prepare_recv_reqs_for_relay([wire]))
                    )
                assert wire.mm_inputs.mm_items[0].offsets == [(0, 7)]

    for local, cache in zip(local_requests, caches):
        assert local.multimodal_inputs.mm_items[0].offsets == [(16, 23)]
        assert local.cache_salt == "tenant"
        key = RadixKey(local.origin_input_ids, cache_salt=local.cache_salt)
        assert cache.match_prefix(MatchPrefixParams(key=key)).device_prefix_len == 16


def test_pp_relay_strips_tokenized_mm_tensors_without_mutating_pp0():
    emb0 = torch.randn(64, 16)
    feat1 = torch.randn(3, 32, 32)
    item0 = MultimodalDataItem(
        modality=Modality.IMAGE,
        offsets=[(1, 64)],
        feature=None,
        precomputed_embeddings=emb0,
        model_specific_data={"image_grid_thw": torch.tensor([[1, 16, 8]])},
    )
    item0.set_pad_value()
    item1 = MultimodalDataItem(
        modality=Modality.IMAGE,
        offsets=[(70, 79)],
        feature=feat1,
        precomputed_embeddings=None,
        model_specific_data={"image_grid_thw": torch.tensor([[1, 4, 5]])},
    )
    item1.set_pad_value()
    orig_mm = MultimodalProcessorOutput(
        mm_items=[item0, item1],
        input_ids=[1, 42, 2],
        im_token_id=42,
    )
    tok_req = TokenizedGenerateReqInput(
        rid="rid-sync",
        input_text="hi",
        input_ids=array("q", [1, 42, 2]),
        input_embeds=None,
        mm_inputs=orig_mm,
        token_type_ids=None,
        sampling_params=SamplingParams(),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
    )
    batch_req = BatchTokenizedGenerateReqInput(batch=[tok_req])

    s0 = _make_stage_scheduler(pp_rank=0, pp_size=2)
    with _stage_topology(0, 2):
        relayed = s0._pp_prepare_recv_reqs_for_relay([tok_req, batch_req])

    relayed_tok, relayed_batch = relayed
    # PP0's original request and its live items are completely untouched.
    assert tok_req.mm_inputs is orig_mm
    assert item0.precomputed_embeddings is emb0
    assert item1.feature is feat1

    # Relayed single and batched copies have tensors stripped and metadata intact.
    for copy_req in (relayed_tok, relayed_batch.batch[0]):
        assert copy_req is not tok_req
        r_items = copy_req.mm_inputs.mm_items
        assert len(r_items) == 2
        assert r_items[0].precomputed_embeddings is None
        assert r_items[0].feature is None
        assert r_items[0].hash == item0.hash
        assert r_items[0].identity == item0.identity
        assert r_items[0].pad_value == item0.pad_value
        assert r_items[0].offsets == [(1, 64)]
        assert torch.equal(
            r_items[0].model_specific_data["image_grid_thw"],
            torch.tensor([[1, 16, 8]]),
        )
        assert r_items[1].feature is None
        assert r_items[1].precomputed_embeddings is None
        assert r_items[1].hash == item1.hash
        assert r_items[1].pad_value == item1.pad_value

    # Pickled size of the relayed request shrinks dramatically compared to full tensors.
    assert len(pickle.dumps(relayed_tok)) * 4 < len(pickle.dumps(tok_req))

    # Transport proxies are left untouched (not plain CPU/GPU tensors).
    proxy = make_ipc_proxy()
    proxy_item = MultimodalDataItem(modality=Modality.IMAGE, hash=1, feature=proxy)
    proxy_mm = MultimodalProcessorOutput(mm_items=[proxy_item])
    assert strip_mm_features_for_pp_relay(proxy_mm) is proxy_mm


def test_pp_early_prep_shrink_and_partial_overlap_pending_ack_resilience():
    """Verify multi-round PP lockstep when PP0 prepared image 2 early (round 0),
    PP1 opened [1, 2] at admission, and PP0's ACK for round 0 arrives on PP1
    followed by round 1 for image 1."""
    spans = [(2, 5), (10, 13), (20, 23)]
    s0 = _make_stage_scheduler(pp_rank=0, pp_size=2, peek_prefix=14, storage_hint=14)
    s1 = _make_stage_scheduler(pp_rank=1, pp_size=2, peek_prefix=14, storage_hint=0)
    r0 = _StageReq("rid-overlap", spans)
    r1 = _StageReq("rid-overlap", spans)
    s0._register_image_demand(r0, ticket=13)
    s1._register_image_demand(r1, ticket=13)

    # PP0 early-prepares image 2 only; PP1 skips early prep.
    with _stage_topology(0, 2):
        s0._prepare_demand_images(r0)
    with _stage_topology(1, 2):
        s1._prepare_demand_images(r1)
    assert r0.mm_demand.pending == {0: (2,)}
    assert r1.mm_demand.pending == {}

    # Before round 0 finishes, both PP0 and PP1 attempt admission at prefix_len=8
    # (e.g. L3 prefetch missed). PP0 requests only [1] (round 1); PP1 opens [1, 2] locally.
    for rank, (sched, req) in enumerate(((s0, r0), (s1, r1))):
        with _stage_topology(rank, 2):
            assert req.mm_demand.blocks(8)
            sched._await_demand_images(req, [])
    assert r0.mm_demand.pending == {0: (2,), 1: (1,)}
    assert r1.mm_demand.pending == {0: (1, 2)}

    # Round 0 ([2]) finishes on PP0 and relays ACK -> PP1 settles index 2 cleanly.
    reply0 = _make_images_ready(r0, materialization_id=0, indices=[2])
    _relay_through_pp([s0, s1], [reply0], pp_size=2)
    assert r0.mm_demand.status == r1.mm_demand.status == [
        ImageDemandStatus.NOT_REQUESTED,
        ImageDemandStatus.REQUESTED,
        ImageDemandStatus.READY,
    ]
    assert r0.mm_demand.blocks(8) and r1.mm_demand.blocks(8)

    # Round 1 ([1]) finishes on PP0 and relays ACK -> both stages now unblocked at prefix_len=8.
    reply1 = _make_images_ready(r0, materialization_id=1, indices=[1])
    _relay_through_pp([s0, s1], [reply1], pp_size=2)
    assert r0.mm_demand.status == r1.mm_demand.status == [
        ImageDemandStatus.NOT_REQUESTED,
        ImageDemandStatus.READY,
        ImageDemandStatus.READY,
    ]
    assert r0.mm_demand.pending == r1.mm_demand.pending == {}
    assert not r0.mm_demand.blocks(8)
    assert not r1.mm_demand.blocks(8)


def test_pp_relay_works_when_called_from_event_loop_pp_disagg_prefill_order():
    """Verify event_loop_pp_disagg_prefill calls _pp_prepare_recv_reqs_for_relay
    when forwarding recv_reqs from PP0 to PP1."""
    spans = [(2, 5)]
    s0 = _make_stage_scheduler(pp_rank=0, pp_size=2)
    r0 = _StageReq("rid-loop", spans)
    s0._register_image_demand(r0, ticket=21)
    with _stage_topology(0, 2):
        assert r0.mm_demand.blocks(0)
        s0._await_demand_images(r0, [])
    reply = _make_images_ready(r0, materialization_id=0, indices=[0])

    # Run process_input_requests (clearing & recording relay outcome) then relay helper.
    s0.scheduler_stage_metrics = None
    s0.session_controller = SimpleNamespace(maybe_reap=Mock())
    s0.flush_wrapper = SimpleNamespace(check_pending=Mock())
    s0.external_corpus_manager = None
    s0.enable_unified_cache_external_linker = False
    s0.kv_release_gate = None
    s0.checkpoint_manager = SimpleNamespace(check_pending=Mock())
    s0._request_dispatcher = lambda req: s0.handle_images_ready(req)
    with (
        _stage_topology(0, 2),
        patch(
            "sglang.srt.managers.scheduler.get_mm",
            return_value=SimpleNamespace(mm_feature_transport="cpu"),
        ),
        patch(
            "sglang.srt.managers.scheduler.get_disagg",
            return_value=SimpleNamespace(enable_pd_role_switch=False),
        ),
    ):
        s0.process_input_requests([reply])
        relayed = s0._pp_prepare_recv_reqs_for_relay([reply])

    assert len(relayed) == 1
    assert relayed[0].pp_ack_only is True
    assert relayed[0].mm_inputs is None
    assert relayed[0].error_msg is None
    assert torch.equal(
        r0.multimodal_inputs.mm_items[0].precomputed_embeddings,
        torch.full((4, 8), 1.0),
    )


def test_pp_buffer_mode_prefetch_ticket_gates_early_demand_hint():
    """In PP buffer-only HiCache mode, get_prefetch_prefix_hint returns None
    while a PPPrefetchDecision.TICKETED ticket is in flight, then reports
    storage_start + completed_tokens once ready (or 0 on miss)."""
    import threading

    from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        HybridCacheController,
        PPPrefetchDecision,
        PPPrefetchState,
        PrefetchOperation,
    )
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    class TicketStore:
        def __init__(self):
            self.pp_prefetch_state_lock = threading.Lock()
            self.pp_prefetch_decisions = {}
            self.pp_prefetch_states = {}

        def get_pp_prefetch_prefix_hint(self, rid):
            return HybridCacheController.get_pp_prefetch_prefix_hint(self, rid)

    controller = TicketStore()
    cache = SimpleNamespace(
        cache_controller=controller, ongoing_prefetch={}, buffer_pipeline=None
    )

    handle = CacheRequestHandle("rid-pp-ticket", 0)
    op = PrefetchOperation(handle, list(range(32)))
    op.storage_start = 8
    op.completed_tokens = 16
    op.host_indices = torch.arange(16, dtype=torch.int64)
    state = PPPrefetchState(ticket=SimpleNamespace(), operation=op)

    controller.pp_prefetch_decisions[handle.rid] = PPPrefetchDecision.TICKETED
    controller.pp_prefetch_states[handle.rid] = state

    # In-flight ticket: hint must be None so PP0 waits instead of sending all images.
    assert UnifiedRadixCache.get_prefetch_prefix_hint(cache, handle) is None

    # Ticket completes with 16 tokens starting at 8 -> prefix end is 24.
    state.ready_event.set()
    assert UnifiedRadixCache.get_prefetch_prefix_hint(cache, handle) == 24

    # Ticket completed as an L3 miss (completed_tokens == 0) -> hint is 0.
    op.completed_tokens = 0
    assert UnifiedRadixCache.get_prefetch_prefix_hint(cache, handle) == 0

    # Non-ticketed / skipped request falls through to 0.
    controller.pp_prefetch_decisions[handle.rid] = PPPrefetchDecision.SKIPPED
    assert UnifiedRadixCache.get_prefetch_prefix_hint(cache, handle) == 0


def test_pp0_tp_ranks_sync_staggered_storage_hint_via_broadcast():
    """#02: PP0 TP ranks stay in lockstep when TP0 sees prefetch completion early."""
    spans = [(9, 12)]
    s_tp0 = _make_stage_scheduler(pp_rank=0, pp_size=2, peek_prefix=0, storage_hint=8)
    s_tp1 = _make_stage_scheduler(pp_rank=0, pp_size=2, peek_prefix=0, storage_hint=None)
    r0 = _StageReq("rid-tp-sync", spans)
    r1 = _StageReq("rid-tp-sync", spans)
    s_tp0._register_image_demand(r0, ticket=17)
    s_tp1._register_image_demand(r1, ticket=17)

    with _stage_topology(0, 2):
        # Capture leader's calls: 1st for storage_hint, 2nd for pp0 prefix_len.
        captured_calls: list[list[object]] = []

        def _leader_bcast(data):
            captured_calls.append(list(data))
            return list(data)

        with (
            patch.object(
                s_tp0, "_attn_cp_tp_broadcast_state", return_value=(True, True)
            ),
            patch(
                "sglang.srt.managers.scheduler.attn_cp_tp_broadcast_pyobj",
                side_effect=_leader_bcast,
            ),
        ):
            s_tp0._prepare_demand_images(r0)

        iter_calls = iter(captured_calls)
        with (
            patch.object(
                s_tp1, "_attn_cp_tp_broadcast_state", return_value=(True, False)
            ),
            patch(
                "sglang.srt.managers.scheduler.attn_cp_tp_broadcast_pyobj",
                side_effect=lambda _d: next(iter_calls),
            ),
        ):
            s_tp1._prepare_demand_images(r1)

    assert r0.mm_demand.pending == {0: (0,)}
    assert r1.mm_demand.pending == {0: (0,)}
    assert r0.mm_demand.status == r1.mm_demand.status == [ImageDemandStatus.REQUESTED]
    assert r0.mm_demand.next_materialization_id == r1.mm_demand.next_materialization_id == 1


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
