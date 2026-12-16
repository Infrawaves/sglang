"""Unit tests for stripping raw multimodal payloads before PP forwarding."""

import pickle

import torch

from sglang.srt.managers.io_struct import (
    BatchTokenizedGenerateReqInput,
    ImagesReadyReq,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.mm_utils import strip_mm_features_for_pp_next_stage
from sglang.srt.managers.req_types import (
    Modality,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.multimodal.transport.cuda_ipc import CudaIpcTensorTransportProxy
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_tokenized_req(rid: str, mm_inputs):
    return TokenizedGenerateReqInput(
        rid=rid,
        input_text="",
        input_ids=[1, 2],
        input_embeds=None,
        mm_inputs=mm_inputs,
        token_type_ids=None,
        sampling_params=SamplingParams(),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
    )


def test_pp_strip_keeps_pp0_originals_and_clears_downstream_features():
    feat = torch.randn(64, 128)
    emb = torch.randn(64, 256)
    mrope = torch.zeros(3, 10, dtype=torch.long)
    item = MultimodalDataItem(
        feature=feat,
        precomputed_embeddings=emb,
        model_specific_data={"image_grid_thw": torch.tensor([[1, 2, 2]])},
        modality=Modality.IMAGE,
        offsets=[(0, 4)],
    )
    mm_inputs = MultimodalInputs(
        mm_items=[item],
        im_token_id=151655,
        mrope_positions=mrope,
    )
    req = _make_tokenized_req("req-1", mm_inputs)

    img_ready_item = MultimodalDataItem(
        feature=torch.randn(16, 32),
        modality=Modality.IMAGE,
        offsets=[(0, 2)],
    )
    img_ready = ImagesReadyReq(
        rid="req-2",
        ticket=1,
        materialization_id=1,
        image_indices=[0],
        mm_inputs={"mm_items": [img_ready_item]},
    )
    batch_req = BatchTokenizedGenerateReqInput(batch=[req])

    raw_wire_before = pickle.dumps([req, img_ready, batch_req])
    stripped = strip_mm_features_for_pp_next_stage([req, img_ready, batch_req])
    raw_wire_after = pickle.dumps(stripped)

    # Wire payload shrinks dramatically without raw tensors.
    assert len(raw_wire_after) * 10 < len(raw_wire_before)

    # Original PP0 objects must remain intact with pad_value populated.
    assert item.feature is feat
    assert item.precomputed_embeddings is emb
    assert item.pad_value is not None
    assert img_ready_item.feature is not None

    # Stripped PP1 copies have payloads cleared and metadata preserved.
    s_req, s_img_ready, s_batch = pickle.loads(raw_wire_after)
    assert s_req is not req
    s_item = s_req.mm_inputs.mm_items[0]
    assert s_item is not item
    assert s_item.feature is None
    assert s_item.precomputed_embeddings is None
    assert s_item.pad_value == item.pad_value
    assert s_item.hash == item.hash
    assert torch.equal(
        s_item.model_specific_data["image_grid_thw"], torch.tensor([[1, 2, 2]])
    )
    assert s_item.offsets == [(0, 4)]
    assert torch.equal(s_req.mm_inputs.mrope_positions, mrope)
    assert s_req.mm_inputs.im_token_id == 151655

    assert s_img_ready.mm_inputs["mm_items"][0].feature is None
    assert s_img_ready.mm_inputs["mm_items"][0].pad_value == img_ready_item.pad_value
    assert s_batch.batch[0].mm_inputs.mm_items[0].feature is None


def test_pp_strip_clears_proxy_on_downstream_copy_without_touching_pp0():
    proxy = object.__new__(CudaIpcTensorTransportProxy)
    item = MultimodalDataItem(
        feature=proxy,
        hash=0x1234,
        pad_value=0x1234,
        modality=Modality.IMAGE,
        offsets=[(0, 4)],
    )
    req = _make_tokenized_req("req-proxy", {"mm_items": [item]})

    stripped = strip_mm_features_for_pp_next_stage([req])
    assert item.feature is proxy
    assert item.pad_value == 0x1234
    s_item = stripped[0].mm_inputs["mm_items"][0]
    assert s_item.feature is None
    assert s_item.pad_value == 0x1234


def test_pp_strip_text_only_fast_path_returns_same_list():
    req = _make_tokenized_req("req-text", None)
    reqs = [req]
    assert strip_mm_features_for_pp_next_stage(reqs) is reqs
