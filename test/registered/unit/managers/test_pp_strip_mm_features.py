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
    MultimodalProcessorOutput,
)
from sglang.srt.multimodal.transport.cuda_ipc import (
    CUDA_IPC_FEATURE_COPY_EVENT_KEY,
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
    RETAINED_CUDA_IPC_FEATURE_PROXY_KEY,
    CudaIpcTensorTransportProxy,
)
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

    proc_item = MultimodalDataItem(
        feature=torch.randn(64, 128),
        model_specific_data={"image_grid_thw": torch.tensor([[1, 4, 4]])},
        modality=Modality.IMAGE,
        offsets=[(0, 8)],
    )
    proc_req = _make_tokenized_req(
        "req-proc",
        MultimodalProcessorOutput(mm_items=[proc_item], im_token_id=151655),
    )
    batch_req = BatchTokenizedGenerateReqInput(batch=[req])

    raw_wire_before = pickle.dumps([req, proc_req, batch_req])
    stripped = strip_mm_features_for_pp_next_stage([req, proc_req, batch_req])
    raw_wire_after = pickle.dumps(stripped)

    # Wire payload shrinks dramatically without raw tensors.
    assert len(raw_wire_after) * 10 < len(raw_wire_before)

    # Original PP0 objects must remain intact with identity and pad_value populated.
    assert item.feature is feat
    assert item.precomputed_embeddings is emb
    assert item.identity is not None
    assert item.pad_value is not None
    assert proc_item.feature is not None
    assert proc_item.identity is not None
    assert proc_item.pad_value is not None

    # Stripped PP1 copies have payloads cleared and metadata preserved.
    s_req, s_proc_req, s_batch = pickle.loads(raw_wire_after)
    assert s_req is not req
    s_item = s_req.mm_inputs.mm_items[0]
    assert s_item is not item
    assert s_item.feature is None
    assert s_item.precomputed_embeddings is None
    assert s_item.identity == item.identity
    assert s_item.pad_value == item.pad_value
    assert s_item.hash == item.hash
    assert torch.equal(
        s_item.model_specific_data["image_grid_thw"], torch.tensor([[1, 2, 2]])
    )
    assert s_item.offsets == [(0, 4)]
    assert torch.equal(s_req.mm_inputs.mrope_positions, mrope)
    assert s_req.mm_inputs.im_token_id == 151655

    s_proc_item = s_proc_req.mm_inputs.mm_items[0]
    assert s_proc_item.feature is None
    assert s_proc_item.identity == proc_item.identity
    assert s_proc_item.pad_value == proc_item.pad_value
    assert s_batch.batch[0].mm_inputs.mm_items[0].feature is None


def test_pp_strip_clears_cuda_ipc_proxies_and_model_data_when_identity_ready():
    feature_proxy = object.__new__(CudaIpcTensorTransportProxy)
    retained_proxy = object.__new__(CudaIpcTensorTransportProxy)
    extra_proxy = object.__new__(CudaIpcTensorTransportProxy)
    identity = b"x" * 32
    item = MultimodalDataItem(
        feature=feature_proxy,
        identity=identity,
        hash=0x1234,
        pad_value=0x1234,
        model_specific_data={
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
            RETAINED_CUDA_IPC_FEATURE_PROXY_KEY: retained_proxy,
            CUDA_IPC_FEATURE_COPY_EVENT_KEY: object(),
            DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY: True,
            "extra_proxy": extra_proxy,
        },
        modality=Modality.IMAGE,
        offsets=[(0, 4)],
    )
    req = _make_tokenized_req("req-proxy", MultimodalProcessorOutput(mm_items=[item]))

    stripped = strip_mm_features_for_pp_next_stage([req])
    # PP0 original item and its model_specific_data dict stay untouched.
    assert item.feature is feature_proxy
    assert item.model_specific_data[RETAINED_CUDA_IPC_FEATURE_PROXY_KEY] is retained_proxy
    assert item.model_specific_data["extra_proxy"] is extra_proxy

    # Downstream copy has all CUDA IPC proxies and lifecycle keys stripped.
    s_item = stripped[0].mm_inputs.mm_items[0]
    assert s_item.feature is None
    assert s_item.identity == identity
    assert s_item.pad_value == 0x1234
    assert s_item.model_specific_data is not item.model_specific_data
    assert RETAINED_CUDA_IPC_FEATURE_PROXY_KEY not in s_item.model_specific_data
    assert CUDA_IPC_FEATURE_COPY_EVENT_KEY not in s_item.model_specific_data
    assert DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY not in s_item.model_specific_data
    assert "extra_proxy" not in s_item.model_specific_data
    assert torch.equal(
        s_item.model_specific_data["image_grid_thw"], torch.tensor([[1, 2, 2]])
    )


def test_pp_strip_skips_non_droppable_item_when_identity_missing():
    proxy = object.__new__(CudaIpcTensorTransportProxy)
    # identity is None (even if pad_value were unset or set): must not strip
    # because downstream recomputation with feature=None would diverge from PP0.
    item_no_id = MultimodalDataItem(
        feature=proxy,
        modality=Modality.IMAGE,
        offsets=[(0, 4)],
    )
    item_pad_only = MultimodalDataItem(
        feature=proxy,
        hash=0x1234,
        pad_value=0x1234,
        modality=Modality.IMAGE,
        offsets=[(4, 8)],
    )
    req = _make_tokenized_req(
        "req-proxy-unhashed",
        MultimodalProcessorOutput(mm_items=[item_no_id, item_pad_only]),
    )
    reqs = [req]
    stripped = strip_mm_features_for_pp_next_stage(reqs)
    assert stripped is reqs
    assert item_no_id.feature is proxy
    assert item_pad_only.feature is proxy


def test_pp_strip_leaves_images_ready_req_untouched():
    img_ready_item = MultimodalDataItem(
        feature=torch.randn(16, 32),
        modality=Modality.IMAGE,
        offsets=[(0, 2)],
    )
    img_ready = ImagesReadyReq(
        rid="req-demand",
        ticket=1,
        materialization_id=1,
        image_indices=[0],
        mm_inputs=MultimodalProcessorOutput(mm_items=[img_ready_item]),
    )
    reqs = [img_ready]
    stripped = strip_mm_features_for_pp_next_stage(reqs)
    assert stripped is reqs
    assert img_ready.mm_inputs.mm_items[0].feature is not None


def test_pp_strip_text_only_fast_path_returns_same_list():
    req = _make_tokenized_req("req-text", None)
    reqs = [req]
    assert strip_mm_features_for_pp_next_stage(reqs) is reqs


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__]))
