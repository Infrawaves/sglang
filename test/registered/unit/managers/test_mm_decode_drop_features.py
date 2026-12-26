"""PD decode drops multimodal feature tensors before dispatch.

Decode receives prompt KV from prefill and never runs the multimodal encoder,
so with SGLANG_DISAGG_DECODE_DROP_MM_FEATURES the tokenizer ships only item
metadata. These tests pin that the metadata the decode scheduler reads
(hash/pad_value, offsets, model_specific_data) survives, that the wire payload
shrinks to metadata size, and that the switch only applies to decode.
"""

import asyncio
from array import array
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import msgspec
import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers.io_struct import GenerateReqInput  # noqa: E402
from sglang.srt.managers.mm_utils import (  # noqa: E402
    MultiModalityDataPaddingPatternMultimodalTokens,
    drop_mm_features_for_decode,
)
from sglang.srt.managers.req_types import (  # noqa: E402
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.multimodal.modality import Modality  # noqa: E402
from sglang.srt.managers.tokenizer_manager import TokenizerManager  # noqa: E402
from sglang.srt.multimodal.transport.cuda_ipc import (  # noqa: E402
    CudaIpcTensorTransportProxy,
)
from sglang.srt.utils.msgpack_utils import dec_hook, enc_hook, ext_hook  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

IMAGE_TOKEN = 7


def _image_item(offset, *, hash_value=None):
    return MultimodalDataItem(
        modality=Modality.IMAGE,
        hash=hash_value,
        offsets=[offset],
        feature=torch.randint(0, 255, (3, 64, 64), dtype=torch.uint8),
        model_specific_data={"image_grid_thw": torch.tensor([[1, 4, 4]])},
    )


def test_drop_keeps_metadata_and_precomputed_hash():
    item = _image_item((1, 2), hash_value=0xABCD)
    item.set_pad_value()
    pad_value = item.pad_value

    drop_mm_features_for_decode([item])

    assert item.feature is None
    assert item.precomputed_embeddings is None
    assert item.hash == 0xABCD
    assert item.pad_value == pad_value
    assert item.offsets == [(1, 2)]
    assert torch.equal(
        item.model_specific_data["image_grid_thw"], torch.tensor([[1, 4, 4]])
    )


def test_drop_derives_pad_value_from_feature_first():
    item = _image_item((1, 2))
    reference = MultimodalDataItem(
        modality=Modality.IMAGE,
        feature=item.feature.clone(),
        model_specific_data=dict(item.model_specific_data),
    )
    reference.set_pad_value()

    drop_mm_features_for_decode([item])

    assert item.feature is None
    assert item.hash == reference.hash
    assert item.pad_value == reference.pad_value


def test_drop_leaves_transport_proxies_alone():
    proxy = object.__new__(CudaIpcTensorTransportProxy)
    item = MultimodalDataItem(modality=Modality.IMAGE, hash=1, feature=proxy)

    drop_mm_features_for_decode([item])

    assert item.feature is proxy


def test_decode_scheduler_builds_inputs_from_metadata_only():
    items = [
        _image_item((1, 2), hash_value=0x1111),
        _image_item((4, 5), hash_value=0x2222),
    ]
    input_ids = [0, IMAGE_TOKEN, IMAGE_TOKEN, 0, IMAGE_TOKEN, IMAGE_TOKEN]
    full = MultimodalProcessorOutput(
        mm_items=items, input_ids=input_ids, im_token_id=IMAGE_TOKEN
    )
    encoder = msgspec.msgpack.Encoder(enc_hook=enc_hook)
    full_size = len(encoder.encode(full))

    drop_mm_features_for_decode(items)
    wire = encoder.encode(full)
    received = msgspec.msgpack.Decoder(
        MultimodalProcessorOutput, dec_hook=dec_hook, ext_hook=ext_hook
    ).decode(wire)

    assert len(wire) * 10 < full_size
    mm_inputs = MultimodalInputs.from_processor_output(received)
    pads = [item.pad_value for item in items]
    pad_tuples = [item.pad_values for item in items]
    assert [item.pad_value for item in mm_inputs.mm_items] == pads
    assert [item.pad_values for item in mm_inputs.mm_items] == pad_tuples
    assert all(item.feature is None for item in mm_inputs.mm_items)
    padded = MultiModalityDataPaddingPatternMultimodalTokens().pad_input_tokens(
        array("q", received.input_ids), mm_inputs
    )
    assert padded == array(
        "q", [0, pad_tuples[0][0], pad_tuples[0][1], 0, pad_tuples[1][0], pad_tuples[1][1]]
    )


@pytest.mark.parametrize(
    "mode, enabled, expected",
    [
        ("decode", True, True),
        ("decode", False, False),
        ("prefill", True, False),
        ("null", True, False),
    ],
)
def test_switch_applies_to_decode_only(mode, enabled, expected):
    disagg = SimpleNamespace(disaggregation_mode=mode, language_only=False)
    tm = object.__new__(TokenizerManager)
    with (
        envs.SGLANG_DISAGG_DECODE_DROP_MM_FEATURES.override(enabled),
        patch("sglang.srt.managers.tokenizer_manager.get_disagg", return_value=disagg),
    ):
        tm.init_disaggregation(start_pd_bootstrap_service=False)

    assert tm._drop_decode_mm_features is expected


@pytest.mark.parametrize(
    "drop_enabled, skip_hash, has_method, overrides, expected",
    [
        (True, False, True, {}, True),
        (False, False, True, {}, False),
        (True, True, True, {}, False),
        (True, False, False, {}, False),
        (True, False, True, {"image_data": None}, False),
        (True, False, True, {"video_data": ["clip.mp4"]}, True),
        (True, False, True, {"image_data": None, "video_data": ["clip.mp4"]}, True),
        (True, False, True, {"audio_data": ["clip.wav"]}, False),
        (True, False, True, {"input_embeds": [[0.1]]}, False),
    ],
)
def test_decode_metadata_only_eligibility(
    drop_enabled, skip_hash, has_method, overrides, expected
):
    tm = object.__new__(TokenizerManager)
    tm._drop_decode_mm_features = drop_enabled
    tm.mm_processor = (
        SimpleNamespace(process_mm_metadata_only_async=AsyncMock())
        if has_method
        else SimpleNamespace()
    )
    req_kwargs = {"text": "hi", "image_data": ["image.png"], "rid": "r"}
    req_kwargs.update(overrides)
    req = GenerateReqInput(**req_kwargs)

    with envs.SGLANG_MM_SKIP_COMPUTE_HASH.override(skip_hash):
        assert tm._decode_mm_metadata_only_eligible(req) is expected


def test_decode_tokenize_uses_metadata_only_and_falls_back_when_declined():
    for metadata_result, expect_full in [
        (
            MultimodalProcessorOutput(
                input_ids=[1, IMAGE_TOKEN, IMAGE_TOKEN],
                mm_items=[
                    MultimodalDataItem(
                        modality=Modality.IMAGE,
                        hash=0x1234,
                        offsets=[(1, 2)],
                        feature=None,
                        model_specific_data={
                            "image_grid_thw": torch.tensor([[1, 2, 2]])
                        },
                    )
                ],
                im_token_id=IMAGE_TOKEN,
            ),
            False,
        ),
        (None, True),
    ]:
        full_output = MultimodalProcessorOutput(
            input_ids=[1, IMAGE_TOKEN, IMAGE_TOKEN],
            mm_items=[_image_item((1, 2), hash_value=0x5678)],
            im_token_id=IMAGE_TOKEN,
        )
        tm = object.__new__(TokenizerManager)
        tm.disaggregation_mode = DisaggregationMode.DECODE
        tm._drop_decode_mm_features = True
        tm._mm_demand_supported = False
        tm.max_req_input_len = 1024
        tm.context_len = 1024
        tm.num_reserved_tokens = 0
        tm.allow_auto_truncate = False
        tm.validate_total_tokens = False
        tm.clamp_max_new_tokens = False
        tm.is_generation = True
        tm.served_model_name = "kimi-k3"
        tm.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["KimiK3ForConditionalGeneration"]),
            vocab_size=1024,
            joint_head_config=None,
            pointer_head=None,
        )
        tm.tokenizer = SimpleNamespace(encode=Mock(return_value=[1, IMAGE_TOKEN]))
        tm.mm_processor = SimpleNamespace(
            prefer_tokenized_input=True,
            mm_tokens=SimpleNamespace(audio_token=None),
            process_mm_metadata_only_async=AsyncMock(return_value=metadata_result),
            process_mm_data_async=AsyncMock(return_value=full_output),
            finalize_cache_identities=Mock(),
            hash_executor=SimpleNamespace(set_pad_values=AsyncMock()),
        )
        tm.rid_to_state = {
            "r": SimpleNamespace(
                mm_demand=None,
                cache_plan_context=None,
                time_stats=SimpleNamespace(set_tokenize_finish_time=Mock()),
            )
        }
        tm._validate_mm_limits = Mock()
        tm._prepare_cache_media_digests = AsyncMock()
        tm._validate_one_request = Mock()
        tm._prepare_cache_plan = AsyncMock()
        tm._create_tokenized_object = Mock(
            return_value=SimpleNamespace(rid="r", mm_demand_ticket=None)
        )
        tm._register_mm_demand = Mock()

        req = GenerateReqInput(
            input_ids=[1, IMAGE_TOKEN], image_data=["image.png"], rid="r"
        )
        disagg = SimpleNamespace(
            language_only=False,
            language_model_only=False,
            encoder_transfer_backend="zmq_to_scheduler",
        )
        with (
            envs.SGLANG_MM_SKIP_COMPUTE_HASH.override(False),
            envs.SGLANG_MM_PRECOMPUTE_HASH.override(False),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_disagg", return_value=disagg
            ),
        ):
            asyncio.run(tm._tokenize_one_request(req))

        tm.mm_processor.process_mm_metadata_only_async.assert_awaited_once()
        if expect_full:
            tm.mm_processor.process_mm_data_async.assert_awaited_once()
        else:
            tm.mm_processor.process_mm_data_async.assert_not_awaited()
        tm._register_mm_demand.assert_not_called()
        assert tm.rid_to_state["r"].mm_demand is None


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
