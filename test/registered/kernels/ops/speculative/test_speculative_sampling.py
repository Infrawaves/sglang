import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.speculative import dflash_utils
from sglang.srt.speculative.dflash_utils import build_speculative_verify_target_probs
from sglang.srt.speculative.eagle_utils import _apply_joint_top_k_top_p
from sglang.test.ci.ci_register import register_cuda_ci

if torch.version.cuda is not None:
    from flashinfer.sampling import top_k_renorm_probs, top_p_renorm_probs

    from sglang.kernels.ops.speculative.sampling import (
        tree_speculative_sampling_target_only,
    )
    from sglang.srt.speculative.uno_utils import _build_sparse_target_support_tensors
else:
    from sgl_kernel import tree_speculative_sampling_target_only

    from sglang.kernels.ops.sampling.renorm_triton import (
        top_k_renorm_probs_triton as top_k_renorm_probs,
    )
    from sglang.kernels.ops.sampling.renorm_triton import (
        top_p_renorm_probs_triton as top_p_renorm_probs,
    )

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")

test_cases = [
    (
        1,
        1,
        [3, -1, -1, 4, 5, 18, 11, -1, -1, -1, 12, 18],
        [[0, 3, 4, 5], [6, 10, 11, -1]],
        [3, 2],
    ),
    (
        0,  # threshold_single
        0,  # threshold_acc
        [3, -1, -1, 4, 5, 18, 11, -1, -1, -1, 12, 18],
        [[0, 3, 4, 5], [6, 10, 11, -1]],
        [3, 2],
    ),
]


@pytest.mark.parametrize(
    "threshold_single, threshold_acc, expected_predicts, expected_accept_index, expected_accept_token_num",
    test_cases,
)
def test_tree_speculative_sampling_target_only(
    threshold_single,
    threshold_acc,
    expected_predicts,
    expected_accept_index,
    expected_accept_token_num,
):
    """
    Tests the tree_speculative_sampling_target_only function using Pytest parameterization.
    """
    device = "cuda"

    candidates = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5],
            [7, 8, 9, 10, 11, 12],
        ],
        dtype=torch.int64,
        device=device,
    )
    retrive_index = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5],
            [6, 7, 8, 9, 10, 11],
        ],
        dtype=torch.int64,
        device=device,
    )
    retrive_next_token = torch.tensor(
        [
            [1, 2, -1, 4, 5, -1],
            [4, 2, 3, -1, 5, -1],
        ],
        dtype=torch.int64,
        device=device,
    )
    retrive_next_sibling = torch.tensor(
        [
            [-1, 3, -1, -1, -1, -1],
            [-1, -1, -1, -1, 1, -1],
        ],
        dtype=torch.int64,
        device=device,
    )

    target_logits = torch.full((2, 6, 20), 1, dtype=torch.float32, device=device)
    target_logits[0, 0, 3] = 10
    target_logits[0, 3, 4] = 10
    target_logits[0, 4, 5] = 10
    target_logits[1, 0, 11] = 10
    target_logits[1, 4, 12] = 10

    for i in range(target_logits.shape[0]):
        for j in range(target_logits.shape[1]):
            if torch.max(target_logits[i, j]) < 10:
                target_logits[i, j, 18] = 10

    temperatures = torch.tensor([0.01, 0.01], dtype=torch.float32, device=device)
    bs, num_draft_tokens = candidates.shape
    num_spec_step = len(expected_accept_index[0])
    predict_shape = (len(expected_predicts),)

    predicts = torch.full(predict_shape, -1, dtype=torch.int32, device=device)
    accept_index = torch.full((bs, num_spec_step), -1, dtype=torch.int32, device=device)
    accept_token_num = torch.full((bs,), 0, dtype=torch.int32, device=device)

    expanded_temperature = temperatures.unsqueeze(1).unsqueeze(1)
    target_probs = F.softmax(target_logits / expanded_temperature, dim=-1)
    draft_probs = torch.full_like(target_probs, 0, dtype=torch.float32, device=device)
    coins = torch.rand(bs, num_draft_tokens, device=device, dtype=torch.float32)
    coins_for_final_sampling = torch.rand(bs, device=device).to(torch.float32)

    tree_speculative_sampling_target_only(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_token_num,
        candidates=candidates,
        retrive_index=retrive_index,
        retrive_next_token=retrive_next_token,
        retrive_next_sibling=retrive_next_sibling,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=coins_for_final_sampling,
        target_probs=target_probs,
        draft_probs=draft_probs,
        threshold_single=threshold_single,
        threshold_acc=threshold_acc,
        deterministic=True,
    )

    assert predicts.tolist() == expected_predicts, (
        f"Predicts mismatch for thresholds ({threshold_single}, {threshold_acc})"
    )
    assert accept_index.tolist() == expected_accept_index, (
        f"Accept index mismatch for thresholds ({threshold_single}, {threshold_acc})"
    )
    assert accept_token_num.tolist() == expected_accept_token_num, (
        f"Accept token num mismatch for thresholds ({threshold_single}, {threshold_acc})"
    )


@pytest.mark.parametrize(
    "candidate_tokens,target_probabilities,coin,threshold_single,expected_token,expected_accept_token_num",
    [
        ([2], [0.0, 1.0, 0.0], 0.0, 0.0, 1, 0),
        ([2], [0.0, 1.0, 0.0], 0.0, 1.0, 1, 0),
        ([1, 2, 3], [0.0, 0.25, 0.0, 0.75], 0.25, 1.0, 3, 1),
        ([1], [0.0, 0.25, 0.75], 0.0, 1.0, 1, 1),
        ([1], [0.0, 1.0], 1.0 - 2**-24, 1.0, 1, 1),
    ],
    ids=[
        "zero-mass-zero-threshold",
        "zero-mass-default-threshold",
        "interior-boundary",
        "lower-endpoint",
        "upper-endpoint",
    ],
)
def test_target_only_sampling_cdf_boundaries(
    candidate_tokens,
    target_probabilities,
    coin,
    threshold_single,
    expected_token,
    expected_accept_token_num,
):
    num_candidates = len(candidate_tokens)
    candidates = torch.tensor(
        [[0, *candidate_tokens]], dtype=torch.int64, device="cuda"
    )
    num_draft_tokens = candidates.shape[1]
    retrive_index = torch.arange(
        num_draft_tokens, dtype=torch.int64, device="cuda"
    ).unsqueeze(0)
    retrive_next_token = torch.full_like(retrive_index, -1)
    retrive_next_token[0, 0] = 1
    retrive_next_sibling = torch.full_like(retrive_index, -1)
    if num_candidates > 1:
        retrive_next_sibling[0, 1:num_candidates] = torch.arange(
            2, num_candidates + 1, dtype=torch.int64, device="cuda"
        )

    target_probs = torch.zeros(
        (1, num_draft_tokens, len(target_probabilities)),
        dtype=torch.float32,
        device="cuda",
    )
    target_probs[0, 0] = torch.tensor(
        target_probabilities, dtype=torch.float32, device="cuda"
    )
    target_probs[0, 1:, 0] = 1.0
    draft_probs = torch.zeros_like(target_probs)
    predicts = torch.full((num_draft_tokens,), -1, dtype=torch.int32, device="cuda")
    accept_index = torch.full((1, 2), -1, dtype=torch.int32, device="cuda")
    accept_token_num = torch.zeros((1,), dtype=torch.int32, device="cuda")
    coins = torch.zeros((1, num_draft_tokens), dtype=torch.float32, device="cuda")
    coins[0, 0] = coin

    tree_speculative_sampling_target_only(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_token_num,
        candidates=candidates,
        retrive_index=retrive_index,
        retrive_next_token=retrive_next_token,
        retrive_next_sibling=retrive_next_sibling,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=torch.zeros(
            (1,), dtype=torch.float32, device="cuda"
        ),
        target_probs=target_probs,
        draft_probs=draft_probs,
        threshold_single=threshold_single,
        threshold_acc=1.0,
        deterministic=True,
    )

    assert predicts[0].item() == expected_token
    assert accept_token_num.item() == expected_accept_token_num


def _sampling_after_top_k_exit(*, temperatures, top_ps, vocab_size, device):
    from array import array

    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sglang.srt.sampling.sampling_params import SamplingParams

    def req(rid, temperature, top_p, top_k=-1):
        params = SamplingParams(temperature=temperature, top_p=top_p, top_k=top_k)
        return Req(
            rid=rid,
            origin_input_text="",
            origin_input_ids=array("q", [1]),
            sampling_params=params,
            vocab_size=vocab_size,
        )

    reqs = [
        req(str(i), temp, p)
        for i, (temp, p) in enumerate(zip(temperatures, top_ps, strict=True))
    ]
    running = ScheduleBatch(reqs=reqs, device=device)
    joining = ScheduleBatch(reqs=[req("joining", 1.0, 0.95, top_k=20)], device=device)
    info = SamplingBatchInfo.from_schedule_batch(running, vocab_size)
    info.merge_batch(SamplingBatchInfo.from_schedule_batch(joining, vocab_size))
    assert info.need_top_k_sampling
    assert info.top_ks.tolist() == [TOP_K_ALL] * len(reqs) + [20]
    keep = list(range(len(reqs)))
    info.filter_batch(keep, torch.tensor(keep, device=device))
    return info.copy_for_forward()


@pytest.mark.skipif(torch.version.cuda is None, reason="FlashInfer AIR requires CUDA")
@pytest.mark.parametrize(
    "tp_size,force,top_ks,max_top_k,use_sparse_topk,disable_fast_path",
    [
        (1, False, None, None, True, False),
        (1, True, None, None, True, False),
        (2, False, None, None, True, False),
        (2, False, [TOP_K_ALL, 20, 1], TOP_K_ALL, True, False),
        (2, False, [TOP_K_ALL] * 3, TOP_K_ALL, True, False),
        (2, False, [TOP_K_ALL, 20, 1], None, True, False),
        (2, False, [1, 20, 40], 40, False, False),
        (1, False, None, None, True, True),
        (1, False, [TOP_K_ALL, 20, 1], TOP_K_ALL, True, True),
    ],
    ids=[
        "fast",
        "forced",
        "tp",
        "mixed",
        "sticky",
        "infer-k",
        "dense",
        "fallback",
        "mixed-fallback",
    ],
)
def test_verify_top_p_skips_uniform_padding(
    tp_size, force, top_ks, max_top_k, use_sparse_topk, disable_fast_path, monkeypatch
):
    """Dense AIR must skip padding even after the last finite K exits."""
    import flashinfer

    if disable_fast_path:
        monkeypatch.setattr(dflash_utils, "supports_top_p_renorm_into", lambda: False)
    elif flashinfer.__version__ != "0.7.2":
        pytest.skip("Bucket-output ABI is specific to FlashInfer 0.7.2")
    else:
        assert dflash_utils.supports_top_p_renorm_into()

    bs, width, vocab = 3, 5, 8224
    rows, capacity = bs * width, 4 * width
    generator = torch.Generator(device="cuda").manual_seed(233)
    logits = torch.randn(rows, vocab, device="cuda", generator=generator)
    temperatures, top_ps = [0.5, 1.0, 1.5], [0.6, 1.0, 0.95]
    temperatures_t = torch.tensor(temperatures, device="cuda")[:, None]
    top_ps_t = torch.tensor(top_ps, device="cuda")
    deterministic = tp_size > 1 or force
    kwargs = {"is_deterministic": True} if deterministic else {}
    scaled = logits / temperatures_t.repeat_interleave(width, 0)
    expected = top_p_renorm_probs(
        F.pad(scaled, (0, 0, 0, width)).softmax(-1),
        F.pad(top_ps_t.repeat_interleave(width), (0, width), value=1.0),
        **kwargs,
    )

    with (
        get_context().override_server_args(
            tp_size=tp_size, enable_deterministic_inference=force
        ),
        patch.object(
            dflash_utils, "top_p_renorm_into", wraps=dflash_utils.top_p_renorm_into
        ) as live_top_p,
        patch.object(
            dflash_utils, "top_k_renorm_prob", wraps=dflash_utils.top_k_renorm_prob
        ) as top_k,
    ):
        if top_ks == [TOP_K_ALL] * bs:
            sampling = _sampling_after_top_k_exit(
                temperatures=temperatures,
                top_ps=top_ps,
                vocab_size=vocab,
                device=str(logits.device),
            )
            assert sampling.top_ks.tolist() == top_ks
        else:
            sampling = SimpleNamespace(
                temperatures=temperatures_t,
                top_ps=top_ps_t,
                need_top_k_sampling=top_ks is not None,
                need_top_p_sampling=True,
            )
            if top_ks is not None:
                sampling.top_ks = torch.tensor(top_ks, dtype=torch.int32, device="cuda")
        if sampling.need_top_k_sampling:
            expected = top_k_renorm_probs(
                expected,
                F.pad(sampling.top_ks.repeat_interleave(width), (0, width), value=1),
                **kwargs,
            )
        out = build_speculative_verify_target_probs(
            next_token_logits=logits,
            sampling_info=sampling,
            draft_token_num=width,
            bs=bs,
            max_top_k=max_top_k,
            use_sparse_topk=use_sparse_topk,
        )
    if disable_fast_path:
        live_top_p.assert_not_called()
    else:
        live_top_p.assert_called_once()
        assert live_top_p.call_args.args[0].shape == logits.shape
        assert live_top_p.call_args.kwargs["deterministic"] == deterministic
    if sampling.need_top_k_sampling:
        top_k.assert_called_once()
        probs, ks = top_k.call_args.args
        torch.testing.assert_close(ks[rows:], ks.new_ones(width))
        torch.testing.assert_close(probs[rows:].sum(-1), logits.new_ones(width))
    assert out.shape == (bs, width, vocab)
    assert out.untyped_storage().nbytes() == capacity * vocab * out.element_size()
    if deterministic:
        assert torch.equal(out.flatten(0, 1), expected[:rows])
    else:
        torch.testing.assert_close(out.flatten(0, 1), expected[:rows])


@pytest.fixture
def joint_top_k_top_p_case(request):
    override = get_context().override_server_args(tp_size=1)
    override.install()
    request.addfinalizer(override.restore)
    original_probs = torch.tensor(
        [[0.35, 0.25, 0.20, 0.05, 0.03, 0.03, 0.03, 0.03, 0.03]],
        device="cuda",
    )
    sampling_info = SimpleNamespace(
        temperatures=torch.ones((1, 1), device="cuda"),
        need_top_k_sampling=True,
        need_top_p_sampling=True,
        top_ks=torch.tensor([4], dtype=torch.int32, device="cuda"),
        top_ps=torch.tensor([0.82], device="cuda"),
    )
    expected_probs = torch.zeros_like(original_probs)
    expected_probs[0, :4] = original_probs[0, :4] / original_probs[0, :4].sum()
    return original_probs, sampling_info, expected_probs


def test_eagle_preserves_original_top_p_nucleus(joint_top_k_top_p_case):
    """Production renormalizers must retain token 3: its original preceding
    mass is 0.80 < top_p, while its top-k-normalized mass exceeds top_p."""
    original_probs, sampling_info, expected_probs = joint_top_k_top_p_case
    filtered_probs = _apply_joint_top_k_top_p(
        original_probs,
        sampling_info,
        draft_token_num=1,
        top_k_renorm_prob=top_k_renorm_probs,
        top_p_renorm_prob=top_p_renorm_probs,
    )
    torch.testing.assert_close(filtered_probs, expected_probs)


@pytest.mark.parametrize("use_sparse_topk", [False, True], ids=["dense", "sparse"])
def test_speculative_target_preserves_original_top_p_nucleus(
    joint_top_k_top_p_case, use_sparse_topk
):
    """Dense and sparse targets must retain token 3 using its original
    preceding mass of 0.80, not its top-k-normalized mass of 0.80 / 0.85."""
    original_probs, sampling_info, expected_probs = joint_top_k_top_p_case
    filtered_probs = build_speculative_verify_target_probs(
        next_token_logits=original_probs.log(),
        sampling_info=sampling_info,
        draft_token_num=1,
        bs=1,
        max_top_k=4,
        uniform_top_k_value=4,
        use_sparse_topk=use_sparse_topk,
    ).view_as(original_probs)
    torch.testing.assert_close(filtered_probs, expected_probs)


@pytest.mark.skipif(torch.version.cuda is None, reason="UNO compact path requires CUDA")
def test_uno_compact_preserves_original_top_p_nucleus(joint_top_k_top_p_case):
    """Compact support must retain token 3 using its original preceding
    mass of 0.80, not its top-k-normalized mass of 0.80 / 0.85."""
    original_probs, sampling_info, expected_probs = joint_top_k_top_p_case
    support_ids, support_probs = _build_sparse_target_support_tensors(
        next_token_logits=original_probs.log(),
        temperatures=sampling_info.temperatures,
        top_ks=sampling_info.top_ks,
        top_ps=sampling_info.top_ps,
        batch_size=1,
        forward_width=1,
        max_top_k=4,
    )
    torch.testing.assert_close(
        support_ids,
        torch.tensor([[[0, 1, 2, 3]]], dtype=support_ids.dtype, device="cuda"),
    )
    torch.testing.assert_close(support_probs, expected_probs[:, :4].view(1, 1, 4))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
