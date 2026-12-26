"""Fast speculative-decoding verify logprobs must match the eager reference.

Covers the single-pass fused Triton kernel (``fused_row_logprobs``), guard
rails (``SGLANG_ENABLE_FAST_SPEC_LOGPROBS`` default False, deterministic
inference, ``token_ids_logprobs``, ``max_k > 16`` small-``R`` fallback,
``max_k > 32``), and end-to-end ``compute_spec_logprobs`` parity.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.logprob_processor import (
    _SPEC_FUSED_MAX_COLS,
    _SPEC_FUSED_MAX_K,
    _can_use_fast_spec_logprobs,
    compute_spec_logprobs,
)
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.verify_accept import BlockAccept, TreeAccept
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


def _make_spec_batch(
    bs: int,
    *,
    temperatures: torch.Tensor,
    is_all_greedy: bool = False,
    top_logprobs_nums=None,
    token_ids_logprobs=None,
):
    return SimpleNamespace(
        seq_lens=torch.ones(bs, dtype=torch.int32),
        sampling_info=SimpleNamespace(
            temperatures=temperatures,
            facts=SamplingFacts(all_greedy=is_all_greedy),
        ),
        top_logprobs_nums=top_logprobs_nums,
        token_ids_logprobs=token_ids_logprobs,
    )


def _eager_reference(logits, selected_ids, temperatures, k):
    scaled = logits if temperatures is None else logits / temperatures[:, None]
    lp = torch.nn.functional.log_softmax(scaled, dim=-1)
    lp.clamp_(min=torch.finfo(lp.dtype).min)
    sel = lp.gather(1, selected_ids.long().view(-1, 1)).squeeze(1)
    if k > 0:
        top_vals, top_idx = torch.topk(lp, k, dim=-1)
    else:
        top_vals = logits.new_empty((logits.shape[0], 0), dtype=torch.float32)
        top_idx = selected_ids.new_empty((logits.shape[0], 0), dtype=torch.int64)
    return sel, top_vals, top_idx, lp


def _assert_valid_topk_ids(
    test: unittest.TestCase, top_idx: torch.Tensor, vocab_size: int, msg: str = ""
):
    test.assertTrue(
        bool(((top_idx >= 0) & (top_idx < vocab_size)).all()),
        f"out-of-range top-k id: {msg}",
    )
    if top_idx.shape[-1] > 1:
        sorted_ids = top_idx.sort(dim=-1).values
        test.assertFalse(
            bool((sorted_ids[..., 1:] == sorted_ids[..., :-1]).any()),
            f"duplicate top-k id: {msg}",
        )


def _assert_spec_outputs_match(
    test: unittest.TestCase,
    ref_out: LogitsProcessorOutput,
    got_out: LogitsProcessorOutput,
    all_lp: torch.Tensor,
    top_nums_expanded,
    *,
    atol: float = 3e-5,
    rtol: float = 3e-6,
    msg: str = "",
):
    torch.testing.assert_close(
        got_out.next_token_logprobs.float(),
        ref_out.next_token_logprobs.float(),
        atol=atol,
        rtol=rtol,
        equal_nan=True,
        msg=msg,
    )
    if top_nums_expanded is None:
        test.assertIsNone(got_out.next_token_top_logprobs_val, msg)
        test.assertIsNone(got_out.next_token_top_logprobs_idx, msg)
        return

    if len(set(top_nums_expanded)) == 1:
        test.assertIsInstance(got_out.next_token_top_logprobs_val, torch.Tensor)
        test.assertIsInstance(got_out.next_token_top_logprobs_idx, torch.Tensor)
    test.assertEqual(
        len(got_out.next_token_top_logprobs_val), len(top_nums_expanded), msg
    )
    test.assertEqual(
        len(got_out.next_token_top_logprobs_idx), len(top_nums_expanded), msg
    )
    vocab_size = all_lp.shape[1]
    for row_idx, k in enumerate(top_nums_expanded):
        got_v = got_out.next_token_top_logprobs_val[row_idx]
        got_i = got_out.next_token_top_logprobs_idx[row_idx]
        ref_v = ref_out.next_token_top_logprobs_val[row_idx]
        test.assertEqual(got_v.shape, (k,), msg)
        test.assertEqual(got_i.shape, (k,), msg)
        if k == 0:
            continue
        torch.testing.assert_close(
            got_v.float(),
            ref_v.float(),
            atol=atol,
            rtol=rtol,
            equal_nan=True,
            msg=msg,
        )
        _assert_valid_topk_ids(test, got_i, vocab_size, msg=msg)
        torch.testing.assert_close(
            got_v.float(),
            all_lp[row_idx, got_i].float(),
            atol=atol,
            rtol=rtol,
            equal_nan=True,
            msg=msg,
        )


class TestFastSpecLogprobs(CustomTestCase):
    def test_logsumexp_fused_symbol_imports_and_env_default(self):
        # Runs on CPU CI to catch import rot, constant drift, and env default.
        from sglang.srt.layers.logsumexp import (
            _FUSED_MAX_COLS,
            FUSED_LOGPROBS_MAX_K,
            fused_row_logprobs,
        )

        self.assertEqual(FUSED_LOGPROBS_MAX_K, 32)
        self.assertLessEqual(_SPEC_FUSED_MAX_K, FUSED_LOGPROBS_MAX_K)
        self.assertLessEqual(_SPEC_FUSED_MAX_COLS, _FUSED_MAX_COLS)
        self.assertTrue(callable(fused_row_logprobs))
        with envs.SGLANG_ENABLE_FAST_SPEC_LOGPROBS.override(True):
            envs.SGLANG_ENABLE_FAST_SPEC_LOGPROBS.clear()
            self.assertFalse(envs.SGLANG_ENABLE_FAST_SPEC_LOGPROBS.get())

    def test_can_use_fast_spec_logprobs_guards(self):
        dev = torch.device("cuda:0")
        small_cuda = SimpleNamespace(
            is_cuda=True, ndim=2, dtype=torch.float32, shape=(10, 128), device=dev
        )
        large_cuda = SimpleNamespace(
            is_cuda=True, ndim=2, dtype=torch.float32, shape=(100, 128), device=dev
        )
        small_temps = SimpleNamespace(device=dev, numel=lambda: 2)
        large_temps = SimpleNamespace(device=dev, numel=lambda: 20)

        with envs.SGLANG_ENABLE_FAST_SPEC_LOGPROBS.override(True):
            # 0 <= k <= 16: allowed for any R.
            for k in (0, 8, 12, 16):
                self.assertTrue(
                    _can_use_fast_spec_logprobs(
                        small_cuda,
                        small_temps,
                        bs=2,
                        max_k=k,
                        max_accept=5,
                        has_token_ids_logprobs=False,
                    )
                )
            # 16 < k <= 32: falls back to eager for R < 100, enabled for R >= 100.
            self.assertFalse(
                _can_use_fast_spec_logprobs(
                    small_cuda,
                    small_temps,
                    bs=2,
                    max_k=20,
                    max_accept=5,
                    has_token_ids_logprobs=False,
                )
            )
            self.assertTrue(
                _can_use_fast_spec_logprobs(
                    large_cuda,
                    large_temps,
                    bs=20,
                    max_k=20,
                    max_accept=5,
                    has_token_ids_logprobs=False,
                )
            )
            self.assertTrue(
                _can_use_fast_spec_logprobs(
                    large_cuda,
                    None,
                    bs=20,
                    max_k=32,
                    max_accept=5,
                    has_token_ids_logprobs=False,
                )
            )
            # k > 32: falls back to eager.
            self.assertFalse(
                _can_use_fast_spec_logprobs(
                    large_cuda,
                    large_temps,
                    bs=20,
                    max_k=33,
                    max_accept=5,
                    has_token_ids_logprobs=False,
                )
            )
            # Guard rails: token_ids, max_accept==0, shape/device mismatch, CPU, deterministic.
            self.assertFalse(
                _can_use_fast_spec_logprobs(
                    small_cuda,
                    small_temps,
                    bs=2,
                    max_k=8,
                    max_accept=5,
                    has_token_ids_logprobs=True,
                )
            )
            self.assertFalse(
                _can_use_fast_spec_logprobs(
                    small_cuda,
                    small_temps,
                    bs=2,
                    max_k=8,
                    max_accept=0,
                    has_token_ids_logprobs=False,
                )
            )
            self.assertFalse(
                _can_use_fast_spec_logprobs(
                    small_cuda,
                    small_temps,
                    bs=3,
                    max_k=8,
                    max_accept=5,
                    has_token_ids_logprobs=False,
                )
            )
            self.assertFalse(
                _can_use_fast_spec_logprobs(
                    small_cuda,
                    SimpleNamespace(device=torch.device("cpu"), numel=lambda: 2),
                    bs=2,
                    max_k=8,
                    max_accept=5,
                    has_token_ids_logprobs=False,
                )
            )
            self.assertFalse(
                _can_use_fast_spec_logprobs(
                    torch.randn(10, 128),
                    torch.ones(2, 1),
                    bs=2,
                    max_k=8,
                    max_accept=5,
                    has_token_ids_logprobs=False,
                )
            )
            with patch(
                "sglang.srt.layers.logprob_processor._deterministic_inference_enabled",
                return_value=True,
            ):
                self.assertFalse(
                    _can_use_fast_spec_logprobs(
                        small_cuda,
                        small_temps,
                        bs=2,
                        max_k=8,
                        max_accept=5,
                        has_token_ids_logprobs=False,
                    )
                )

        with envs.SGLANG_ENABLE_FAST_SPEC_LOGPROBS.override(False):
            self.assertFalse(
                _can_use_fast_spec_logprobs(
                    small_cuda,
                    small_temps,
                    bs=2,
                    max_k=8,
                    max_accept=5,
                    has_token_ids_logprobs=False,
                )
            )

    def test_compute_spec_logprobs_dispatch_and_fallbacks_on_cpu(self):
        # Exercises compute_spec_logprobs wiring on CPU CI by simulating CUDA
        # eligibility through a fake fused_row_logprobs backed by eager math.
        torch.manual_seed(11)
        bs, stride, vocab = 2, 3, 32
        logits = torch.randn(bs * stride, vocab, dtype=torch.float32)
        predict = torch.randint(0, vocab, (bs * stride,), dtype=torch.int64)
        temps = torch.tensor([[0.7], [1.1]], dtype=torch.float32)

        def fake_fused(x, sel_ids, temperatures=None, k=0, temp_repeat=1):
            flat_t = (
                None
                if temperatures is None
                else temperatures.repeat_interleave(temp_repeat, dim=0)
            )
            sel, top_v, top_i, _ = _eager_reference(x, sel_ids, flat_t, k)
            return sel, top_v, top_i

        # 1) Enabled fast path invokes fused_row_logprobs and matches eager.
        batch = _make_spec_batch(bs, temperatures=temps, top_logprobs_nums=[4, 0])
        out_fast = LogitsProcessorOutput(next_token_logits=logits)
        out_eager = LogitsProcessorOutput(next_token_logits=logits)
        with envs.SGLANG_ENABLE_FAST_SPEC_LOGPROBS.override(False):
            compute_spec_logprobs(batch, out_eager, logits, predict, stride)
        with (
            envs.SGLANG_ENABLE_FAST_SPEC_LOGPROBS.override(True),
            patch(
                "sglang.srt.layers.logprob_processor._can_use_fast_spec_logprobs",
                return_value=True,
            ),
            patch(
                "sglang.srt.layers.logsumexp.fused_row_logprobs",
                side_effect=fake_fused,
            ) as mock_fused,
        ):
            accept_lens = torch.full((bs,), stride, dtype=torch.int32)
            tokens = predict.view(bs, stride)
            accept = BlockAccept(
                tokens=tokens,
                accept_lens=accept_lens,
                num_correct_drafts=accept_lens - 1,
                bonus_tokens=tokens[:, -1],
                new_seq_lens=batch.seq_lens + accept_lens,
            )
            accept.compute_logprobs(batch, out_fast)
            mock_fused.assert_called_once()
        flat_t = temps.repeat_interleave(stride, dim=0).squeeze(1)
        _, _, _, all_lp = _eager_reference(logits, predict, flat_t, 4)
        _assert_spec_outputs_match(
            self, out_eager, out_fast, all_lp, [4, 4, 4, 0, 0, 0]
        )

        # 2) SGLANG_ENABLE_FAST_SPEC_LOGPROBS=0 bypasses fast path even on CUDA.
        out_off = LogitsProcessorOutput(next_token_logits=logits)
        with (
            envs.SGLANG_ENABLE_FAST_SPEC_LOGPROBS.override(False),
            patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
            patch(
                "sglang.srt.layers.logprob_processor._compute_spec_logprobs_fast"
            ) as mock_fast,
        ):
            compute_spec_logprobs(batch, out_off, logits, predict, stride)
            mock_fast.assert_not_called()

        # 3) token_ids_logprobs bypasses fast path even if logits claim CUDA.
        batch_tids = _make_spec_batch(
            bs,
            temperatures=temps,
            top_logprobs_nums=[4, 0],
            token_ids_logprobs=[[1, 3], None],
        )
        out_tids = LogitsProcessorOutput(next_token_logits=logits)
        with (
            envs.SGLANG_ENABLE_FAST_SPEC_LOGPROBS.override(True),
            patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
            patch(
                "sglang.srt.layers.logprob_processor._compute_spec_logprobs_fast"
            ) as mock_fast,
        ):
            compute_spec_logprobs(batch_tids, out_tids, logits, predict, stride)
            mock_fast.assert_not_called()
        self.assertEqual(len(out_tids.next_token_token_ids_logprobs_val), bs * stride)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fused_row_logprobs_adversarial_and_edge_cases(self):
        from sglang.srt.layers.logsumexp import fused_row_logprobs

        torch.manual_seed(20261125)
        cases = [
            ("random", 10, 32769),
            ("shifted", 5, 32769),
            ("flat", 5, 33),
            ("ties", 5, 65),
            ("masked", 5, 257),
            ("one_block_winners", 5, 32769),
            ("tiny", 5, 23),
            ("all_neginf", 5, 32),
            ("nan_mixed", 5, 65),
            ("all_nan_nonpow2_small", 3, 20),
            ("all_nan_nonpow2_tail", 3, 70),
            ("all_neg_nan", 3, 33),
            ("inf_and_nan", 3, 65),
        ]
        for kind, rows, vocab in cases:
            x = torch.randn(rows, vocab, device="cuda", dtype=torch.float32)
            if kind == "shifted":
                x = x + 10000.0
            elif kind == "flat":
                x.zero_()
            elif kind == "ties":
                x = (
                    torch.arange(vocab, device="cuda")
                    .remainder(7)
                    .float()
                    .expand(rows, -1)
                    .contiguous()
                )
            elif kind == "masked":
                x[:, ::3] = float("-inf")
            elif kind == "one_block_winners":
                x[:, :20] += 100.0
            elif kind == "all_neginf":
                x.fill_(float("-inf"))
            elif kind == "nan_mixed":
                x[0, 3] = float("nan")
                x[1, :17] = float("nan")
            elif kind in ("all_nan_nonpow2_small", "all_nan_nonpow2_tail"):
                x.fill_(float("nan"))
            elif kind == "all_neg_nan":
                neg_nan = torch.tensor(
                    -0x400000, dtype=torch.int32, device="cuda"
                ).view(torch.float32)
                x.copy_(neg_nan)
            elif kind == "inf_and_nan":
                x[:, 0] = float("inf")
                x[:, 5] = float("nan")

            sel_ids = (torch.arange(rows, device="cuda", dtype=torch.int64) * 3) % vocab
            temp_modes = [
                ("none", None, 1),
                ("per_row", torch.linspace(0.3, 1.5, rows, device="cuda"), 1),
            ]
            if rows == 10:
                temp_modes.append(
                    (
                        "repeated_multi_req",
                        torch.tensor([0.4, 1.3], device="cuda", dtype=torch.float32),
                        5,
                    )
                )

            for tname, temps, repeat in temp_modes:
                flat_t = (
                    None if temps is None else temps.repeat_interleave(repeat, dim=0)
                )
                for k in (0, 1, 8, 12, 20):
                    if k > vocab:
                        continue
                    ref_sel, ref_top_v, _, all_lp = _eager_reference(
                        x, sel_ids, flat_t, k
                    )
                    got_sel, got_top_v, got_top_i = fused_row_logprobs(
                        x,
                        sel_ids,
                        temperatures=temps,
                        k=k,
                        temp_repeat=repeat,
                    )
                    label = f"kind={kind} t={tname} k={k}"
                    self.assertEqual(got_sel.shape, (rows,), label)
                    self.assertEqual(got_top_v.shape, (rows, k), label)
                    self.assertEqual(got_top_i.shape, (rows, k), label)
                    torch.testing.assert_close(
                        got_sel,
                        ref_sel,
                        atol=3e-5,
                        rtol=3e-6,
                        equal_nan=True,
                        msg=label,
                    )
                    if k > 0:
                        _assert_valid_topk_ids(self, got_top_i, vocab, msg=label)
                        if kind == "flat":
                            self.assertEqual(
                                got_top_i[0].tolist(), list(range(k)), label
                            )
                        torch.testing.assert_close(
                            got_top_v,
                            ref_top_v,
                            atol=3e-5,
                            rtol=3e-6,
                            equal_nan=True,
                            msg=label,
                        )
                        torch.testing.assert_close(
                            got_top_v,
                            all_lp.gather(1, got_top_i),
                            atol=3e-5,
                            rtol=3e-6,
                            equal_nan=True,
                            msg=label,
                        )

        # Empty batch.
        empty_x = torch.empty((0, 64), device="cuda", dtype=torch.float32)
        empty_ids = torch.empty((0,), device="cuda", dtype=torch.int64)
        s0, v0, i0 = fused_row_logprobs(empty_x, empty_ids, None, k=8)
        self.assertEqual((s0.shape, v0.shape, i0.shape), ((0,), (0, 8), (0, 8)))

        # Non-contiguous bf16 view and k=32 max.
        base = torch.randn(10, 128, device="cuda", dtype=torch.bfloat16)
        view = base[::2]
        ids = torch.arange(5, device="cuda", dtype=torch.int32)
        temps = torch.linspace(0.5, 1.2, 5, device="cuda", dtype=torch.float32)
        ref_sel, ref_v, _, all_lp = _eager_reference(view.float(), ids, temps, 32)
        got_sel, got_v, got_i = fused_row_logprobs(view, ids, temps, k=32)
        _assert_valid_topk_ids(self, got_i, 128, msg="bf16 k=32")
        torch.testing.assert_close(got_sel, ref_sel, atol=3e-5, rtol=3e-6)
        torch.testing.assert_close(got_v, ref_v, atol=3e-5, rtol=3e-6)
        torch.testing.assert_close(
            got_v, all_lp.gather(1, got_i), atol=3e-5, rtol=3e-6
        )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_compute_spec_logprobs_cuda_matches_eager(self):
        torch.manual_seed(42)
        vocab = 20000
        stride = 5

        for bs in (1, 16, 24):
            rows = bs * stride
            logits = torch.randn(rows, vocab, device="cuda", dtype=torch.float32)
            predict = torch.randint(0, vocab, (rows,), device="cuda", dtype=torch.int64)
            temps = torch.linspace(0.3, 1.5, bs, device="cuda", dtype=torch.float32).view(
                bs, 1
            )
            for max_k in (0, 8, 12, 20, 40):
                top_nums = (
                    [0] * bs
                    if max_k == 0
                    else [max_k if i % 2 == 0 else min(3, max_k) for i in range(bs)]
                )
                top_expanded = (
                    [n for n in top_nums for _ in range(stride)] if max_k > 0 else None
                )
                for is_greedy, orig_env in (
                    (False, False),
                    (True, False),
                    (False, True),
                ):
                    batch = _make_spec_batch(
                        bs,
                        temperatures=temps,
                        is_all_greedy=is_greedy,
                        top_logprobs_nums=top_nums,
                    )
                    ref_out = LogitsProcessorOutput(next_token_logits=logits)
                    got_out = LogitsProcessorOutput(next_token_logits=logits)
                    with (
                        envs.SGLANG_RETURN_ORIGINAL_LOGPROB.override(orig_env),
                        envs.SGLANG_ENABLE_FAST_SPEC_LOGPROBS.override(False),
                    ):
                        compute_spec_logprobs(batch, ref_out, logits, predict, stride)
                    with (
                        envs.SGLANG_RETURN_ORIGINAL_LOGPROB.override(orig_env),
                        envs.SGLANG_ENABLE_FAST_SPEC_LOGPROBS.override(True),
                    ):
                        compute_spec_logprobs(batch, got_out, logits, predict, stride)
                    skip_temp = is_greedy or orig_env
                    flat_t = (
                        None
                        if skip_temp
                        else temps.repeat_interleave(stride, dim=0).squeeze(1)
                    )
                    _, _, _, all_lp = _eager_reference(logits, predict, flat_t, max_k)
                    _assert_spec_outputs_match(
                        self,
                        ref_out,
                        got_out,
                        all_lp,
                        top_expanded,
                        msg=f"bs={bs} k={max_k} greedy={is_greedy} orig={orig_env}",
                    )

        # bf16 logits through compute_spec_logprobs (fast path emits fp32; check
        # against fp64 ground truth for skip_temp=True and skip_temp=False).
        bf16_logits = torch.randn(10, 20000, device="cuda", dtype=torch.bfloat16)
        bf16_predict = torch.randint(0, 20000, (10,), device="cuda", dtype=torch.int64)
        bf16_temps = torch.tensor([[0.6], [1.2]], device="cuda", dtype=torch.float32)
        for is_greedy in (False, True):
            batch = _make_spec_batch(
                2,
                temperatures=bf16_temps,
                is_all_greedy=is_greedy,
                top_logprobs_nums=[8, 0],
            )
            got_out = LogitsProcessorOutput(next_token_logits=bf16_logits)
            with envs.SGLANG_ENABLE_FAST_SPEC_LOGPROBS.override(True):
                compute_spec_logprobs(batch, got_out, bf16_logits, bf16_predict, 5)
            self.assertEqual(got_out.next_token_logprobs.dtype, torch.float32)
            scaled64 = (
                bf16_logits.double()
                if is_greedy
                else bf16_logits.double()
                / bf16_temps.repeat_interleave(5, dim=0).double()
            )
            truth = torch.nn.functional.log_softmax(scaled64, dim=-1).float()
            expected_sel = truth.gather(1, bf16_predict.view(-1, 1)).view(2, 5)
            torch.testing.assert_close(
                got_out.next_token_logprobs, expected_sel, atol=1e-4, rtol=1e-4
            )

        # Non-identity accept_index gather path including -1 unaccepted slots
        # (standard EAGLE / ngram layout).
        bs, draft_len, max_accept = 4, 6, 3
        logits = torch.randn(bs * draft_len, vocab, device="cuda", dtype=torch.float32)
        predict = torch.randint(
            0, vocab, (bs * draft_len,), device="cuda", dtype=torch.int64
        )
        accept_index = torch.tensor(
            [[0, 2, -1], [6, -1, -1], [12, 14, 15], [18, 20, -1]],
            device="cuda",
            dtype=torch.int32,
        )
        temps = torch.linspace(0.5, 1.3, bs, device="cuda", dtype=torch.float32).view(
            bs, 1
        )
        top_nums = [0, 8, 4, 12]
        top_expanded = [n for n in top_nums for _ in range(max_accept)]
        batch = _make_spec_batch(bs, temperatures=temps, top_logprobs_nums=top_nums)
        ref_out = LogitsProcessorOutput(next_token_logits=logits)
        got_out = LogitsProcessorOutput(next_token_logits=logits)
        accept = TreeAccept(
            tokens=predict,
            accept_lens=(accept_index >= 0).sum(dim=1),
            accept_index=accept_index,
        )
        with envs.SGLANG_ENABLE_FAST_SPEC_LOGPROBS.override(False):
            accept.compute_logprobs(batch, ref_out)
        with envs.SGLANG_ENABLE_FAST_SPEC_LOGPROBS.override(True):
            accept.compute_logprobs(batch, got_out)
        flat_idx = accept_index.long().reshape(-1)
        flat_t = temps.repeat_interleave(max_accept, dim=0).squeeze(1)
        _, _, _, all_lp = _eager_reference(
            logits[flat_idx], predict[flat_idx], flat_t, 12
        )
        _assert_spec_outputs_match(
            self, ref_out, got_out, all_lp, top_expanded, msg="accept_index_with_neg1"
        )


if __name__ == "__main__":
    unittest.main()
