"""DFLASH verify probability bucketing and padded-row semantics."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.speculative import dflash_utils
from sglang.srt.speculative.dflash_utils import (
    _DFLASH_VERIFY_BS_BUCKETS,
    build_speculative_verify_target_probs,
    dflash_verify_bs_bucket,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _sampling_info(num_reqs, *, need_top_k, need_top_p):
    return SimpleNamespace(
        temperatures=torch.full((num_reqs, 1), 0.8),
        top_ps=torch.full((num_reqs,), 0.9),
        top_ks=torch.full((num_reqs,), 4, dtype=torch.int32),
        need_top_k_sampling=need_top_k,
        need_top_p_sampling=need_top_p,
    )


class TestDflashVerifyProbsBuckets(CustomTestCase):
    def test_bucket_table_is_geometric_and_idempotent(self):
        """Bucketing must bound padding to 1.5x above the small head and keep
        every bs mapped to a table entry (or a 1.5x step above the table)."""
        buckets = _DFLASH_VERIFY_BS_BUCKETS
        for prev, nxt in zip(buckets, buckets[1:]):
            self.assertGreater(nxt, prev)
            if prev >= 8:
                self.assertLessEqual(nxt * 2, prev * 3)
        for bs in list(range(1, 1100)) + [1536, 2048, 3000, 4096]:
            bucket = dflash_verify_bs_bucket(bs)
            self.assertGreaterEqual(bucket, bs)
            self.assertEqual(dflash_verify_bs_bucket(bucket), bucket)
        for bs in (1025, 1500, 2000, 3000, 4000):
            self.assertLessEqual(dflash_verify_bs_bucket(bs), bs * 3 // 2)

    def test_empty_verify_preserves_probability_layout(self):
        """Empty batches have no row zero to gather and no top-k to reduce."""
        self.assertEqual(dflash_verify_bs_bucket(0), 0)
        with self.assertRaises(ValueError):
            dflash_verify_bs_bucket(-1)
        logits = torch.empty((0, 16), dtype=torch.bfloat16)
        for indices in (None, torch.empty(0, dtype=torch.long)):
            probs = build_speculative_verify_target_probs(
                next_token_logits=logits,
                sampling_info=_sampling_info(0, need_top_k=True, need_top_p=True),
                draft_token_num=5,
                bs=0,
                row_to_request=indices,
                logit_rows=indices,
            )
            self.assertEqual(probs.shape, (0, 5, 16))
            self.assertEqual(probs.device, logits.device)
            self.assertEqual(probs.dtype, torch.float32)

    def test_output_storage_is_bucket_sized(self):
        """All full-vocabulary verify allocations must come from bucket-sized
        storage, so forward_stream reuses one segment per bucket instead of
        accumulating a new segment for every bs."""
        vocab, draft, bs = 16, 2, 3
        out = build_speculative_verify_target_probs(
            next_token_logits=torch.randn(bs * draft, vocab),
            sampling_info=_sampling_info(bs, need_top_k=False, need_top_p=False),
            draft_token_num=draft,
            bs=bs,
        )
        bucket = dflash_verify_bs_bucket(bs)
        self.assertEqual(out.shape, (bs, draft, vocab))
        self.assertEqual(
            out.untyped_storage().nbytes(),
            bucket * draft * vocab * out.element_size(),
        )

    def test_padded_rows_match_unpadded_real_rows(self):
        """Pad rows (zero logits, temperature 1, top_p 1, top_k 1) must not
        perturb the distributions of the real rows in either path."""
        torch.manual_seed(0)
        vocab, draft, bs = 16, 2, 3  # bs=3 pads to bucket 4
        logits = torch.randn(bs * draft, vocab)
        for use_sparse_topk in (False, True):
            with self.subTest(use_sparse_topk=use_sparse_topk):
                padded = build_speculative_verify_target_probs(
                    next_token_logits=logits,
                    sampling_info=_sampling_info(
                        bs, need_top_k=True, need_top_p=True
                    ),
                    draft_token_num=draft,
                    bs=bs,
                    max_top_k=4,
                    uniform_top_k_value=4,
                    use_sparse_topk=use_sparse_topk,
                )
                self.assertEqual(
                    padded.untyped_storage().nbytes(),
                    dflash_verify_bs_bucket(bs)
                    * draft
                    * vocab
                    * padded.element_size(),
                )
                full_logits = torch.cat((logits, torch.randn(draft, vocab)), dim=0)
                unpadded = build_speculative_verify_target_probs(
                    next_token_logits=full_logits,
                    sampling_info=_sampling_info(
                        4, need_top_k=True, need_top_p=True
                    ),
                    draft_token_num=draft,
                    bs=4,
                    max_top_k=4,
                    uniform_top_k_value=4,
                    use_sparse_topk=use_sparse_topk,
                )
                torch.testing.assert_close(padded, unpadded[:bs])

    def test_ragged_rows_pad_with_valid_metadata(self):
        """The row_to_request / logit_rows path pads with valid request and row
        indices so real rows match the unpadded call."""
        torch.manual_seed(0)
        vocab, draft, num_reqs = 16, 3, 2
        logits = torch.randn(num_reqs * draft, vocab)
        request_ids = torch.tensor([0, 1, 1])
        strided_rows = torch.tensor([0, 3, 4])
        padded = build_speculative_verify_target_probs(
            next_token_logits=logits,
            sampling_info=_sampling_info(num_reqs, need_top_k=True, need_top_p=True),
            draft_token_num=1,
            bs=3,  # pads to bucket 4
            max_top_k=4,
            uniform_top_k_value=4,
            row_to_request=request_ids,
            logit_rows=strided_rows,
        )
        unpadded = build_speculative_verify_target_probs(
            next_token_logits=logits,
            sampling_info=_sampling_info(num_reqs, need_top_k=True, need_top_p=True),
            draft_token_num=1,
            bs=4,
            max_top_k=4,
            uniform_top_k_value=4,
            row_to_request=torch.cat((request_ids, torch.tensor([0]))),
            logit_rows=torch.cat((strided_rows, torch.tensor([0]))),
        )
        torch.testing.assert_close(padded, unpadded[:3])

    def test_draft_probs_storage_is_bucket_sized(self):
        """The dense draft_probs matrix in the sampling verify path must share
        the bucket-sized storage class of target_probs."""
        seen = {}

        def fake_sampling(**kwargs):
            seen["target"] = kwargs["target_probs"]
            seen["draft"] = kwargs["draft_probs"]
            kwargs["predicts"].fill_(3)
            kwargs["accept_index"].fill_(0)
            kwargs["accept_token_num"].fill_(1)

        vocab, draft, bs = 16, 2, 3  # bs=3 pads to bucket 4
        with (
            patch.object(dflash_utils, "_DFLASH_SAMPLING_VERIFY_AVAILABLE", True),
            patch.object(
                dflash_utils, "tree_speculative_sampling_target_only", fake_sampling
            ),
        ):
            dflash_utils.compute_dflash_sampling_correct_drafts_and_bonus(
                candidates=torch.zeros((bs, draft), dtype=torch.int64),
                next_token_logits=torch.randn(bs * draft, vocab),
                sampling_info=_sampling_info(bs, need_top_k=False, need_top_p=False),
                threshold_single=1.0,
                threshold_acc=1.0,
            )
        expected = dflash_verify_bs_bucket(bs) * draft * vocab * 4
        self.assertEqual(seen["target"].untyped_storage().nbytes(), expected)
        self.assertEqual(seen["draft"].untyped_storage().nbytes(), expected)


if __name__ == "__main__":
    unittest.main()
