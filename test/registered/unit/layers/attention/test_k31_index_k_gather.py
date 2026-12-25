"""CPU checks for the token-interleaved Kimi K3.1 DCP index-K gather."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention.dsa import dsa_indexer as dsa
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestK31IndexKGather(unittest.TestCase):
    def _run(self, lengths, size=8, *, enabled=True, fallback=False, dtype=torch.int32):
        # Build each rank's input from the original request order. Ownership
        # restarts at rank 0 for every request, including after a short tail.
        generator = torch.Generator().manual_seed(731)
        requests = [
            torch.randint(256, (n, 132), dtype=torch.uint8, generator=generator)
            for n in lengths
        ]
        expected = torch.cat(requests)
        shards = [
            torch.cat([req[rank::size] for req in requests]) for rank in range(size)
        ]
        seq_lens = torch.tensor(lengths, dtype=dtype)
        metadata = mock.Mock()
        metadata.get_indexer_seq_len.return_value = seq_lens
        block_tables = torch.zeros((len(lengths), 1), dtype=torch.int32)

        def gather(output, local):
            self.assertFalse(fallback, "unexpected collective")
            self.assertEqual(local.dtype, torch.uint8)
            self.assertEqual(output.dtype, torch.uint8)
            self.assertTrue(local.is_contiguous())
            self.assertTrue(output.is_contiguous())
            self.assertEqual(output.shape, expected.shape)
            output.copy_(torch.cat(shards))

        for rank, shard in enumerate(shards):
            with self.subTest(lengths=lengths, size=size, rank=rank):
                collective = mock.Mock(side_effect=gather)
                parallel = SimpleNamespace(
                    dcp_enabled=size > 1,
                    dcp_rank=rank,
                    dcp_size=size,
                    attn_dcp_size=size,
                    attn_dcp_rank=rank,
                    dcp_group=SimpleNamespace(all_gather_into_tensor=collective),
                )
                pool = mock.Mock()
                pool.get_index_k_scale_buffer.return_value = (
                    shard[:, :128].contiguous(),
                    shard[:, 128:].contiguous(),
                )
                with (
                    mock.patch.object(dsa, "get_parallel", return_value=parallel),
                    mock.patch.object(dsa, "get_token_to_kv_pool", return_value=pool),
                    mock.patch.object(
                        dsa, "dcp_gather_request_rows", return_value=expected
                    ) as generic,
                ):
                    keys, scales = dsa.Indexer._dcp_gather_index_k(
                        0, metadata, block_tables, seq_lens, aligned=enabled
                    )

                self.assertEqual(
                    pool.get_index_k_scale_buffer.call_args.args[3], len(shard)
                )
                if fallback:
                    collective.assert_not_called()
                    generic.assert_called_once()
                    self.assertTrue(torch.equal(generic.call_args.args[0], shard))
                    self.assertIs(generic.call_args.args[1], seq_lens)
                else:
                    generic.assert_not_called()
                    collective.assert_called_once()
                    self.assertTrue(torch.equal(collective.call_args.args[1], shard))
                for actual, reference in (
                    (keys, expected[:, :128]),
                    (scales, expected[:, 128:]),
                ):
                    self.assertEqual(actual.dtype, torch.uint8)
                    self.assertTrue(actual.is_contiguous())
                    self.assertTrue(torch.equal(actual, reference))

    def test_byte_order_and_single_collective(self):
        self._run([8])
        self._run([24, 64, 16], dtype=torch.int64)

    def test_disabled_uses_generic_gather(self):
        self._run([24, 64, 16], enabled=False, fallback=True)

    def test_unaligned_request_never_enters_collective(self):
        self._run([7, 9], fallback=True)  # Aligned total, unaligned requests.
        self._run([64, 17, 8], fallback=True)

    def test_unsupported_parallelism(self):
        for size in (1, 4, 16):
            self._run([32, 64], size=size, fallback=True)

    def test_empty_requests(self):
        self._run([1], fallback=True)  # Only rank 0 owns a row.
        self._run([0, 0], fallback=True)
        self._run([16, 0, 24])


if __name__ == "__main__":
    unittest.main()
