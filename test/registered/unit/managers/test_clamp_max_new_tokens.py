import unittest

from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope
from sglang.test.tokenizer_fixtures import tokenizer_manager_scope

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestClampMaxNewTokens(CustomTestCase):
    """`--clamp-max-new-tokens` clamps an over-budget output but never the input."""

    def _manager(self, *, clamp, auto_truncate=False):
        manager = enter_scope(
            self,
            tokenizer_manager_scope(
                clamp_max_new_tokens=clamp, allow_auto_truncate=auto_truncate
            ),
        )
        manager.max_req_len = 10
        manager.max_req_input_len = 9
        return manager

    @staticmethod
    def _req(input_len, max_new_tokens):
        return GenerateReqInput(
            input_ids=list(range(1, input_len + 1)),
            sampling_params={"max_new_tokens": max_new_tokens},
        )

    def test_rejects_over_budget_output_by_default(self):
        req = self._req(3, 100)
        with self.assertRaisesRegex(ValueError, "You requested a total of 103"):
            self._manager(clamp=False)._validate_one_request(req, req.input_ids)

    def test_clamps_over_budget_output(self):
        req = self._req(3, 100)
        self._manager(clamp=True)._validate_one_request(req, req.input_ids)
        self.assertEqual(req.sampling_params["max_new_tokens"], 7)

    def test_still_rejects_over_long_input(self):
        req = self._req(10, 5)
        with self.assertRaisesRegex(
            ValueError,
            r"Input length \(10 tokens\) exceeds the maximum allowed length \(9 tokens\)",
        ):
            self._manager(clamp=True)._validate_one_request(req, req.input_ids)
        self.assertEqual(len(req.input_ids), 10, "input must not be truncated")

    def test_clamp_does_not_leak_across_batch_items(self):
        req = GenerateReqInput(
            input_ids=[list(range(1, 9)), [1, 2]],
            sampling_params={"max_new_tokens": 5},
        )
        req.normalize_batch_and_arguments()
        manager = self._manager(clamp=True)
        for i in range(2):
            manager._validate_one_request(req[i], req[i].input_ids)
        self.assertEqual(req[0].sampling_params["max_new_tokens"], 2)
        self.assertEqual(req[1].sampling_params["max_new_tokens"], 5)


if __name__ == "__main__":
    unittest.main()
