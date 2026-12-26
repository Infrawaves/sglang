import json
import unittest

from sglang.srt.entrypoints.openai.protocol import CompletionTokensDetails
from sglang.srt.entrypoints.openai.usage_processor import UsageProcessor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestUsageProcessor(CustomTestCase):
    def test_cache_details_follow_reporting_flag(self):
        for enable_cache_report, cached_tokens in (
            (False, 7),
            (True, 0),
            (True, 7),
        ):
            with self.subTest(
                enable_cache_report=enable_cache_report,
                cached_tokens=cached_tokens,
            ):
                usages = (
                    UsageProcessor.calculate_response_usage(
                        [{"meta_info": {"cached_tokens": cached_tokens}}],
                        enable_cache_report=enable_cache_report,
                    ),
                    UsageProcessor.calculate_streaming_usage(
                        prompt_tokens={0: 0},
                        reasoning_tokens={0: 0},
                        completion_tokens={0: 0},
                        cached_tokens={0: cached_tokens},
                        n_choices=1,
                        enable_cache_report=enable_cache_report,
                    ),
                )
                for usage in usages:
                    dumped = usage.model_dump()
                    json_dumped = json.loads(usage.model_dump_json())
                    self.assertEqual(dumped, json_dumped)
                    self.assertNotIn("cached_tokens", dumped)
                    self.assertNotIn("reasoning_tokens", dumped)
                    if enable_cache_report:
                        self.assertIsNotNone(usage.prompt_tokens_details)
                        self.assertEqual(
                            usage.prompt_tokens_details.cached_tokens, cached_tokens
                        )
                        self.assertEqual(
                            dumped["prompt_tokens_details"],
                            {"cached_tokens": cached_tokens},
                        )
                    else:
                        self.assertIsNone(usage.prompt_tokens_details)
                        self.assertNotIn("prompt_tokens_details", dumped)

    def test_cache_usage_serialization_matches_kimi_spec(self):
        for read_tokens, write_tokens, expected_details in (
            (0, 0, {"cached_tokens": 0, "cache_write_tokens": 0}),
            (0, 256, {"cached_tokens": 0, "cache_write_tokens": 256}),
            (256, 0, {"cached_tokens": 256, "cache_write_tokens": 0}),
        ):
            with self.subTest(read_tokens=read_tokens, write_tokens=write_tokens):
                cache_usage = {
                    "ttl_seconds": 300,
                    "read_tokens": read_tokens,
                    "write_tokens": write_tokens,
                }
                usages = (
                    UsageProcessor.calculate_token_usage(
                        prompt_tokens=512,
                        completion_tokens=16,
                        reasoning_tokens=0,
                        image_tokens=100,
                        audio_tokens=20,
                        video_tokens=30,
                        cache_usage=cache_usage,
                    ),
                    UsageProcessor.calculate_response_usage(
                        [
                            {
                                "meta_info": {
                                    "prompt_tokens": 512,
                                    "completion_tokens": 16,
                                    "reasoning_tokens": 0,
                                    "cached_tokens": 99,
                                    "cache_usage": cache_usage,
                                }
                            }
                        ],
                        enable_cache_report=True,
                        image_tokens=100,
                        audio_tokens=20,
                        video_tokens=30,
                    ),
                    UsageProcessor.calculate_streaming_usage(
                        prompt_tokens={0: 512},
                        reasoning_tokens={0: 0},
                        completion_tokens={0: 16},
                        cached_tokens={0: 99},
                        n_choices=1,
                        enable_cache_report=True,
                        image_tokens=100,
                        audio_tokens=20,
                        video_tokens=30,
                        cache_usage={0: cache_usage},
                    ),
                )
                for usage in usages:
                    dumped = usage.model_dump()
                    self.assertEqual(dumped, json.loads(usage.model_dump_json()))
                    if read_tokens > 0:
                        self.assertEqual(dumped["cached_tokens"], read_tokens)
                    else:
                        self.assertNotIn("cached_tokens", dumped)
                    self.assertNotIn("reasoning_tokens", dumped)
                    self.assertNotIn("completion_tokens_details", dumped)
                    self.assertEqual(dumped["prompt_tokens_details"], expected_details)

    def test_multi_choice_cache_usage_counts_each_prompt_once(self):
        snapshots = {
            i: {"ttl_seconds": 3600, "read_tokens": 256, "write_tokens": 256}
            for i in range(4)
        }
        responses = [
            {
                "meta_info": {
                    "prompt_tokens": 512,
                    "completion_tokens": i + 1,
                    "cache_usage": snapshots[i],
                }
            }
            for i in range(4)
        ]
        for usage in (
            UsageProcessor.calculate_response_usage(responses, n_choices=2),
            UsageProcessor.calculate_streaming_usage(
                prompt_tokens=dict.fromkeys(snapshots, 512),
                reasoning_tokens={},
                completion_tokens={i: i + 1 for i in snapshots},
                cached_tokens={},
                n_choices=2,
                cache_usage=snapshots,
            ),
        ):
            self.assertEqual(usage.prompt_tokens, 1024)
            self.assertEqual(usage.total_tokens, 1034)
            self.assertEqual(usage.model_dump()["cached_tokens"], 512)
            self.assertEqual(
                usage.cache_usage.response_headers(),
                {
                    "Msh-Usage-Cache-Write-Tokens-5m": "0",
                    "Msh-Usage-Cache-Write-Tokens-1h": "512",
                },
            )
        snapshots[2]["ttl_seconds"] = 300
        with self.assertRaisesRegex(ValueError, "same ttl_seconds"):
            UsageProcessor.calculate_response_usage(responses, n_choices=2)

    def test_reasoning_tokens_serialization(self):
        with_reasoning = UsageProcessor.calculate_token_usage(
            prompt_tokens=10, completion_tokens=60, reasoning_tokens=56
        )
        dumped = with_reasoning.model_dump()
        self.assertEqual(dumped, json.loads(with_reasoning.model_dump_json()))
        self.assertNotIn("reasoning_tokens", dumped)
        self.assertEqual(dumped["completion_tokens_details"], {"reasoning_tokens": 56})

        without_reasoning = UsageProcessor.calculate_token_usage(
            prompt_tokens=10, completion_tokens=60, reasoning_tokens=0
        )
        self.assertEqual(
            without_reasoning.completion_tokens_details.reasoning_tokens, 0
        )
        dumped_zero = without_reasoning.model_dump()
        self.assertEqual(dumped_zero, json.loads(without_reasoning.model_dump_json()))
        self.assertNotIn("reasoning_tokens", dumped_zero)
        self.assertNotIn("completion_tokens_details", dumped_zero)

        # K3 explicitly reports even a zero count on a choice's final frame.
        without_reasoning.completion_tokens_details = CompletionTokensDetails(
            reasoning_tokens=0
        )
        self.assertEqual(
            without_reasoning.model_dump()["completion_tokens_details"],
            {"reasoning_tokens": 0},
        )


if __name__ == "__main__":
    unittest.main()
